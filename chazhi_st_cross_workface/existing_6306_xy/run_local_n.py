"""Train the legacy N architecture on 1208 and compare with its frozen transfer."""
from collections import defaultdict
import argparse
import json
import time

import numpy as np
import torch

from run_frozen_xy import (
    HERE, SOURCE_RUN, TARGET, SEEDS, XYModel, digest, event_scores,
    load_spatial_pilot, read_csv, summaries, target_frame, write_csv,
)

OUTPUT = HERE / 'local_retrain'


def gather_targets(days):
    batch = np.repeat(np.arange(len(days)), [day.n_cd for day in days])
    y, x = np.concatenate([day.cd_zyx[:, 1:] for day in days]).T
    return tuple(torch.as_tensor(values, dtype=torch.long, device='cuda') for values in (batch, y, x))


class Inputs:
    def __init__(self, data):
        self.shape = data.view_shapes['XY']
        history = sorted({day for record in data.days.values() if record.n_cd for day in record.history_days})
        mean, std = data.history_normalization['XY']
        self.mean, self.std = mean, std
        self.frames = torch.from_numpy(np.stack([target_frame(data.catalog_days[day], self.shape, mean, std)
                                                 for day in history])).cuda()
        position = {day: index for index, day in enumerate(history)}
        self.windows = {record.day: [position[day] for day in record.history_days]
                        for record in data.days.values() if record.n_cd}
        self.area = torch.zeros(self.shape, device='cuda')

    def log_mass(self, model, days):
        windows = torch.tensor([self.windows[day.day] for day in days], device='cuda')
        with torch.autocast('cuda', dtype=torch.float16):
            return model(self.frames[windows], self.area)


def validate(model, inputs, days, microbatch):
    model.eval()
    nll = 0.0
    with torch.inference_mode():
        for start in range(0, len(days), microbatch):
            chunk = days[start:start + microbatch]
            lp = inputs.log_mass(model, chunk)
            nll -= float(lp[gather_targets(chunk)].sum())
    return nll / sum(day.n_cd for day in days)


def training(model, data, inputs, seed, epochs, microbatch, patience):
    train = [data.days[day] for day in data.splits['train'] if data.days[day].n_cd]
    validation = [data.days[day] for day in data.splits['validation'] if data.days[day].n_cd]
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scaler = torch.cuda.amp.GradScaler()
    best = validate(model, inputs, validation, microbatch)
    best_epoch, no_improvement, successful, overflow = 0, 0, 0, 0
    best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    history = [dict(seed=seed, epoch=0, validation_mass_nll=best, best_epoch=0,
                    optimizer_steps=0, amp_overflow_skips=0, elapsed_s=0.0)]
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(len(train))
        for start in range(0, len(train), 16):
            batch = [train[index] for index in order[start:start + 16]]
            denominator = sum(day.n_cd for day in batch)
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(batch), microbatch):
                days = batch[offset:offset + microbatch]
                lp = inputs.log_mass(model, days)
                loss = -lp[gather_targets(days)].sum() / denominator
                scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < before:
                overflow += 1
            else:
                successful += 1
        current = validate(model, inputs, validation, microbatch)
        if current < best - 1e-7:
            best, best_epoch, no_improvement = current, epoch, 0
            best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            no_improvement += 1
        history.append(dict(seed=seed, epoch=epoch, validation_mass_nll=current, best_epoch=best_epoch,
                            optimizer_steps=successful, amp_overflow_skips=overflow,
                            elapsed_s=time.perf_counter() - started))
        if epoch % 5 == 0 or no_improvement >= patience or epoch == epochs:
            print(f'Seed {seed} epoch {epoch}, selected {best_epoch}, validation NLL {best:.5f}, ' 
                  f'elapsed {history[-1]["elapsed_s"]:.1f} s', flush=True)
        if no_improvement >= patience:
            break
    model.load_state_dict(best_model, strict=True)
    return history, best_model


def paired_comparisons(rows, contrasts, splits):
    groups = defaultdict(dict)
    float_fields = ('density_nll', 'distance_5_m', 'distance_10_m')
    keys = ('density_nll', 'hit_5', 'distance_5_m', 'hit_10', 'distance_10_m')
    for row in rows:
        series = groups[(row['split'], row['arm'], row['seed'])]
        key = (row['date'], row['event_id'])
        if key in series:
            raise ValueError(f'Duplicate event {key}')
        values = [float(row[field]) if field in float_fields else float(str(row[field]) == 'True') for field in keys]
        series[key] = values
    rng = np.random.default_rng(63061208)
    result = []
    for split in splits:
        for kind, first, second, seeds, contrast in contrasts:
            deltas = []
            expected = sorted(groups[split, first, seeds[0]])
            for seed in seeds:
                a, b = (groups[split, arm, seed] for arm in (first, second))
                if sorted(a) != expected or sorted(b) != expected:
                    raise ValueError(f'Unpaired comparisons for {split} {seed}')
                deltas.append(np.array([np.subtract(a[key], b[key]) for key in expected]))
            by_event = np.mean(deltas, axis=0)
            months = sorted({day[:7] for day, _ in expected})
            label = np.array([day[:7] for day, _ in expected])
            sums = np.array([by_event[label == month].sum(0) for month in months])
            counts = np.array([(label == month).sum() for month in months])
            if len(months) > 1:
                samples = rng.integers(len(months), size=(10000, len(months)))
                boot = sums[samples].sum(1) / counts[samples].sum(1)[:, None]
                lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)
            else:
                lower = upper = [''] * len(keys)
            for name, delta, lo, hi in zip(keys, by_event.mean(0), lower, upper, strict=True):
                result.append(dict(split=split, comparison=kind, contrast=contrast,
                                   events=len(expected), month_blocks=len(months), metric=name,
                                   delta=delta, bootstrap_95_lower=lo, bootstrap_95_upper=hi))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--microbatch', type=int, default=4)
    parser.add_argument('--patience', type=int, default=8)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or not (1 <= args.microbatch <= 16):
        parser.error('Positive epochs and patience and a microbatch size between 1 and 16 are required')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the original AMP training path')
    OUTPUT.mkdir(exist_ok=True)
    data = load_spatial_pilot(TARGET)
    inputs = Inputs(data)
    models = []
    histories = []
    initial_sources = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        initial = SOURCE_RUN / f'checkpoints/paired_seed{seed}_initial.pt'
        payload = torch.load(initial, map_location='cpu', weights_only=False)
        if payload['seed'] != seed or not payload['head_zero']:
            raise ValueError(f'Wrong random initialization: {initial.name}')
        initial_sources[str(initial)] = digest(initial)
        model = XYModel(False).cuda()
        model.load_state_dict(payload['N'], strict=True)
        history, state = training(model, data, inputs, seed, args.epochs, args.microbatch, args.patience)
        model.requires_grad_(False).eval()
        models.append(model)
        histories.extend(history)
        torch.save(dict(seed=seed, state_dict=state, epoch=history[-1]['best_epoch'],
                        fit_normalization=(inputs.mean.tolist(), inputs.std.tolist()),
                        initial_sha256=initial_sources[str(initial)]), OUTPUT / f'N_seed{seed}_best.pt')
        write_csv(OUTPUT / 'training_history.csv', histories)
    days = [data.days[day] for split in ('validation', 'evaluation')
            for day in data.splits[split] if data.days[day].n_cd]
    scores = []
    origin_yx = [data.edges[axis][0] for axis in ('Y', 'X')]
    for start in range(0, len(days), args.microbatch):
        chunk = days[start:start + args.microbatch]
        with torch.inference_mode():
            batch_mass = [inputs.log_mass(model, chunk).exp().cpu().numpy() for model in models]
        mass = np.asarray(batch_mass, dtype=np.float64)
        totals = mass.sum(axis=(2, 3), keepdims=True)
        if not np.allclose(totals, 1.0, rtol=0, atol=1e-4):
            raise ValueError('Local output was not normalized')
        mass /= totals
        ensemble = mass.mean(axis=0)
        for i, record in enumerate(chunk):
            for seed, field in zip(SEEDS, mass, strict=True):
                scores.extend(event_scores(field[i], record, '1208_N_retrained', str(seed), origin_yx))
            scores.extend(event_scores(ensemble[i], record, '1208_N_retrained_ensemble', 'ensemble', origin_yx))
    write_csv(OUTPUT / 'event_metrics.csv', scores)
    write_csv(OUTPUT / 'summary.csv', summaries(scores))
    write_csv(OUTPUT / 'monthly_summary.csv', summaries(scores, by_month=True))
    frozen = read_csv(HERE / 'event_metrics.csv')
    contrasts = [
        ('mean_of_seeds', '6306_N_frozen', '1208_N_retrained', tuple(str(seed) for seed in SEEDS), 'frozen_minus_local'),
        ('mass_ensembles', '6306_N_frozen_ensemble', '1208_N_retrained_ensemble', ('ensemble',), 'frozen_minus_local'),
    ]
    paired = paired_comparisons(frozen + scores, contrasts, ('validation', 'evaluation'))
    write_csv(OUTPUT / 'paired_frozen_minus_local.csv', paired)
    protocol = dict(training_cohort=data.checks, seed_initial_sha256=initial_sources, epochs_max=args.epochs,
                    early_stopping_patience=args.patience, selection='March validation event-weighted mass NLL; consider epoch 0, improvement 1e-7',
                    optimizer='Adam lr 0.001, no weight decay, AMP FP16 GradScaler, clip norm 5',
                    effective_batch=16, microbatch=args.microbatch, target_normalization_mean=inputs.mean.tolist(),
                    target_normalization_std=inputs.std.tolist(), normalization_scope='unique history days of all 241 target training dates',
                    evaluation='April–July 1208 frozen cohort, same events as frozen transfer',
                    frozen_event_metrics_sha256=digest(HERE / 'event_metrics.csv'),
                    intervals='10000 month-block resamples; only four evaluation months; descriptive',
                    runtime=torch.__version__, gpu=torch.cuda.get_device_name(0))
    (OUTPUT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Completed same-architecture local retraining and paired comparison.')


if __name__ == '__main__':
    main()
