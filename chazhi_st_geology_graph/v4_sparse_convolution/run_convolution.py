"""Freeze and score paired occupied-cell CPU encoders on the unchanged v3 cohorts."""

import argparse
import json
import math
import sys
from pathlib import Path
from time import perf_counter, process_time


ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / 'v3_history_points'
SHARED_STENCIL = ROOT.parent.parent / 'chazhi_st_release_benchmark/sparse_stencil.py'
sys.path.insert(1, str(V3))
import run_history as prior
import numpy as np
import torch

from occupied_encoder import OccupiedEncoder, prepare_occupied


METHODS = ('sparse_conv4d', 'masked_self4d', 'cell_mlp4d')
SEEDS = prior.SEEDS
BATCH_SIZE = prior.BATCH_SIZE
EPOCHS = prior.EPOCHS


def specification():
    return {str(path): prior.digest(path) for path in (ROOT / '试验方案.md', Path(__file__),
                                                       ROOT / 'occupied_encoder.py', SHARED_STENCIL)}


def load_original(mine, data):
    selection_path = V3 / 'runs' / mine / 'training/selection.json'
    frozen = json.loads(selection_path.read_text(encoding='utf-8'))
    if frozen['code_sha256'] != prior.implementation_hashes():
        raise ValueError('v3 code differs from original checkpoint manifest')
    if frozen['source_audit'] != json.loads(json.dumps(data.audit)) or frozen['mine'] != mine:
        raise ValueError('v3 frozen data is different from the current cohort')
    if tuple(frozen['seeds']) != SEEDS or frozen['epochs'] != EPOCHS:
        raise ValueError('The v3 schedule has changed')
    return frozen, prior.digest(selection_path)


def samples_for(days, grid, bounds, frozen):
    return prior.prepare(days, grid, bounds, *(np.asarray(frozen[key]) for key in
                         ('center', 'scale', 'feature_center', 'feature_scale')))


def tensors_for(samples, bounds, *, positive_only=False):
    if positive_only:
        samples = [sample for sample in samples if len(sample.indices)]
    occupied = [prepare_occupied(sample.history, bounds) for sample in samples]
    statistics = torch.tensor(np.stack([sample.statistics for sample in samples]), dtype=torch.float32)
    density = [torch.tensor(sample.component_density, dtype=torch.float32) for sample in samples]
    return occupied, statistics, density


def fit(train, validation, method, seed, directory):
    start = perf_counter()
    cpu_start = process_time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    encoder = OccupiedEncoder(prior.N_COMPONENTS, method, train[1].shape[1])
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=0.004, weight_decay=0.01)
    train_days = len(train[0])
    train_events = sum(map(len, train[2]))
    targets_per_day = train_events / train_days
    check_order = np.arange(len(validation[0]))
    checkpoint = directory / f'{method}_{seed}.pt'
    best_nll, best_epoch = np.inf, None
    epoch_log = []
    for epoch in range(1, EPOCHS + 1):
        epoch_start = perf_counter()
        encoder.train()
        order = rng.permutation(train_days)
        accumulated = 0.0
        for begin in range(0, train_days, BATCH_SIZE):
            mask = order[begin:begin + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss, _ = prior.batch_nll(encoder, train, mask)
            (loss / (targets_per_day * len(mask))).backward()
            optimizer.step()
            accumulated += float(loss.detach())
        encoder.eval()
        validation_loss, validation_events = 0.0, 0
        with torch.inference_mode():
            for begin in range(0, len(check_order), BATCH_SIZE):
                loss, n = prior.batch_nll(encoder, validation, check_order[begin:begin + BATCH_SIZE])
                validation_loss += float(loss)
                validation_events += n
        mean_nll = validation_loss / validation_events
        if not np.isfinite(mean_nll):
            raise ValueError('Nonfinite validation NLL')
        if mean_nll < best_nll:
            best_nll, best_epoch = mean_nll, epoch
            temporary = checkpoint.with_suffix('.tmp')
            torch.save(encoder.state_dict(), temporary)
            temporary.replace(checkpoint)
        epoch_log.append(dict(method=method, seed=seed, epoch=epoch, training_nll=accumulated / train_events,
                              validation_nll=mean_nll, n_train_events=train_events,
                              n_validation_events=validation_events, seconds=perf_counter() - epoch_start))
    record = dict(method=method, seed=seed, epoch=best_epoch, validation_nll=best_nll,
                  parameters=sum(p.numel() for p in encoder.parameters()), checkpoint=checkpoint.name,
                  sha256=prior.digest(checkpoint), fit_seconds=perf_counter() - start,
                  fit_process_cpu_seconds=process_time() - cpu_start)
    print(f'{method} seed={seed} checkpoint={best_epoch} validation NLL={best_nll:.6f} '
          f'({record["fit_seconds"]:.1f} s)', flush=True)
    return record, epoch_log


def train(mine, data, grid, bounds, frozen, v3_hash, output):
    first = perf_counter()
    cpu_start = process_time()
    output.mkdir(parents=True, exist_ok=True)
    tensors = {split: tensors_for(samples_for(data.splits[split], grid, bounds, frozen), bounds, positive_only=True)
               for split in ('train', 'validation')}
    prepared_seconds = perf_counter() - first
    choices, learning = [], []
    for method in METHODS:
        for seed in SEEDS:
            record, log = fit(tensors['train'], tensors['validation'], method, seed, output)
            choices.append(record)
            learning.extend(log)
    counts = {row['method']: row['parameters'] for row in choices}
    if counts['sparse_conv4d'] != counts['masked_self4d'] or counts['cell_mlp4d'] != counts['sparse_conv4d'] + 3:
        raise ValueError('Unexpected difference in matched encoder capacities')
    prior.csv_write(output / 'learning_curves.csv', learning)
    prior.json_write(output / 'selection.json', dict(
        mine=mine, v3_selection_sha256=v3_hash, v4_code_sha256=specification(), checkpoints=choices,
        seeds=SEEDS, epochs=EPOCHS, threads=torch.get_num_threads(), cpu=True, counts=counts,
        preparation_seconds=prepared_seconds, total_training_wall_seconds=perf_counter() - first,
        total_training_process_cpu_seconds=process_time() - cpu_start))
    print(f'{mine}: frozen selection committed at {output / "selection.json"}', flush=True)


def probabilities(tensors, directory, choice):
    points, features, _ = tensors
    by_method = {method: [] for method in METHODS}
    for selected in choice['checkpoints']:
        path = directory / selected['checkpoint']
        if prior.digest(path) != selected['sha256']:
            raise ValueError(f'Frozen checkpoint has changed: {path}')
        encoder = OccupiedEncoder(prior.N_COMPONENTS, selected['method'], features.shape[1])
        encoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        encoder.eval()
        with torch.inference_mode():
            pieces = [torch.softmax(encoder.forward_batch(points[i:i + BATCH_SIZE], features[i:i + BATCH_SIZE]),
                                    dim=1).numpy() for i in range(0, len(points), BATCH_SIZE)]
        weights = np.concatenate(pieces, axis=0).astype(float)
        by_method[selected['method']].append((selected['seed'], weights / weights.sum(axis=1, keepdims=True)))
    return by_method


def write_scores(mine, grid, samples, weights, frozen, output):
    event_rows, day_rows, seed_rows, recipes = [], [], [], []
    dense_seconds = dict.fromkeys(METHODS, 0.0)
    for i, sample in enumerate(samples):
        day = sample.day
        count = len(sample.indices)
        history_cd = int((day.history_band >= 2).sum())
        rate = (history_cd + 3 * frozen['train_mean_count']) / 12
        poisson = rate - count * math.log(rate) + math.lgamma(count + 1)
        basis = prior.basis_for(grid, sample.centers, sample.scales) if count else None
        pooled = {method: np.mean([weight[i] for _, weight in records], axis=0) for method, records in weights.items()}
        recipes.append(dict(date=day.day, history_ids=list(day.history_ids), expectation_count=rate,
                            centers_xyz_m=sample.centers.tolist(), sigma_xyz_m=sample.scales.tolist(),
                            mixture_weights={method: w.tolist() for method, w in pooled.items()}))
        for method, w in pooled.items():
            total = 0.0
            if count:
                before = perf_counter()
                hit = basis.budget_hits(w, sample.indices, budgets=prior.BUDGETS, background=prior.BACKGROUND)
                nll = -np.log(sample.component_density @ w)
                dense_seconds[method] += perf_counter() - before
                total = float(nll.sum())
                for j, event_id in enumerate(day.target_ids):
                    event_rows.append(dict(date=day.day, event_id=event_id, source_row=day.target_source_rows[j],
                                           energy_j=day.target_energy_j[j], method=method, nll=float(nll[j]),
                                           hit5=int(hit[0.05][j]), hit10=int(hit[0.10][j]),
                                           ix=int(sample.indices[j, 0]), iy=int(sample.indices[j, 1]),
                                           iz=int(sample.indices[j, 2])))
                for seed, weight in weights[method]:
                    seed_scores = -np.log(sample.component_density @ weight[i])
                    seed_rows.extend(dict(date=day.day, event_id=event_id, method=method, seed=seed, nll=float(loss))
                                     for event_id, loss in zip(day.target_ids, seed_scores, strict=True))
            day_rows.append(dict(date=day.day, method=method, basis_components=prior.N_COMPONENTS,
                                 history_events=len(day.history_band), history_CD=history_cd, target_CD=count,
                                 target_coverage=day.target_coverage, expectation_CD=rate, spatial_nll_sum=total,
                                 count_poisson_nll=poisson if mine == '1208' else '',
                                 joint_count_location_nll=(poisson + total) if mine == '1208' else ''))
        if (i + 1) % 60 == 0 or (i + 1) == len(samples):
            print(f'{mine} {output.name}: scored {i+1}/{len(samples)} dates', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('event_scores.csv', event_rows), ('day_forecasts.csv', day_rows), ('seed_scores.csv', seed_rows)):
        prior.csv_write(output / name, rows)
    with (output / 'forecast_recipes.jsonl').open('w', encoding='utf-8') as stream:
        for row in recipes:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    return dense_seconds


def score(mine, data, grid, bounds, frozen, v3_hash, split, directory, output):
    start = perf_counter()
    selection = directory / 'selection.json'
    choice = json.loads(selection.read_text(encoding='utf-8'))
    if choice['mine'] != mine or choice['v4_code_sha256'] != specification() or choice['v3_selection_sha256'] != v3_hash:
        raise ValueError('The current model, implementation or inputs differ from the frozen selection')
    original_manifest_path = V3 / 'runs' / mine / split / 'score_manifest.json'
    original_manifest = json.loads(original_manifest_path.read_text(encoding='utf-8'))
    if original_manifest['selection_sha256'] != v3_hash:
        raise ValueError('Historical v3 comparator predictions were produced from a different selection')
    samples = samples_for(data.splits[split], grid, bounds, frozen)
    tensors = tensors_for(samples, bounds)
    preparation_seconds = perf_counter() - start
    inference_start = perf_counter()
    weights = probabilities(tensors, directory, choice)
    inference_seconds = perf_counter() - inference_start
    budget_seconds = write_scores(mine, grid, samples, weights, frozen, output)
    prior.json_write(output / 'score_manifest.json', dict(mine=mine, split=split, historical_replay=True,
        n_days=len(samples), n_events=sum(len(s.indices) for s in samples), selection_sha256=prior.digest(selection),
        v3_selection_sha256=v3_hash, v3_score_manifest_sha256=prior.digest(original_manifest_path),
        preparation_seconds=preparation_seconds, inference_seconds=inference_seconds,
        physical_budget_seconds_by_method=budget_seconds, total_score_wall_seconds=perf_counter() - start,
        recipe_sha256=prior.digest(output / 'forecast_recipes.jsonl')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mine', choices=('1208', '6306'), required=True)
    parser.add_argument('--stage', choices=('train', 'score'), required=True)
    parser.add_argument('--split', choices=('validation', 'evaluation'), default='evaluation')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = prior.load_mine(args.mine)
    grid = prior.Grid(data.edges_xyz)
    bounds = np.asarray([(edge[0], edge[-1]) for edge in data.edges_xyz])
    frozen, v3_hash = load_original(args.mine, data)
    run = ROOT / 'runs' / args.mine
    if args.stage == 'train':
        train(args.mine, data, grid, bounds, frozen, v3_hash, run / 'training')
    else:
        score(args.mine, data, grid, bounds, frozen, v3_hash, args.split, run / 'training', run / args.split)


if __name__ == '__main__':
    main()
