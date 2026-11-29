"""Train, freeze and score CPU history representations on each mine independently."""

import argparse
import csv
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ['OPENBLAS_NUM_THREADS'] = '3'
os.environ['MKL_NUM_THREADS'] = '2'

import numpy as np
import torch

from event_data import load_mine
from history_encoders import Encoder, prepare_nodes
from readout import (BACKGROUND, N_COMPONENTS, components, day_statistics, global_anchor,
                     history_points, linear_fit, linear_predict)
from spatial_score import Candidate, GaussianBasis, Grid, kde_basis, select_kde


ROOT = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
VARIANTS = ('point_set', 'causal_graph', 'sparse_4d')
LEARNED = ('constant_mix', 'statistics', *VARIANTS)
EPOCHS = 32
BATCH_SIZE = 16
BUDGETS = (0.05, 0.10)


@dataclass
class Sample:
    day: object
    history: np.ndarray
    statistics: np.ndarray
    centers: np.ndarray
    scales: np.ndarray
    indices: np.ndarray
    component_density: np.ndarray


def json_write(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def csv_write(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def implementation_hashes():
    return {name: digest(ROOT / name) for name in ('试验方案.md', 'run_history.py', 'event_data.py',
                                                  'readout.py', 'history_encoders.py', 'spatial_score.py')}


def basis_for(grid, centers, scales):
    return GaussianBasis(grid, centers, scales, uniform_index=0)


def prepare(days, grid, bounds, center, scale, feature_center, feature_scale):
    output = []
    for day in days:
        history = history_points(day)
        statistics = (day_statistics(history, bounds) - feature_center) / feature_scale
        anchor, spread = components(history, center, scale)
        indices = grid.index_xyz(day.target_xyz)
        if len(indices):
            basis = basis_for(grid, anchor, spread)
            density = (1 - BACKGROUND) * basis.event_density(indices) + BACKGROUND / grid.volume
        else:
            density = np.empty((0, N_COMPONENTS))
        output.append(Sample(day, history, statistics, anchor, spread, indices, density))
    return output


def tensor_data(samples, bounds, variant):
    points = [prepare_nodes(sample.history, bounds, variant) for sample in samples]
    features = torch.tensor(np.stack([sample.statistics for sample in samples]), dtype=torch.float32)
    density = [torch.tensor(sample.component_density, dtype=torch.float32) for sample in samples]
    return points, features, density


def batch_nll(model, tensor_samples, mask):
    points, features, density = tensor_samples
    weights = torch.softmax(model.forward_batch([points[i] for i in mask], features[mask]), dim=1)
    targets = torch.cat([-(density[i] @ weights[j]).log() for j, i in enumerate(mask)])
    return targets.sum(), len(targets)


def fit_neural(train, validation, variant, seed, output):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Encoder(N_COMPONENTS, variant, train[1].shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    n_train = len(train[0])
    expected_targets = sum(map(len, train[2])) / n_train
    check_order = np.arange(len(validation[0]))
    checkpoint = output / f'{variant}_{seed}.pt'
    best_value, best_epoch = np.inf, None
    log = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        ordering = rng.permutation(n_train)
        loss_total, n_total = 0.0, 0
        for start in range(0, n_train, BATCH_SIZE):
            mask = ordering[start:start + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss, n = batch_nll(model, train, mask)
            (loss / (expected_targets * len(mask))).backward()
            optimizer.step()
            loss_total += float(loss.detach())
            n_total += n
        model.eval()
        check_loss, check_n = 0.0, 0
        with torch.inference_mode():
            for start in range(0, len(check_order), BATCH_SIZE):
                loss, n = batch_nll(model, validation, check_order[start:start + BATCH_SIZE])
                check_loss += float(loss)
                check_n += n
        validation_mean = check_loss / check_n
        if not np.isfinite(validation_mean):
            raise ValueError('Nonfinite validation NLL')
        if validation_mean < best_value:
            best_value, best_epoch = validation_mean, epoch
            temporary = checkpoint.with_suffix('.tmp')
            torch.save(model.state_dict(), temporary)
            temporary.replace(checkpoint)
        log.append(dict(variant=variant, seed=seed, epoch=epoch, training_nll=loss_total / n_total,
                        validation_nll=validation_mean, train_events=n_total, validation_events=check_n))
    result = dict(variant=variant, seed=seed, epoch=best_epoch, validation_nll=best_value,
                  parameters=sum(p.numel() for p in model.parameters()), path=checkpoint.name,
                  sha256=digest(checkpoint))
    print(f'{variant} seed={seed} epoch={best_epoch} validation NLL={best_value:.6f}', flush=True)
    return result, log


def train_mine(mine, data, grid, bounds, output):
    output.mkdir(parents=True, exist_ok=True)
    center, scale = global_anchor(data.splits['train'])
    rows = np.stack([day_statistics(history_points(day), bounds) for day in data.splits['train']])
    feature_center = rows.mean(axis=0)
    feature_scale = np.where(rows.std(axis=0) > 1e-6, rows.std(axis=0), 1.0)
    train = prepare(data.splits['train'], grid, bounds, center, scale, feature_center, feature_scale)
    validation = prepare(data.splits['validation'], grid, bounds, center, scale, feature_center, feature_scale)
    train_positive = [sample for sample in train if len(sample.indices)]
    validation_positive = [sample for sample in validation if len(sample.indices)]
    counts = [len(sample.indices) for sample in train_positive]
    event_day_index = np.repeat(np.arange(len(counts)), counts)
    normalized = np.stack([sample.statistics for sample in train_positive])
    training_densities = np.concatenate([sample.component_density for sample in train_positive], axis=0)
    stats_metadata = {}
    for method in ('constant_mix', 'statistics'):
        coefficients, fit = linear_fit(normalized, training_densities, event_day_index,
                                       intercept_only=(method == 'constant_mix'))
        stat_event_nll = [-np.log(sample.component_density @ linear_predict(sample.statistics, coefficients))
                          for sample in validation_positive]
        stats_metadata[method] = dict(coefficients=coefficients.tolist(), fit=fit,
                                      validation_nll=float(np.concatenate(stat_event_nll).mean()))
    candidate, kdelog = select_kde(grid, data.splits['validation'])
    csv_write(output / 'kde_validation.csv', kdelog)
    print(f'{mine}: KDE {candidate}, training {sum(counts)} spatial events', flush=True)
    checkpoints, learning = [], []
    for variant in VARIANTS:
        training_tensors = tensor_data(train_positive, bounds, variant)
        validation_tensors = tensor_data(validation_positive, bounds, variant)
        for seed in SEEDS:
            result, epochs = fit_neural(training_tensors, validation_tensors, variant, seed, output)
            checkpoints.append(result)
            learning.extend(epochs)
    if len({row['parameters'] for row in checkpoints}) != 1:
        raise ValueError('Paired encoder capacity mismatch')
    csv_write(output / 'learning_curves.csv', learning)
    json_write(output / 'selection.json', dict(
        mine=mine, cpu=True, forecast_origin='Asia/Shanghai midnight', seeds=SEEDS, epochs=EPOCHS,
        KDE=asdict(candidate), checkpoints=checkpoints, statistics=stats_metadata,
        center=center.tolist(), scale=scale.tolist(), feature_center=feature_center.tolist(),
        feature_scale=feature_scale.tolist(), train_mean_count=sum(counts) / len(train),
        train_events=sum(counts), validation_events=sum(len(sample.indices) for sample in validation),
        source_audit=data.audit, code_sha256=implementation_hashes()))
    print(f'{mine}: freeze committed at {output / "selection.json"}', flush=True)


def models_for(train_output, selection):
    models = {}
    for row in selection['checkpoints']:
        checkpoint = train_output / row['path']
        if digest(checkpoint) != row['sha256']:
            raise ValueError(f'Frozen weights changed: {checkpoint}')
        encoder = Encoder(N_COMPONENTS, row['variant'], len(selection['feature_center']))
        encoder.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        encoder.eval()
        models[row['variant'], row['seed']] = encoder
    return models


def neural_weights(samples, bounds, models, variant):
    points = [prepare_nodes(sample.history, bounds, variant) for sample in samples]
    features = torch.tensor(np.stack([sample.statistics for sample in samples]), dtype=torch.float32)
    probabilities = []
    with torch.inference_mode():
        for seed in SEEDS:
            model = models[variant, seed]
            chunks = []
            for start in range(0, len(samples), BATCH_SIZE):
                stop = start + BATCH_SIZE
                chunks.append(torch.softmax(model.forward_batch(points[start:stop], features[start:stop]), dim=1).numpy())
            matrix = np.concatenate(chunks, axis=0).astype(float)
            probabilities.append(matrix / matrix.sum(axis=1, keepdims=True))
    return np.stack(probabilities)


def evaluate(mine, data, grid, bounds, train_output, output, split):
    selection_file = train_output / 'selection.json'
    selection = json.loads(selection_file.read_text(encoding='utf-8'))
    if selection['code_sha256'] != implementation_hashes() or selection['mine'] != mine:
        raise ValueError('The frozen experiment inputs changed')
    if selection['source_audit'] != json.loads(json.dumps(data.audit)):
        raise ValueError('The frozen source audit differs from the current adapter')
    models = models_for(train_output, selection)
    samples = prepare(data.splits[split], grid, bounds, *(np.asarray(selection[k]) for k in
                      ('center', 'scale', 'feature_center', 'feature_scale')))
    all_weights = {method: neural_weights(samples, bounds, models, method) for method in VARIANTS}
    coefficients = {method: np.asarray(value['coefficients']) for method, value in selection['statistics'].items()}
    candidate = Candidate(**selection['KDE'])
    event_rows, day_rows, seed_rows, recipes = [], [], [], []
    for i, sample in enumerate(samples):
        day = sample.day
        count = len(sample.indices)
        cd_history = int((day.history_band >= 2).sum())
        rate = (cd_history + 3 * selection['train_mean_count']) / 12
        count_nll = rate - count * math.log(rate) + math.lgamma(count + 1)
        basis = basis_for(grid, sample.centers, sample.scales) if count else None
        weights = {name: linear_predict(sample.statistics, value) for name, value in coefficients.items()}
        weights.update({method: rows[:, i].mean(axis=0) for method, rows in all_weights.items()})
        recipes.append(dict(date=day.day, history_ids=list(day.history_ids), mixture_weights={k: v.tolist() for k, v in weights.items()},
                            centers_xyz_m=sample.centers.tolist(), sigma_xyz_m=sample.scales.tolist(),
                            KDE=selection['KDE'], expectation_count=rate))
        decisions = {}
        if count:
            kernel, kw = kde_basis(grid, day.history_xyz, day.history_band, candidate)
            decisions['KDE'] = (kernel.mixture_event_density(kw, sample.indices, background=BACKGROUND),
                                kernel.budget_hits(kw, sample.indices, budgets=BUDGETS, background=BACKGROUND))
            for method in LEARNED:
                w = weights[method]
                decisions[method] = (sample.component_density @ w,
                                     basis.budget_hits(w, sample.indices, budgets=BUDGETS, background=BACKGROUND))
            for method, rows in all_weights.items():
                for seed_i, seed in enumerate(SEEDS):
                    for event_id, nll in zip(day.target_ids, -np.log(sample.component_density @ rows[seed_i, i]), strict=True):
                        seed_rows.append(dict(date=day.day, event_id=event_id, method=method, seed=seed, nll=float(nll)))
        for method in ('KDE', *LEARNED):
            nll_sum = 0.0
            if count:
                probabilities, hit = decisions[method]
                losses = -np.log(probabilities)
                nll_sum = float(losses.sum())
                for idx, event_id in enumerate(day.target_ids):
                    event_rows.append(dict(date=day.day, event_id=event_id, source_row=day.target_source_rows[idx],
                                           energy_j=day.target_energy_j[idx], method=method, nll=float(losses[idx]),
                                           hit5=int(hit[0.05][idx]), hit10=int(hit[0.10][idx]),
                                           ix=int(sample.indices[idx, 0]), iy=int(sample.indices[idx, 1]),
                                           iz=int(sample.indices[idx, 2])))
            day_rows.append(dict(date=day.day, method=method, basis_components=N_COMPONENTS if method in LEARNED else '',
                                 history_events=len(day.history_band), history_CD=cd_history, target_CD=count,
                                 target_coverage=day.target_coverage, expectation_CD=rate, spatial_nll_sum=nll_sum,
                                 count_poisson_nll=count_nll if mine == '1208' else '',
                                 joint_count_location_nll=count_nll + nll_sum if mine == '1208' else ''))
        if (i + 1) % 30 == 0 or i + 1 == len(samples):
            print(f'{mine} {split}: {i+1}/{len(samples)} days', flush=True)
    output.mkdir(parents=True, exist_ok=True)
    for filename, records in (('event_scores.csv', event_rows), ('day_forecasts.csv', day_rows), ('seed_scores.csv', seed_rows)):
        csv_write(output / filename, records)
    with (output / 'forecast_recipes.jsonl').open('w', encoding='utf-8') as stream:
        for row in recipes:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    json_write(output / 'score_manifest.json', dict(mine=mine, split=split, historical_replay=True,
               n_days=len(samples), n_events=len(event_rows) // (len(LEARNED) + 1),
               selection_sha256=digest(selection_file), recipe_sha256=digest(output / 'forecast_recipes.jsonl')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mine', choices=('1208', '6306'), required=True)
    parser.add_argument('--stage', choices=('train', 'score'), required=True)
    parser.add_argument('--split', choices=('validation', 'evaluation'), default='evaluation')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = load_mine(args.mine)
    grid = Grid(data.edges_xyz)
    bounds = np.array([(edge[0], edge[-1]) for edge in data.edges_xyz])
    output = ROOT / 'runs' / args.mine
    if args.stage == 'train':
        train_mine(args.mine, data, grid, bounds, output / 'training')
    else:
        evaluate(args.mine, data, grid, bounds, output / 'training', output / args.split, args.split)


if __name__ == '__main__':
    main()
