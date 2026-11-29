"""Learn a common field using voxel, engineering, and multi-scale likelihoods."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'strata'))
from calibrate import effect

SHAPES = ('separable', 'joint', 'contextual')
LOSSES = ('voxel', 'engineering', 'multiscale')
RIDGES = (.02, .10, .40)
SHRINKAGE = (.5, 1.)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(split):
    with np.load(HERE / f'input_{split}.npz') as data:
        return dict(data)


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n', encoding='utf-8')


def features(data, center, scale, shape):
    n = len(data['dates'])
    if shape != 'contextual':
        return np.ones((n, 1))
    scaled = np.clip((data['feature'] - center) / scale, -4., 4.)
    return np.column_stack((np.ones(n), scaled))


def fit(data, design, shape, objective, ridge):
    as_tensor = torch.from_numpy
    day, zone, band = (as_tensor(data[f'event_{name}']).long() for name in ('day', 'zone', 'band'))
    base = as_tensor(data['reference'])
    fraction = as_tensor(data['fraction'])
    x = as_tensor(design)
    nr, nb = base.shape[-2:]
    dimension = nr + nb if shape == 'separable' else nr * nb
    beta = torch.zeros((x.shape[1], dimension), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([beta], max_iter=130, tolerance_grad=1e-8, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        linear = x @ beta
        if shape == 'separable':
            raw = linear[:, :nr, None] + linear[:, None, nr:]
        else:
            raw = linear.reshape(len(x), nr, nb)
        weights = torch.exp(2 * torch.tanh(raw / 2))
        joint = base * weights
        normalizer = joint.sum(dim=(1, 2))
        joint = joint / normalizer[:, None, None]
        spatial = torch.log(normalizer[day]) - torch.log((weights[day, zone] * fraction).sum(dim=1))
        cross = -torch.log(joint[day, zone, band])
        zonal = -torch.log(joint.sum(dim=2)[day, zone])
        vertical = -torch.log(joint.sum(dim=1)[day, band])
        mean = {'voxel': spatial.mean(), 'engineering': cross.mean(),
                'multiscale': (spatial + cross + zonal + vertical).mean() / 4}[objective]
        loss = mean + ridge * beta.square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return beta.detach().numpy()


def forecast(data, base, beta=None, design=None, shape=None, fraction=1.):
    prior = data[base]
    nr, nb = prior.shape[-2:]
    weight = np.ones_like(prior)
    if beta is not None:
        linear = design @ beta
        tilts = (linear[:, :nr, None] + linear[:, None, nr:] if shape == 'separable'
                 else linear.reshape(len(design), nr, nb))
        weight = np.exp(fraction * 2 * np.tanh(tilts / 2))
    posterior = prior * weight
    total = posterior.sum(axis=(1, 2))
    posterior /= total[:, None, None]
    day, group = data['event_day'], data['event_zone']
    p_multiplier = (weight[day, group] * data['fraction']).sum(axis=1) / total[day]
    return posterior, data['voxel_' + base] - np.log(p_multiplier)


def measures(data, prob, voxel):
    count = data['events']
    expected = data['mu'][:, None, None] * prob
    active = count > 0
    score = expected + gammaln(count + 1.)
    score[active] -= count[active] * np.log(expected[active])
    front = count[:, 0].sum(axis=1)
    front_error = np.abs(front - expected[:, 0].sum(axis=1))
    day = data['event_day']
    event_zone = data['event_zone']
    event_band = data['event_band']
    return {'voxel_nll': voxel, 'joint_poisson': score.sum(axis=(1, 2)),
            'joint_abs': np.abs(count - expected).sum(axis=(1, 2)),
            'joint_event_nll': -np.log(prob[day, event_zone, event_band]),
            'band_event_nll': -np.log(prob.sum(axis=1)[day, event_band]),
            'front_pos_mae': front_error[front > 0], 'front_zero_mae': front_error[front == 0],
            'back_expected_total': np.array([expected[:, 1].sum()])}


def means(series):
    return {k: float(value.mean()) for k, value in series.items()}


def validate():
    train, selection = load('train'), load('validation')
    center = train['feature'].mean(axis=0)
    scale = np.maximum(train['feature'].std(axis=0), 1e-2)
    scores, states = [], {}
    for base in ('reference', 'corrected'):
        scores.append({'id': base, 'loss': 'baseline', 'shape': 'baseline', 'base': base,
                       **means(measures(selection, *forecast(selection, base)))})
    threshold = scores[1]
    for shape in SHAPES:
        train_design, selection_design = (features(data, center, scale, shape) for data in (train, selection))
        for objective in LOSSES:
            for ridge in RIDGES:
                parameters = fit(train, train_design, shape, objective, ridge)
                for base in ('reference', 'corrected'):
                    for fraction in SHRINKAGE:
                        key = f'{shape}_{objective}_{ridge:g}_{base}_{fraction:g}'
                        states[key] = {'shape': shape, 'base': base, 'fraction': fraction,
                                       'parameters': parameters.tolist()}
                        arrays = forecast(selection, base, parameters, selection_design, shape, fraction)
                        metrics = means(measures(selection, *arrays))
                        admissible = (metrics['joint_poisson'] <= threshold['joint_poisson']
                                      and metrics['joint_abs'] <= threshold['joint_abs']
                                      and metrics['front_zero_mae'] <= threshold['front_zero_mae']
                                      and metrics['front_pos_mae'] <= threshold['front_pos_mae'] + .02
                                      and metrics['voxel_nll'] <= threshold['voxel_nll'] + .03)
                        scores.append({'id': key, 'shape': shape, 'loss': objective, 'base': base,
                                       'admissible': bool(admissible), **metrics})
    table = pd.DataFrame(scores).sort_values(['joint_poisson', 'joint_abs', 'voxel_nll'])
    table.to_csv(HERE / 'validation_scores.csv', index=False)
    named = table.loc[table.loss.isin(LOSSES)]
    champions = {key: subgroup.iloc[0].id for key, subgroup in named.groupby('loss')}
    eligible = named.loc[named.admissible.eq(True)]
    selected = eligible.iloc[0].id if len(eligible) else 'corrected'
    path = HERE / 'selection_lock.json'
    write(path, {'protocol_sha256': digest(HERE / '协议.md'), 'script_sha256': digest(Path(__file__)),
                 'fit_data_sha256': digest(HERE / 'input_train.npz'),
                 'selection_data_sha256': digest(HERE / 'input_validation.npz'),
                 'center': center.tolist(), 'scale': scale.tolist(), 'selected': selected,
                 'family_champions': champions, 'trained_models': len(states), 'eligible_variants': len(eligible),
                 'states': {name: states[name] for name in set(champions.values()) | {selected} if name in states}})
    print(selected, champions, flush=True)


def evaluate():
    lock = json.loads((HERE / 'selection_lock.json').read_text(encoding='utf-8'))
    assert lock['protocol_sha256'] == digest(HERE / '协议.md') and lock['script_sha256'] == digest(Path(__file__))
    data = load('evaluation')
    arms = {name: forecast(data, name) for name in ('reference', 'corrected')}
    for name, spec in lock['states'].items():
        design = features(data, np.array(lock['center']), np.array(lock['scale']), spec['shape'])
        arms[name] = forecast(data, spec['base'], np.array(spec['parameters']), design, spec['shape'], spec['fraction'])
    forecasts = {name: measures(data, *values) for name, values in arms.items()}
    d = data['dates']
    dy = data['event_day']
    positive = data['events'][:, 0].sum(axis=1) > 0
    comparison = {}
    for name, summary in forecasts.items():
        if name == 'corrected':
            continue
        paired = {}
        for metric, x in summary.items():
            if metric == 'back_expected_total':
                continue
            if metric in ('voxel_nll', 'joint_event_nll', 'band_event_nll'):
                old = np.bincount(dy, weights=forecasts['corrected'][metric], minlength=len(d))
                paired[metric] = effect(np.bincount(dy, weights=x, minlength=len(d)) - old, np.bincount(dy, minlength=len(d)), d)
            else:
                use = positive if metric == 'front_pos_mae' else ~positive if metric == 'front_zero_mae' else np.ones(len(d), dtype=bool)
                paired[metric] = effect(x - forecasts['corrected'][metric], np.ones(len(x)), d[use])
        comparison[name] = paired
    np.savez(HERE / 'evaluation_predictions.npz', dates=d, event_id=data['event_id'], actual=data['events'],
             mu=data['mu'], **{name: values[0] for name, values in arms.items()})
    values = {'days': len(d), 'events': len(dy), 'selection_lock_sha256': digest(HERE / 'selection_lock.json'),
              'selected': lock['selected'], 'family_champions': lock['family_champions'],
              'measures': {name: means(arrays) for name, arrays in forecasts.items()}, 'minus_e20': comparison}
    write(HERE / 'evaluation_summary.json', values)
    print(json.dumps(values['measures'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validate', 'evaluate'))
    command = parser.parse_args().stage
    if command == 'validate':
        validate()
    else:
        evaluate()
