"""Train a multi-scale residual that conserves the daily counts ahead of the face."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from fit_joint import HERE, digest, effect, forecast, load, means, measures, write

PROTOCOL = HERE / '受约束模型协议.md'


def constrained(data, base, tilt):
    weights = np.exp(2. * np.tanh(tilt / 2.))
    p = data[base]
    updated = p * weights[None, :, :]
    scale = np.stack((p[:, 0].sum(axis=1) / updated[:, 0].sum(axis=1),
                      p[:, 1:].sum(axis=(1, 2)) / updated[:, 1:].sum(axis=(1, 2))), axis=1)
    by_zone = np.repeat(scale, (1, 3), axis=1)
    posterior = updated * by_zone[:, :, None]
    np.testing.assert_allclose(posterior[:, 0].sum(axis=1), p[:, 0].sum(axis=1), rtol=0, atol=1e-10)
    np.testing.assert_allclose(posterior.sum(axis=(1, 2)), 1, rtol=0, atol=1e-10)
    day, zone = data['event_day'], data['event_zone']
    rel = (weights[zone] * data['fraction']).sum(axis=1) * by_zone[day, zone]
    return posterior, data[f'voxel_{base}'] - np.log(rel)


def fit(data, objective_weight, ridge):
    base = torch.from_numpy(data['reference'])
    day, zone, band = (torch.from_numpy(data[f'event_{key}']).long() for key in ('day', 'zone', 'band'))
    fraction = torch.from_numpy(data['fraction'])
    obs_weights = torch.from_numpy(objective_weight)
    nr, nb = base.shape[1:]
    beta = torch.zeros((nr, nb), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([beta], max_iter=115, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        weight = torch.exp(2 * torch.tanh(beta / 2.))
        mass = base * weight[None, :, :]
        front = base[:, :1].sum(dim=(1, 2)) / mass[:, :1].sum(dim=(1, 2))
        other = base[:, 1:].sum(dim=(1, 2)) / mass[:, 1:].sum(dim=(1, 2))
        rescale = torch.stack((front, other, other, other), dim=1)
        p = mass * rescale[:, :, None]
        event_correction = (weight[zone] * fraction).sum(dim=1) * rescale[day, zone]
        voxel_delta = -event_correction.log()
        joint_or_band = -p[day, zone, band].log() - p.sum(dim=1)[day, band].log()
        loss = torch.dot((voxel_delta + joint_or_band) / 3, obs_weights) + ridge * beta.square().mean()
        loss.backward()
        return loss

    optimizer.step(closure)
    return beta.detach().numpy()


def validate():
    d, v = load('train'), load('validation')
    train_period = pd.PeriodIndex(d['dates'][d['event_day']].astype(str).tolist(), freq='Q')
    group = np.unique(train_period, return_inverse=True)[1]
    s = np.bincount(group)
    ws = {'equal_event': np.full(len(group), 1 / len(group)), 'equal_quarter': 1 / (len(s) * s[group])}
    baseline = means(measures(v, *forecast(v, 'corrected')))
    score = []
    settings = {}
    for name, objective_weight in ws.items():
        for ridge in (.02, .10, .40):
            beta = fit(d, objective_weight, ridge)
            for strength in (.5, 1.):
                key = f'{name}_{ridge:g}_{strength:g}'
                settings[key] = (strength * beta).tolist()
                m = means(measures(v, *constrained(v, 'corrected', strength * beta)))
                for front in ('front_pos_mae', 'front_zero_mae'):
                    np.testing.assert_allclose(m[front], baseline[front], atol=1e-11)
                admissible = (m['joint_poisson'] < baseline['joint_poisson'] and m['joint_abs'] <= baseline['joint_abs']
                              and m['voxel_nll'] <= baseline['voxel_nll'] + .03)
                score.append({'candidate': key, 'passes': bool(admissible), **m})
    table = pd.DataFrame(score).sort_values(['joint_poisson', 'joint_abs'])
    table.to_csv(HERE / 'front_locked_validation.csv', index=False)
    eligible = table.loc[table.passes, 'candidate']
    proposal = eligible.iloc[0] if len(eligible) else table.iloc[0].candidate
    lock = {'candidate': proposal, 'selected': proposal if len(eligible) else 'corrected', 'proposal_tilt': settings[proposal],
            'eligible': len(eligible), 'train_quarters': dict(zip(map(str, sorted(set(train_period))), s.tolist(), strict=True)),
            'protocol_sha256': digest(PROTOCOL), 'code_sha256': digest(HERE / 'front_locked.py'),
            'train_sha256': digest(HERE / 'input_train.npz'), 'validation_sha256': digest(HERE / 'input_validation.npz')}
    write(HERE / 'front_locked_selection.json', lock)
    print(proposal, 'selected:', lock['selected'])


def evaluate():
    lock = json.loads((HERE / 'front_locked_selection.json').read_text(encoding='utf-8'))
    assert lock['protocol_sha256'] == digest(PROTOCOL) and lock['code_sha256'] == digest(HERE / 'front_locked.py')
    d = load('evaluation')
    baseline = measures(d, *forecast(d, 'corrected'))
    p, voxel = constrained(d, 'corrected', np.array(lock['proposal_tilt']))
    cand = measures(d, p, voxel)
    for key in ('front_pos_mae', 'front_zero_mae'):
        np.testing.assert_allclose(cand[key], baseline[key], atol=1e-10, rtol=0)
    dates = d['dates']
    day = d['event_day']
    nd = len(dates)
    back = d['events'][:, 1].sum(axis=1)
    a, b = (np.abs(table[:, 1].sum(axis=1) * d['mu'] - back) for table in (d['corrected'], p))
    compare = {key: effect(cand[key] - baseline[key], np.ones(nd), dates) for key in ('joint_poisson', 'joint_abs')}
    for key in ('voxel_nll', 'band_event_nll', 'joint_event_nll'):
        compare[key] = effect(np.bincount(day, weights=cand[key] - baseline[key], minlength=nd), np.bincount(day, minlength=nd), dates)
    for sel, key in ((back > 0, 'back_positive'), (back == 0, 'back_zero')):
        compare[key] = {'old': float(a[sel].mean()), 'new': float(b[sel].mean()),
                        **effect(b[sel] - a[sel], np.ones(sel.sum()), dates[sel])}
    out = {'candidate': lock['candidate'], 'selected': lock['selected'], 'baseline': means(baseline),
           'candidate_scores': means(cand), 'paired': compare}
    write(HERE / 'front_locked_evaluation.json', out)
    np.savez(HERE / 'front_locked_predictions.npz', dates=dates, probability=p, mu=d['mu'])
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('validate', 'evaluate'))
    if parser.parse_args().stage == 'validate':
        validate()
    else:
        evaluate()
