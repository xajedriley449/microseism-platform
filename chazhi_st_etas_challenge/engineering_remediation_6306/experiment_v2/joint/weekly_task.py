"""Fit like-for-like baselines for one genuinely seven-day-ahead target."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, xlogy
from sklearn.metrics import average_precision_score

from fit_joint import HERE, digest, write

PROJECT = HERE.parents[2]
WORKSPACE = PROJECT.parent
sys.path.insert(0, str(PROJECT / 'regional_replay_6306'))
from replay_regions import MINING, Regions, replay

COHORT = WORKSPACE / 'chazhi_st_event_process/results/v3_marked_process/6306/cohort.csv'
PROTOCOL = HERE / '七日任务协议.md'
ZONES = ('front', 'back')


def build_samples():
    site = replay.frozen_replay.load_site('6306')
    dates = pd.DatetimeIndex(site.dates)
    cohort = pd.read_csv(COHORT).set_index('date').loc[dates.strftime('%Y-%m-%d')]
    settings = pd.read_csv(MINING).set_index('source_day').reindex(cohort.index)
    face = settings.face_u_m.where(settings.chainage_status.eq('reported_valid')).to_numpy()
    good = cohort.eligible.to_numpy() == 1
    season = cohort.split.to_numpy()
    day = site.times.astype(int)
    above = site.energy_j >= 1e4
    regions = Regions(*site.edges[:2])
    rows = []
    for d in np.flatnonzero(dates.dayofweek == 0):
        start = d - 2
        end = d + 7
        if d < 29 or end > len(dates) or not good[d:end].all() or np.any(season[d:end] != season[d]) or not np.isfinite(face[start]):
            continue
        replay_mask = regions.labels(face[start])
        membership = replay_mask[site.voxels[:, 0], site.voxels[:, 1]]
        previous = (day <= start) & (day >= d - 29) & good[day]
        future = (day >= d) & (day < end) & above
        observed_days = int(good[d - 29:start + 1].sum())
        advance = face[start] - face[start - 7]
        for zone, label in enumerate(ZONES):
            phase = membership == zone
            recent_high = int((previous & phase & above).sum())
            recent_other = int((previous & phase & ~above).sum())
            rows.append({'date': dates[d].date().isoformat(), 'split': season[d], 'zone': label,
                         'n': int((future & phase).sum()), 'observed_days': observed_days,
                         'recent_high': recent_high, 'recent_other': recent_other,
                         'face': face[start], 'advance': advance if np.isfinite(advance) else 0.})
    return pd.DataFrame(rows)


def design(frame):
    return np.column_stack((np.log1p(frame.recent_high), np.log1p(frame.recent_other),
                            frame.observed_days / 28., frame.face, frame.advance))


def fit_rate(matrix, y, ridge, likelihood):
    target = (y > 0).astype(float) if likelihood == 'bernoulli' else y
    offset = np.mean(target)
    initial = np.zeros(matrix.shape[1])
    initial[0] = np.log(offset / (1 - offset)) if likelihood == 'bernoulli' else np.log(offset)

    def value(beta):
        loc = matrix @ beta
        mean = expit(loc) if likelihood == 'bernoulli' else np.exp(np.clip(loc, -20., 20.))
        cumulant = np.logaddexp(0, loc) if likelihood == 'bernoulli' else mean
        penalty = beta.copy()
        penalty[0] = 0.
        return np.mean(cumulant - target * loc) + ridge * (penalty @ penalty) / 2, matrix.T @ (mean - target) / len(target) + ridge * penalty

    fit = minimize(value, initial, jac=True, method='L-BFGS-B', bounds=[(-4., 4.)] * len(initial))
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def probability(base, sample, method, ridge):
    n = base.n.to_numpy()
    if method == 'fixed':
        return np.full(len(sample), ((n > 0).sum() + .5) / (len(base) + 1.))
    if method == 'recent':
        return -np.expm1(-7 * (sample.recent_high.to_numpy() + 14 * n.mean() / 7) / (sample.observed_days.to_numpy() + 14))
    a = design(base)
    center, scale = a.mean(axis=0), np.maximum(a.std(axis=0), 1e-2)
    a = np.column_stack((np.ones(len(a)), np.clip((a - center) / scale, -4., 4.)))
    b = np.column_stack((np.ones(len(sample)), np.clip((design(sample) - center) / scale, -4., 4.)))
    loc = b @ fit_rate(a, n, ridge, method)
    return expit(loc) if method == 'bernoulli' else -np.expm1(-np.exp(loc))


def scores(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -xlogy(y, p) - xlogy(~y, 1 - p), (p - y)**2


def reports(frame):
    out = {}
    for (method, zone), tab in frame.groupby(['model', 'zone']):
        actual = tab.n.to_numpy() > 0
        p = tab.prob.to_numpy()
        nll, brier = scores(actual, p)
        out.setdefault(method, {})[zone] = {'weeks': len(tab), 'positive_weeks': int(actual.sum()),
                                            'events': int(tab.n.sum()), 'nll': float(nll.mean()), 'brier': float(brier.mean()),
                                            'AP': float(average_precision_score(actual, p)) if actual.any() else None,
                                            'mean_probability': float(p.mean())}
    return out


def paired_effect(dates, diff):
    index = pd.DatetimeIndex(dates)
    partitions = {'month': index.strftime('%Y-%m'), 'four_week': (index - index[0]).days // 28}
    output = {'difference': float(diff.mean())}
    random = np.random.default_rng(630607)
    for name, groups in partitions.items():
        inverse = np.unique(groups, return_inverse=True)[1]
        length = np.bincount(inverse)
        totals = np.bincount(inverse, weights=diff)
        draw = random.integers(0, len(length), size=(20000, len(length)))
        simulated = totals[draw].sum(axis=1) / length[draw].sum(axis=1)
        output[f'{name}_ci95'] = np.quantile(simulated, [.025, .975]).tolist()
    return output


def report_pairs(pred, selected):
    out = {}
    for zone in ZONES:
        tab = pred.loc[pred.zone.eq(zone)]
        p = tab.pivot(index='date', columns='model', values='prob').sort_index()
        actual = tab.loc[tab.model.eq(selected)].set_index('date').reindex(p.index).n.to_numpy() > 0
        candidate = scores(actual, p[selected].to_numpy())
        comparisons = {}
        for control in p.columns.drop(selected):
            alternative = scores(actual, p[control].to_numpy())
            comparisons[control] = {k: paired_effect(p.index, x - y) for k, x, y in zip(('nll', 'brier'), candidate, alternative, strict=True)}
        out[zone] = comparisons
    return out


def main(phase):
    samples = build_samples()
    phase = {'validate': 'validation', 'evaluate': 'evaluation'}[phase]
    train = samples[samples.split == 'train']
    target = samples[samples.split == phase]
    designs = [('fixed', 0.), ('recent', 0.)] + [(m, r) for m in ('bernoulli', 'poisson') for r in (.02, .1, .5)]
    lock_file = HERE / 'weekly_lock.json'
    signature = {'code_sha256': digest(Path(__file__)), 'protocol_sha256': digest(PROTOCOL), 'cohort_sha256': digest(COHORT)}
    if phase == 'evaluation':
        lock = json.loads(lock_file.read_text(encoding='utf-8'))
        assert lock['provenance'] == signature
        designs = [choice for choice in designs if f'{choice[0]}_{choice[1]:g}' in ('fixed_0', 'recent_0', lock['selected'])]
    arms = []
    for method, ridge in designs:
        for zone in ZONES:
            test = target.loc[target.zone == zone]
            p = probability(train.loc[train.zone == zone], test, method, ridge)
            arms.append(test.assign(model=f'{method}_{ridge:g}', prob=p))
    pred = pd.concat(arms)
    table = reports(pred)
    counts = {split: {zone: int((samples.loc[(samples.zone == zone) & (samples.split == split), 'n'] > 0).sum())
                      for zone in ZONES} for split in ('train', phase)}
    if phase == 'validation':
        selected = min(table, key=lambda key: np.mean([r['nll'] for r in table[key].values()]))
        write(lock_file, {'selected': selected, 'provenance': signature,
                          'train_weeks': len(train) // 2, 'split_positive_weeks': counts})
    else:
        selected = lock['selected']
    pred.to_csv(HERE / f'weekly_{phase}_predictions.csv', index=False)
    result = {'selected': selected, 'measures': table}
    if phase == 'evaluation':
        result['selected_minus_controls'] = report_pairs(pred, selected)
    write(HERE / f'weekly_{phase}_metrics.json', result)
    print(selected, counts, json.dumps(table.get(selected), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('validate', 'evaluate'))
    main(parser.parse_args().phase)
