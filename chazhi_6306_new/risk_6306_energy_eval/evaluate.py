"""Frozen-score cross-energy evaluation, descriptive baselines and diagnostics."""
import numpy as np
import pandas as pd
from .core import (ARMS, GROUPS, BASELINES, energy_level, probability, alarm_weights,
                   score_group, grade_diagnostics, average_precision, group_mask, table, dump)
from .context import load_prediction, verify_old_scores


def subsets(ctx):
    return {**{p: pair[1] for p, pair in ctx['periods'].items()},
            'AB': np.concatenate([ctx['periods'][p][1] for p in ('A', 'B')])}


def audit_labels(ctx, out):
    counts = []; grades = []; monitoring = []
    selected = [(p, 'evaluation', ids) for p, ids in subsets(ctx).items()]
    selected += [(p, 'training', pair[0]) for p, pair in ctx['periods'].items()]
    for period, split, ids in selected:
        for group, data in ctx['labels'].items():
            xy = data['xy'][ids]; time = data['time'][ids]
            counts.append(dict(period=period, split=split, group=group, days=len(ids), events=int(xy.sum()),
                               positive_days=int((xy.sum((1, 2)) > 0).sum()),
                               positive_cells=int((xy[:, ctx['active']] > 0).sum()),
                               positive_time_bins=int((time > 0).sum())))
        for unit, truth in [('day', ctx['day_grade'][ids]),
                            ('cell_day', ctx['cell_grade'][ids][:, ctx['active']])]:
            for grade in range(4):
                n = int((truth == grade).sum())
                grades.append(dict(period=period, split=split, unit=unit, grade=grade,
                                   units=n, total_units=truth.size, fraction=n/truth.size))
        for status, amount in ctx['samples'].iloc[ids].monitoring_status.value_counts().items():
            monitoring.append(dict(period=period, split=split, monitoring_status=status, days=int(amount)))
    table(out/'audit', 'energy_counts', counts); table(out/'audit', 'grade_counts', grades)
    table(out/'audit', 'monitoring_status', monitoring)
    sample = ctx['samples'].copy(); sample['true_day_grade'] = ctx['day_grade']
    for group, data in ctx['labels'].items(): sample['events_'+group] = data['xy'].sum((1, 2))
    sample['evaluation_period'] = ''
    for p, (_, ids) in ctx['periods'].items(): sample.loc[ids, 'evaluation_period'] = p
    table(out/'audit', 'sample_inventory', sample)
    e = ctx['events'].copy(); e['event_energy_bin'] = energy_level(e.energy_J)
    e['target_usable'] = ctx['samples'].usable.to_numpy()[e.day_index]
    e['evaluation_period'] = sample.evaluation_period.to_numpy()[e.day_index]
    table(out/'audit', 'event_inventory', e)
    table(out/'audit', 'outside_physical_domain', ctx['excluded_events'])
    np.savez_compressed(out/'audit'/'grade_truth.npz', dates=ctx['dates'], cell_grade=ctx['cell_grade'],
                        day_grade=ctx['day_grade'], active_mask=ctx['active'], area_m2=ctx['area'],
                        x_edges=ctx['x_edges'], y_edges=ctx['y_edges'],
                        eval_A=subsets(ctx)['A'], eval_B=subsets(ctx)['B'])
    return pd.DataFrame(counts), pd.DataFrame(grades)


def event_details(ctx, ids, scores, weights, meta):
    e = ctx['events'][ctx['events'].day_index.isin(ids)].copy()
    index = {d: i for i, d in enumerate(ids)}; local = e.day_index.map(index).to_numpy(int)
    y = e.y_index.to_numpy(int); x = e.x_index.to_numpy(int); t = e.time_bin.to_numpy(int)
    out = e[['event_id', 'date', 'datetime', 'energy_J', 'day_index', 'y_index', 'x_index', 'time_bin']].copy()
    for k, v in meta.items(): out[k] = v
    out['event_energy_bin'] = energy_level(e.energy_J)
    out['true_cell_day_grade'] = ctx['cell_grade'][e.day_index, y, x]
    out['true_day_grade'] = ctx['day_grade'][e.day_index]
    selected = scores['xy'][local, y, x]; day = scores['day'][local]
    out['high_energy_cell_score'] = selected; out['high_energy_day_score'] = day
    active = scores['xy'][:, ctx['active']]
    out['spatial_rank_best'] = [1 + int((active[i] > s).sum()) for i, s in zip(local, selected)]
    out['spatial_rank_worst'] = [int((active[i] >= s).sum()) for i, s in zip(local, selected)]
    out['day_rank_best_within_period'] = [1 + int((scores['day'] > s).sum()) for s in day]
    for k, w in weights.items(): out['expected_hit_top'+k] = w[local, y, x]
    top = scores['time'] == scores['time'].max(1, keepdims=True)
    out['expected_time_top1_hit'] = (top/top.sum(1, keepdims=True))[local, t]
    return out


def view_metrics(ctx, ids, pred, period, meta):
    # Z coordinates retain the original train-fitted clipping policy.
    e = ctx['events'][ctx['events'].day_index.isin(ids)].copy()
    e['local'] = e.day_index.map({d: i for i, d in enumerate(ids)})
    ze = np.asarray(ctx['audits'][period]['z_edges'])
    z = np.clip(np.searchsorted(ze, e.z, side='right')-1, 0, len(ze)-2)
    d, x, y, t = [e[k].to_numpy(int) for k in ('local', 'x_index', 'y_index', 'time_bin')]
    active = ctx['active']; nz = len(ze)-1
    masks = dict(xy=active, xz=np.broadcast_to(active.any(0), (nz, active.shape[1])),
                 yz=np.broadcast_to(active.any(1), (nz, active.shape[0])),
                 tx=np.broadcast_to(active.any(0), (4, active.shape[1])),
                 ty=np.broadcast_to(active.any(1), (4, active.shape[0])), tz=np.ones((4, nz), bool))
    indices = dict(xy=(d, y, x), xz=(d, z, x), yz=(d, z, y), tx=(d, t, x), ty=(d, t, y), tz=(d, t, z))
    rows = []
    for group in GROUPS:
        chosen = group_mask(e.energy_J, group)
        for view, coords in indices.items():
            target = np.zeros_like(pred[view], dtype=np.int32)
            np.add.at(target, tuple(a[chosen] for a in coords), 1)
            mask = masks[view]; truth = target[:, mask] > 0
            rows.append(dict(**meta, group=group, view=view, events=int(target.sum()),
                             positive_units=int(truth.sum()), prevalence=float(truth.mean()),
                             ranking_AP=average_precision(truth, probability(pred[view][:, mask]))))
    return rows


def evaluate(ctx, out):
    metrics = []; daily = []; grade_rows = []; event_frames = []; views = []; reproduction = []
    cache = {}; weights_cache = {}
    for period in ('A', 'B'):
        ids = ctx['periods'][period][1]
        for arm in ARMS:
            for seed in (42, 43, 44):
                print(f'Reusing cached predictions: {period} {arm} seed={seed}', flush=True)
                pred = load_prediction(ctx, period, arm, seed)
                scores = {k: probability(pred[k]) for k in ('xy', 'day', 'time')}
                meta = dict(period=period, arm=arm, seed=seed)
                weights = {k: np.stack([alarm_weights(s, ctx['area'], f) for s in scores['xy']])
                           for k, f in ctx['fractions'].items()}
                cache[(period, arm, seed)] = scores; weights_cache[(period, arm, seed)] = weights
                for group, data in ctx['labels'].items():
                    row, detail = score_group(scores, data['xy'][ids], data['time'][ids],
                                              ctx['area'], ctx['fractions'], weights)
                    metrics.append(dict(**meta, group=group, score_role='frozen_high_energy_score', **row))
                    for i, date in enumerate(ctx['dates'][ids]):
                        daily.append(dict(**meta, group=group, date=date, **{k: v[i] for k, v in detail.items()}))
                    if group == 'ge1e5': reproduction.extend(verify_old_scores(ctx, period, arm, seed, pred, row))
                grade_rows.extend(dict(**meta, **r) for r in grade_diagnostics(scores, weights,
                                  ctx['cell_grade'][ids], ctx['day_grade'][ids], ctx['area']))
                event_frames.append(event_details(ctx, ids, scores, weights, meta))
                views.extend(view_metrics(ctx, ids, pred, period, meta))
    # Pool disjoint dates within each seed. Never concatenate different seeds as independent observations.
    ids = subsets(ctx)['AB']
    for arm in ARMS:
        for seed in (42, 43, 44):
            scores = {k: np.concatenate([cache[(p, arm, seed)][k] for p in ('A', 'B')]) for k in ('xy', 'day', 'time')}
            weights = {k: np.concatenate([weights_cache[(p, arm, seed)][k] for p in ('A', 'B')]) for k in ctx['fractions']}
            for group, data in ctx['labels'].items():
                row, _ = score_group(scores, data['xy'][ids], data['time'][ids], ctx['area'], ctx['fractions'], weights)
                metrics.append(dict(period='AB', arm=arm, seed=seed, group=group,
                                    score_role='frozen_high_energy_score', **row))
            grade_rows.extend(dict(period='AB', arm=arm, seed=seed, **r) for r in grade_diagnostics(
                              scores, weights, ctx['cell_grade'][ids], ctx['day_grade'][ids], ctx['area']))
    # Predeclared baselines use ONLY usable training targets preceding the corresponding period.
    base_cache = {}
    for period, (train, ids) in ctx['periods'].items():
        for group in GROUPS:
            for arm in BASELINES:
                target_group = 'ge1e5' if arm == 'history_ge1e5' else group
                data = ctx['labels'][target_group]
                if arm == 'uniform_area':
                    spatial = np.ones(ctx['area'].shape); time = np.ones(4); day = 1.
                else:
                    spatial = probability(data['xy'][train].mean(0))
                    time = probability(data['time'][train].mean(0))
                    day = float(probability(data['xy'][train].sum((1, 2)).mean()))
                scores = dict(xy=np.broadcast_to(spatial, (len(ids), *spatial.shape)),
                              time=np.broadcast_to(time, (len(ids), 4)), day=np.full(len(ids), day))
                base_cache[(period, arm, group)] = scores
                row, _ = score_group(scores, ctx['labels'][group]['xy'][ids], ctx['labels'][group]['time'][ids],
                                     ctx['area'], ctx['fractions'])
                metrics.append(dict(period=period, arm=arm, seed=-1, group=group, score_role='descriptive_baseline',
                                    baseline_training_events=int(data['xy'][train].sum()) if arm != 'uniform_area' else None, **row))
    for group in GROUPS:
        for arm in BASELINES:
            scores = {k: np.concatenate([base_cache[(p, arm, group)][k] for p in ('A', 'B')]) for k in ('xy', 'day', 'time')}
            row, _ = score_group(scores, ctx['labels'][group]['xy'][ids := subsets(ctx)['AB']],
                                 ctx['labels'][group]['time'][ids], ctx['area'], ctx['fractions'])
            metrics.append(dict(period='AB', arm=arm, seed=-1, group=group, score_role='descriptive_baseline', **row))
    frame = table(out, 'stratified_metrics', metrics)
    table(out, 'daily_coverage', daily); table(out, 'grade_score_diagnostics', grade_rows)
    table(out, 'event_diagnostics', pd.concat(event_frames, ignore_index=True))
    table(out, 'six_view_ranking_AP', views); table(out/'audit', 'high_energy_reproduction', reproduction)
    summary, paired = comparisons(frame)
    table(out, 'metrics_seed_summary', summary); table(out, 'paired_comparisons', paired)
    return frame, summary


def comparisons(frame):
    columns = ['cell_AP', 'day_AP', 'time_bin_AP', 'event_time_top1_recall', 'recall_top5', 'recall_top10', 'recall_top20']
    summaries = []
    for (period, arm, group), g in frame.groupby(['period', 'arm', 'group'], sort=False):
        for metric in columns:
            values = g[metric].dropna()
            summaries.append(dict(period=period, arm=arm, group=group, metric=metric,
                                  independent_events=int(g.events.iloc[0]), evaluation_days=int(g.days.iloc[0]),
                                  n_scores=len(values), mean=values.mean(),
                                  seed_sd=values.std(ddof=1) if len(values) > 1 else None,
                                  minimum=values.min(), maximum=values.max()))
    pairs = [('common_engineering', 'common_micro'), ('independent_engineering', 'independent_micro'),
             ('common_engineering', 'independent_engineering'), ('common_micro', 'independent_micro')]
    rows = []
    for period in ('A', 'B', 'AB'):
        for group in GROUPS:
            for seed in (42, 43, 44):
                part = frame[(frame.period == period) & (frame.group == group)]
                g = part[part.seed == seed].set_index('arm')
                base = part[part.seed == -1].set_index('arm')
                comparisons_ = [(a, b, g.loc[a], g.loc[b]) for a, b in pairs]
                comparisons_ += [(a, b, g.loc[a], base.loc[b]) for a in ARMS for b in BASELINES]
                for left, right, a, b in comparisons_:
                    for metric in columns:
                        rows.append(dict(period=period, group=group, seed=seed, left=left, right=right,
                                         metric=metric, left_value=a[metric], right_value=b[metric],
                                         delta_left_minus_right=a[metric]-b[metric]))
    return pd.DataFrame(summaries), pd.DataFrame(rows)
