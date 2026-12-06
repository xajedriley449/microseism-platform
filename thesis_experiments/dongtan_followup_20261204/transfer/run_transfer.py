"""Chronological conditional-location replay using the recovered Dongtan catalogues."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits

from intake import CAD_ITEMS, CAD_LABELS, CATALOGUES, PROJECT, WORKSPACE, historical_frames, monthly_fronts

sys.path[:0] = [str(PROJECT / 'dongtan_prior_experiment/transfer'), str(PROJECT / 'dongtan_prior_experiment')]
from d_initial_replay import _scope, _paired_14day_interval
from d_map_6307 import DESIGN_6307, REGISTERED_DRAWING, register_plan, receiver_grid
from data import load_data
from donor_only_transfer import _read, _sha, _write
from four_fold_model import fit_engineering, predict_engineering_log_mass
from four_fold_replay import (CAD_REGISTRATION, DOMAIN, OUTLINE_6303, OUTLINES, _top_hits,
                              event_cells, feature_only, load_outlines, make_geometry)


DONORS = ('6303', '6304', '6305')
ALL_FACES = (*DONORS, '6306')
BLEND = (0.0, 0.25, 0.5, 1.0)
C_BAND_STRENGTH = 0.25
FAMILIES = ('static', 'matched_front')
ARMS = ('D', 'D_plus_C')


def support(case_rows, threshold=100_000):
    rows = case_rows.loc[case_rows['in_map'] & case_rows['energy_j'].ge(threshold)].copy()
    assert not rows['event_id'].duplicated().any()
    return rows


def training_input(face, geometry, rows):
    g = geometry[face]
    return {**feature_only(g), 'event_indices': event_cells(rows, g)}


def fit_donors(donors, geometry, cases):
    d_inputs, c_inputs = [], []
    for face in donors:
        rows = cases[face]
        d_inputs.append(training_input(face, geometry, support(rows)))
        c_inputs.append(training_input(face, geometry, support(rows, 10_000).query('energy_j < 100000')))
    return {'D': fit_engineering(d_inputs, 'ridge_loglinear'),
            'C': fit_engineering(c_inputs, 'ridge_loglinear')}


def receiver_maps(receiver, fit):
    base_log = receiver['log_base']
    g = feature_only(receiver)
    d_log = predict_engineering_log_mass(g, fit['D'])
    c_log = predict_engineering_log_mass(g, fit['C'])
    return {'geometry': np.exp(base_log), 'D': np.exp(d_log),
            'D_plus_C': softmax(d_log + C_BAND_STRENGTH * (c_log - base_log))}


def front_factors(geometry, low_u, high_u, low_v, high_v):
    """Archived spatial front formula. Apply a fixed five-point rule over CAD bounds."""
    if not np.isfinite([low_u, high_u, low_v, high_v]).all() or high_v <= low_v or high_u < low_u:
        raise ValueError('Invalid front and lane geometry')
    x, y = [(e[:-1] + e[1:]) / 2 for e in geometry['edges']]
    outside_lane = np.maximum.reduce((low_v - y, np.zeros_like(y), y - high_v))
    transverse = 0.07 + np.exp(-0.5 * (outside_lane / 55) ** 2)
    factors = []
    for front in np.linspace(low_u, high_u, 5 if high_u > low_u else 1):
        behind = front - x
        along = (0.04 + expit(behind / 30) * np.exp(-np.maximum(behind, 0) / 260)
                 + 0.35 * np.exp(-0.5 * (behind / 85) ** 2))
        factors.append(np.outer(transverse, along).ravel())
    return np.stack(factors)


def normalized_mixture(maps, arm, weight, fronts):
    geometry = maps['geometry']
    mixed = (1 - weight) * geometry + weight * maps[arm]
    if fronts is not None:
        phase = fronts * mixed
        mixed = (phase / phase.sum(axis=1, keepdims=True)).mean(axis=0)
    assert np.isfinite(mixed).all() and (mixed > 0).all()
    np.testing.assert_allclose(mixed.sum(), 1, atol=1e-12, rtol=0)
    return mixed


def phase_groups(face, geometry, target, front_rows, target_daily):
    if face == '6306':
        sources = target_daily.loc[target_daily['documented_position_available']]
        lo_v, hi_v = geometry['edges'][1][[0, -1]]
        for day, points in target.loc[target['day'].isin(sources.index)].groupby('day'):
            row = sources.loc[day]
            limit = day - pd.Timedelta(days=2)
            assert row['position_asof_day'] <= limit and row['production_asof_day'] <= limit
            low, high = row[['v_min_m_d2', 'v_max_m_d2']]
            if not np.isfinite([low, high]).all() or high <= low:
                low, high = lo_v, hi_v
            front = float(row['face_u_m_d2'])
            yield points, front_factors(geometry, front, front, low, high), str(limit.date()), front, front
    else:
        months = front_rows.loc[front_rows['face'].eq(face)].set_index('month')
        for month, points in target.groupby(target['day'].dt.strftime('%Y-%m')):
            record = months.loc[month]
            limits = record[['front_low_u_m', 'front_high_u_m', 'lane_low_v_m', 'lane_high_v_m']]
            yield points, front_factors(geometry, *limits), f'CAD month interval {month}', limits.iloc[0], limits.iloc[1]


def records(face, geometry, targets, front_rows, target_daily, family):
    if family == 'static':
        return [(targets, None, 'static CAD', None, None)]
    return phase_groups(face, geometry, targets, front_rows, target_daily)


def choose_weights(donors, geometry, cases, front_rows, target_daily=None):
    """Choose convex blend weights solely from equal-face donor holdouts."""
    score = []
    for face in donors:
        train = tuple(other for other in donors if other != face)
        assert face not in train
        fit = fit_donors(train, geometry, cases)
        g = geometry[face]
        maps = receiver_maps(g, fit)
        for family in FAMILIES:
            groups = list(records(face, g, support(cases[face]), front_rows, target_daily, family))
            cells = [event_cells(points, g) for points, *_ in groups]
            for arm in ARMS:
                for weight in BLEND:
                    log_scores = [np.log(normalized_mixture(maps, arm, weight, group[1])[ids])
                                  for group, ids in zip(groups, cells, strict=True)]
                    score.append({'held_face': face, 'train_faces': list(train), 'family': family,
                                  'arm': arm, 'weight': weight, 'score': float(-np.concatenate(log_scores).mean())})
    fold_table = pd.DataFrame(score)
    averaged = fold_table.groupby(['family', 'arm', 'weight'], as_index=False)['score'].mean()
    best = averaged.sort_values(['score', 'weight']).drop_duplicates(['family', 'arm'])
    weights = {family: {arm: float(best.loc[(best['family'] == family) & (best['arm'] == arm), 'weight'].iloc[0])
                        for arm in ARMS} for family in FAMILIES}
    for (family, arm), group in averaged.groupby(['family', 'arm']):
        assert group.loc[group['weight'].eq(weights[family][arm]), 'score'].iloc[0] <= group.loc[group['weight'].eq(0), 'score'].iloc[0]
    return weights, fold_table, averaged


def score_receiver(face, geometry, fit, target, front_rows, target_daily, weights, scope):
    maps = receiver_maps(geometry, fit)
    rows = []
    for family in FAMILIES:
        for points, front, context, front_low, front_high in records(face, geometry, target, front_rows, target_daily, family):
            output = points[['event_id', 'day', 'u_m', 'v_m', 'energy_j']].copy()
            output['face'] = face
            output['scope'] = scope
            output['family'] = family
            output['context'] = context
            output['front_low_u_m'] = np.nan if front_low is None else front_low
            output['front_high_u_m'] = np.nan if front_high is None else front_high
            indices = event_cells(points, geometry)
            variants = {'geometry': ('D', 0.0)}
            for arm in ARMS:
                variants[f'{arm}_selected'] = (arm, weights[family][arm])
                variants[f'{arm}_full'] = (arm, 1.0)
            for name, (arm, weight) in variants.items():
                mass = normalized_mixture(maps, arm, weight, front)
                output[f'{name}_nll'] = -np.log(mass[indices])
                output[f'{name}_hit'] = _top_hits(mass, indices, 0.2)
            rows.append(output)
    result = pd.concat(rows, ignore_index=True)
    assert not result.duplicated(['scope', 'face', 'family', 'event_id']).any()
    return result


def summarize(scores, aggregate=False):
    rows = []
    for (scope, face, family), group in scores.groupby(['scope', 'face', 'family']):
        for arm in ARMS:
            for variant in ('selected', 'full'):
                name = f'{arm}_{variant}'
                delta = group[f'{name}_nll'] - group['geometry_nll']
                rows.append({'scope': scope, 'face': face, 'family': family, 'arm': arm,
                             'variant': variant, 'events': len(group), 'event_days': group['day'].nunique(),
                             'baseline_nll': float(group['geometry_nll'].mean()),
                             'candidate_nll': float(group[f'{name}_nll'].mean()),
                             'delta_nll': float(delta.mean()),
                             'interval_14day': _paired_14day_interval(group, group['day'].min(), delta),
                             'baseline_top20': float(group['geometry_hit'].sum()),
                             'candidate_top20': float(group[f'{name}_hit'].sum())})
    table = pd.DataFrame(rows)
    if aggregate:
        summary = (table.groupby(['scope', 'family', 'arm', 'variant'], as_index=False)
                   [['baseline_nll', 'candidate_nll', 'delta_nll']].mean())
        return table, summary
    return table


def plot_summary(path, summary, coverage):
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), layout='constrained')
    keys = ('6303', '6304', '6305')
    x = np.arange(3)
    axes[0].bar(x - .16, [coverage[f]['catalog_D'] for f in keys], .32, label='时段和面号初筛')
    axes[0].bar(x + .16, [coverage[f]['D_inside_coal_polygon'] for f in keys], .32, label='其中位于本面轮廓')
    axes[0].set(xticks=x, xticklabels=keys, ylabel='D 级事件数', title='档案覆盖')
    axes[0].legend()
    main = summary.query('scope in ["6306_initial_13", "6306_all_54"] and variant == "selected"')
    for i, (arm, subtitle) in enumerate(zip(ARMS, ('D 级供体', 'D 级供体加 C 级校正'), strict=True)):
        sub = main.loc[main['arm'].eq(arm)].set_index(['scope', 'family'])
        labels = [(scope, family) for scope in ('6306_initial_13', '6306_all_54') for family in FAMILIES]
        values = sub.loc[labels, 'delta_nll'].to_numpy()
        interval_low, interval_high = np.asarray(sub.loc[labels, 'interval_14day'].tolist()).T
        errors = np.maximum(0, np.vstack([values - interval_low, interval_high - values]))
        axes[1].bar(np.arange(4) + (.32 * i - .16), values, .32, yerr=errors, capsize=3, label=subtitle)
    axes[1].axhline(0, c='0.4', lw=1)
    axes[1].set(xticks=np.arange(4), xticklabels=['初采\n静态', '初采\n同前缘', '全期\n静态', '全期\n同前缘'],
                ylabel='相对几何基线的 NLL 差（负值更好）', title='6306 整面留出｜供体留出所选权重')
    axes[1].legend(fontsize=8)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plan_maps(out, outlines, geometry, registration, cases, weights):
    design = _read(DESIGN_6307)
    raw_plan = WORKSPACE / design['source']['file']
    assert _sha(raw_plan) == design['source']['sha256']
    assert _sha(REGISTERED_DRAWING) == registration['original_dxf_sha256']
    snapshot = pd.Timestamp(design['source']['native_last_save_local']).tz_localize(None)
    assert all(cases[face]['day'].max() < snapshot for face in ALL_FACES)
    plan, older, cad = register_plan(design, registration, outlines)
    receiver = receiver_grid(plan, list(older.values()), 5)
    fitted = fit_donors(ALL_FACES, geometry, cases)
    maps = receiver_maps(receiver, fitted)
    _, low_v, _, high_v = plan.bounds
    scenarios = {'static': (None, '采前静态'),
                 **{str(m): (front_factors(receiver, m, m, low_v, high_v), f'推进 {m} m') for m in (100, 200, 400)}}
    grid = {'u_edges_m': receiver['edges'][0], 'v_edges_m': receiver['edges'][1],
            'plan_uv_m': np.asarray(plan.exterior.coords)}
    metadata = {}
    fig, axes = plt.subplots(2, 4, figsize=(18, 7), layout='constrained')
    factor = 1_000_000 / 25
    plot = {}
    for key, (front, title) in scenarios.items():
        family = 'static' if front is None else 'matched_front'
        base = normalized_mixture(maps, 'D', 0, front)
        transferred = normalized_mixture(maps, 'D', weights[family]['D'], front)
        added = normalized_mixture(maps, 'D_plus_C', weights[family]['D_plus_C'], front)
        full = normalized_mixture(maps, 'D', 1, front)
        for arm, mass in (('geometry', base), ('D_selected', transferred), ('D_plus_C_selected', added), ('D_full', full)):
            grid[f'{key}_{arm}'] = mass.reshape(receiver['shape'])
        plot[key] = (base.reshape(receiver['shape']), transferred.reshape(receiver['shape']), title)
        metadata[key] = {'D_weight': weights[family]['D'], 'D_plus_C_weight': weights[family]['D_plus_C'],
                         'D_selected_total_variation': float(np.abs(transferred - base).sum() / 2),
                         'D_full_total_variation': float(np.abs(full - base).sum() / 2)}
    vmax = max(max(base.max(), plus.max()) for base, plus, _ in plot.values()) * factor
    for col, (key, (base, plus, title)) in enumerate(plot.items()):
        for row, layer in enumerate((base, plus)):
            ax = axes[row, col]
            chart = ax.pcolormesh(*receiver['edges'], layer * factor, cmap='cividis', vmin=0, vmax=vmax)
            ax.plot(*np.asarray(plan.exterior.coords).T, lw=.9, c='white')
            if key != 'static':
                ax.plot([float(key)] * 2, [low_v, high_v], c='#E8706A', lw=1.3, ls='--')
            ax.set(title=f'{title}｜{("几何", "D 级供体校正")[row]}', aspect='equal', xlabel='沿推进 U（m）')
    axes[0, 0].set_ylabel('横向 V（m）')
    axes[1, 0].set_ylabel('横向 V（m）')
    fig.colorbar(chart, ax=axes, pad=.02, shrink=.75, label='条件位置密度（%/ha）')
    fig.suptitle('6307 给定制图域内发生一次 D 级记录事件时的位置分布')
    fig.savefig(out / '6307_stage_maps.png', dpi=165)
    plt.close(fig)
    np.savez_compressed(out / '6307_stage_maps.npz', **grid)
    _write(out / '6307_stage_maps.json', {
        'design_snapshot': str(snapshot), 'source_sha256': _sha(raw_plan), 'alignment': cad,
        'training': fitted, 'weight_source': '6303–6305 leave-one-donor-face-out; weights frozen before 6306 scoring',
        'recipient_catalogue_input_records': 0, 'scenarios': metadata,
        'scope': 'Conditioned on one D event in the mapped extent, with specified design progress. No measured 6307 prediction or event rate.',
        'adjacent_geometry': '6306 archive outline is a proximity proxy, not evidence that its full nominal footprint had been mined.',
    })


def provenance(out, coverage, sources):
    _write(out / 'protocol.json', {
        'primary_threshold_j_inclusive': 100_000,
        'source_alignment': 'Date and explicit 6303/04/05 labels define archive candidates. Original XYZ and energy are preserved. '
                            'Equal exact events are de-duplicated within disjoint face date windows. XY geometry membership is a separate observation.',
        'history_map': 'Original 5 m grids. Historical faces use registered envelope bounding rectangle plus 300 m. '
                       '6306 remains on its frozen 5 m XYZ support, projected to XY for the transfer check.',
        'fitting': 'Conditional ridge location fit with equal workface weights. Additional C uses 10–100 kJ catalogue position correction '
                   'with pre-fixed exponent 0.25. Convex pool on geometry uses weights [0,.25,.5,1] selected on donor-only workface holdouts.',
        'fronts': 'Same width cross-lane and front multiplier in baseline and transfer. Dated monthly CAD limits are integrated '
                  'at five uniformly spaced positions and re-normalized, supplying a retrospective month interval. '
                  '6306 uses documented D−2 geometry only, without future interpolation.',
        'scope': 'Conditional positions of recorded high-energy cases. Does not use non-record days to claim true zero rates. '
                 'Four-fold is retrospective spatial validation and allows newer donor faces for earlier targets. '
                 'The chronological 6306 initial 13 are already evaluated historically.',
        'coverage': coverage, 'sources_sha256': {str(path): _sha(path) for path in sources},
    })


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    registration, cfg, outlines = _read(CAD_REGISTRATION), _read(DOMAIN), load_outlines()
    geometry = {face: make_geometry(face, outlines, cfg) for face in ALL_FACES}
    monthly = monthly_fronts(outlines)
    cases, historic = historical_frames(geometry, outlines, registration)
    monthly.to_csv(out / 'monthly_cad_fronts.csv', index=False, encoding='utf-8-sig')
    historic.to_csv(out / 'historical_catalogue_audit.csv', index=False, encoding='utf-8-sig')
    coverage = {}
    for face in DONORS:
        frame = cases[face]
        d = frame.loc[frame['energy_j'].ge(100_000)]
        coverage[face] = {'catalogue': len(frame), 'catalog_D': len(d), 'D_in_map': int(d['in_map'].sum()),
                          'D_inside_coal_polygon': int(d[f'xy_in_{face}'].sum()),
                          'D_inside_6306_polygon': int(d['xy_in_6306'].sum()),
                          'D_event_days': d['day'].nunique()}
        assert frame['day'].max() < pd.Timestamp(cfg['calendar'][0])
    sources = [*CATALOGUES, CAD_ITEMS, CAD_LABELS, CAD_REGISTRATION, DOMAIN, OUTLINE_6303, OUTLINES,
               PROJECT / 'data/source/events_local.csv', PROJECT / 'data/source/manifest.json',
               Path(__file__), Path(__file__).with_name('intake.py')]
    provenance(out, coverage, sources)

    # Train and select every chronological candidate before reading the receiver outcomes.
    coal_body_cases = {face: frame.assign(in_map=frame['in_map'] & frame[f'xy_in_{face}'])
                       for face, frame in cases.items()}
    candidate = {'all_donors': (DONORS, cases), 'no_6305': (('6303', '6304'), cases),
                 'inside_donor_coal': (DONORS, coal_body_cases)}
    learned, weight_evidence = {}, []
    for mode, (donors, training_cases) in candidate.items():
        weights, folds, _ = choose_weights(donors, geometry, training_cases, monthly)
        fit = fit_donors(donors, geometry, training_cases)
        learned[mode] = {'weights': weights, 'fit': fit}
        folds['mode'] = mode
        weight_evidence.append(folds)
    _write(out / 'frozen_chronological_fits.json', learned)
    pd.concat(weight_evidence, ignore_index=True).to_csv(out / 'donor_weight_selection.csv', index=False, encoding='utf-8-sig')

    data = load_data()
    daily, labels = _scope(data)
    initial = labels.loc[labels['day'].isin(daily.index[daily['in_primary_scope']])]
    assert len(initial) == 13 and len(labels) == 54
    main = learned['all_donors']
    scores = []
    for key, target in (('initial_13', initial), ('all_54', labels)):
        for mode, recipe in learned.items():
            suffix = '' if mode == 'all_donors' else f'_{mode}'
            scores.append(score_receiver('6306', geometry['6306'], recipe['fit'], target, monthly,
                                         daily, recipe['weights'], f'6306_{key}{suffix}'))
    result = pd.concat(scores, ignore_index=True)
    result.to_csv(out / '6306_paired_events.csv', index=False, encoding='utf-8-sig')
    main_table = summarize(result)
    main_table.to_csv(out / '6306_summary.csv', index=False, encoding='utf-8-sig')
    plot_summary(out / '6306_transfer_summary.png', main_table, coverage)

    cases['6306'] = data.events.rename(columns={'local_x_m': 'u_m', 'local_y_m': 'v_m'}).assign(in_map=True)
    assert len(support(cases['6306'])) == 54
    spatial_weights = {}
    four_scores = []
    for held in ALL_FACES:
        if held == '6306':
            recipe = main
        else:
            donors = tuple(other for other in ALL_FACES if other != held)
            weights, folds, _ = choose_weights(donors, geometry, cases, monthly, daily)
            recipe = {'weights': weights, 'fit': fit_donors(donors, geometry, cases)}
        assert held not in {entry['face_id'] for entry in recipe['fit']['D']['donors']}
        spatial_weights[held] = recipe['weights']
        four_scores.append(score_receiver(held, geometry[held], recipe['fit'], support(cases[held]),
                                          monthly, daily, recipe['weights'], 'four_workface_holdouts'))
    four_result = pd.concat(four_scores, ignore_index=True)
    four_result.to_csv(out / 'four_fold_paired_events.csv', index=False, encoding='utf-8-sig')
    four_summary, four_equal = summarize(four_result, aggregate=True)
    four_summary.to_csv(out / 'four_fold_summary.csv', index=False, encoding='utf-8-sig')
    four_equal.to_csv(out / 'four_fold_equal_face_summary.csv', index=False, encoding='utf-8-sig')
    _write(out / 'four_fold_weights.json', spatial_weights)
    plan_maps(out, outlines, geometry, registration, cases, main['weights'])
    _write(out / 'verified_outputs.json', {path.name: _sha(path) for path in out.iterdir() if path.is_file()})
    return main_table


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        summary = run(args.output)
    print(summary.loc[summary['scope'].isin(['6306_initial_13', '6306_all_54'])].to_string(index=False))
