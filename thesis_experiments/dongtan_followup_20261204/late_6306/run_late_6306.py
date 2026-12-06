"""Replay the frozen 63上06 D-level models on the 2025 event-day archive."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE / 'transfer'))
from run_transfer import (CAD_REGISTRATION, DOMAIN, OUTLINES, PROJECT, WORKSPACE,
                          _paired_14day_interval, _read, _sha, _top_hits, _write,
                          event_cells, front_factors, load_outlines, make_geometry,
                          normalized_mixture, receiver_maps)


REPORT = Path('D:/Backup/xwechat_files/wxid_6ulvwxffy86j22_a347/msg/file/2026-11') / '6306大能量情况统计（2025.10.20）.xls'
CATALOGUE = WORKSPACE / 'all_data/东滩/6306工作面2022-02-10至2026-12-04(1).xls'
PREVIOUS = BASE / 'transfer/results'
FITS = PREVIOUS / 'frozen_chronological_fits.json'
PREVIOUS_SCORES = PREVIOUS / '6306_paired_events.csv'
CALIBRATION = PROJECT / 'data/reference/mining_calibration.json'
CALIBRATION_PAIRS = WORKSPACE / 'chazhi_6306_new2/input/output/auxiliary/mining_monthly_calibration.csv'
MODEL_SOURCE = PROJECT / 'dongtan_prior_experiment/transfer/four_fold_model.py'
TRANSFER_SOURCE = BASE / 'transfer/run_transfer.py'
ARMS = ('geometry', 'D', 'D_plus_C')
D_THRESHOLD_J = 100_000
LOCATION = re.compile(r'^63上06采空区，距离63上06工作面轨顺(\d+)米，距工作面煤壁后方(\d+)米，顶板上方(\d+)米$')


def timestamp(dates, times):
    return pd.to_datetime(dates.dt.strftime('%Y-%m-%d') + ' ' + times.astype(str),
                          format='%Y-%m-%d %H:%M:%S')


def read_cases(report, catalogue, registration, domain):
    annotations = pd.read_excel(report, sheet_name='历来', header=1, engine='xlrd')
    annotations['report_excel_row'] = annotations.index + 3
    annotations['timestamp'] = timestamp(annotations['日期'], annotations['时间'])
    annotations = annotations.loc[annotations['timestamp'].dt.year.eq(2025),
                                  ['timestamp', 'report_excel_row', '序号', '能量[J]', '进尺[m]', '采空区微震事件位置']].rename(
        columns={'序号': 'report_id', '能量[J]': 'report_energy_j', '进尺[m]': 'advance_m',
                 '采空区微震事件位置': 'report_location'})
    distances = annotations['report_location'].str.extract(LOCATION).astype(int)
    distances.columns = ['reported_to_track_m', 'reported_behind_front_m', 'reported_above_roof_m']
    annotations = pd.concat([annotations, distances], axis=1)
    # The file suffix is .xls, but the actual container is XLSX.
    with catalogue.open('rb') as stream:
        original = pd.read_excel(stream, sheet_name=0, engine='openpyxl')
    original['catalogue_excel_row'] = original.index + 2
    original['timestamp'] = timestamp(original['Data'], original['CZAS'])
    events = original.loc[original['timestamp'].dt.year.eq(2025) & original['ENERGIA'].ge(D_THRESHOLD_J),
                          ['timestamp', 'catalogue_excel_row', 'X', 'Y', 'Z', 'ENERGIA']].rename(
        columns={'X': 'world_x_m', 'Y': 'world_y_m', 'Z': 'catalogue_z_m', 'ENERGIA': 'energy_j'})
    cases = annotations.merge(events, on='timestamp', how='outer', validate='one_to_one', indicator=True)
    cases = cases.sort_values('timestamp').reset_index(drop=True)
    if len(cases) != 7 or not cases['_merge'].eq('both').all():
        raise ValueError('The seven 2025 D-level records and report entries must match one-to-one by second')
    cases = cases.drop(columns='_merge')
    cases['energy_catalogue_minus_report_j'] = cases['energy_j'] - cases['report_energy_j']
    if not cases['energy_catalogue_minus_report_j'].abs().le(500).all():
        raise ValueError('A joined event energy differs by more than the annotation rounding allowance')
    cases['day'] = cases['timestamp'].dt.normalize()
    cases['event_id'] = cases['timestamp'].dt.strftime('6306:%Y%m%dT%H%M%S')
    cases['report_id'] = cases['report_id'].astype(int)

    theta = np.deg2rad(registration['clockwise_degrees'])
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    cases[['u_m', 'v_m']] = ((cases[['world_x_m', 'world_y_m']].to_numpy()
                             - registration['origin_world_xy_m']) @ rotation)
    for axis, column in zip('xyz', ('u_m', 'v_m', 'catalogue_z_m'), strict=True):
        if not cases[column].between(domain[f'{axis}_min_m'], domain[f'{axis}_max_m']).all():
            raise ValueError(f'Event outside the original support on {axis.upper()}')
    return cases


def lane_at(polygon, u):
    _, low, _, high = polygon.bounds
    section = polygon.intersection(LineString([(u, low - 1), (u, high + 1)]))
    _, v_low, _, v_high = section.bounds
    if not np.isfinite([v_low, v_high]).all() or not v_low < v_high:
        raise ValueError(f'Coal-face cross section is unavailable at U={u}')
    return float(v_low), float(v_high)


def geometric_check(cases, polygon, offset):
    cases['front_u_m'] = cases['advance_m'] + offset
    cases[['front_lane_low_v_m', 'front_lane_high_v_m']] = [lane_at(polygon, u) for u in cases['front_u_m']]
    cases['calculated_behind_front_m'] = cases['front_u_m'] - cases['u_m']
    # Archived transverse orientation for 6306 puts the track at the +V edge.
    track_edge_at_event = np.array([lane_at(polygon, u)[1] for u in cases['u_m']])
    cases['calculated_to_track_v_m'] = track_edge_at_event - cases['v_m']
    cases['behind_front_residual_m'] = cases['calculated_behind_front_m'] - cases['reported_behind_front_m']
    cases['track_distance_residual_m'] = cases['calculated_to_track_v_m'] - cases['reported_to_track_m']
    cases['implied_roof_catalogue_z_m'] = cases['catalogue_z_m'] - cases['reported_above_roof_m']
    cases['inside_6306_cad_outline'] = [polygon.covers(Point(u, v)) for u, v in zip(cases['u_m'], cases['v_m'], strict=True)]
    assert cases['inside_6306_cad_outline'].all() and cases['calculated_behind_front_m'].gt(0).all()
    return cases


def score_events(cases, geometry, maps, weights):
    indexed = cases.assign(cell=event_cells(cases, geometry))
    outputs = []
    for row in indexed.itertuples(index=False):
        front = front_factors(geometry, row.front_u_m, row.front_u_m,
                              row.front_lane_low_v_m, row.front_lane_high_v_m)
        for family, factor in [('static', None), ('matched_front', front)]:
            for arm in ARMS:
                weight = 0.0 if arm == 'geometry' else weights[family][arm]
                mass = normalized_mixture(maps, arm, weight, factor)
                cell_mass = mass[row.cell]
                outputs.append({'event_id': row.event_id, 'day': row.day, 'report_id': row.report_id,
                                'family': family, 'model': arm, 'frozen_weight': weight,
                                'mass_at_event': cell_mass, 'nll': -np.log(cell_mass),
                                'top20_credit': _top_hits(mass, np.array([row.cell]), 0.2)[0]})
    rows = pd.DataFrame(outputs)
    baseline = rows.loc[rows['model'].eq('geometry'), ['event_id', 'family', 'nll']].rename(
        columns={'nll': 'geometry_nll'})
    rows = rows.merge(baseline, on=['event_id', 'family'], validate='many_to_one')
    rows['paired_delta_nll'] = rows['nll'] - rows['geometry_nll']
    return rows


def verify_frozen_scores(geometry, polygon, maps, weights):
    earlier = pd.read_csv(PREVIOUS_SCORES).query('scope == "6306_all_54"')
    for family, old in earlier.groupby('family'):
        assert len(old) == 54
        indices = event_cells(old, geometry)
        for arm, name in [('geometry', 'geometry'), ('D', 'D_selected'), ('D_plus_C', 'D_plus_C_selected')]:
            weight = 0.0 if arm == 'geometry' else weights[family][arm]
            if family == 'static':
                mass = normalized_mixture(maps, arm, weight, None)
                nll, hit = -np.log(mass[indices]), _top_hits(mass, indices, .2)
            else:
                nll, hit = [], []
                for cell, u in zip(indices, old['front_low_u_m'], strict=True):
                    factor = front_factors(geometry, u, u, *lane_at(polygon, u))
                    mass = normalized_mixture(maps, arm, weight, factor)
                    nll.append(-np.log(mass[cell]))
                    hit.append(_top_hits(mass, np.array([cell]), .2)[0])
            np.testing.assert_allclose(nll, old[f'{name}_nll'], rtol=0, atol=1e-12)
            np.testing.assert_allclose(hit, old[f'{name}_hit'], rtol=0, atol=1e-12)


def summarize(scores):
    rows = []
    scopes = {'primary_all_7': scores, 'omit_2025_01_10': scores.loc[scores['report_id'].ne(53)]}
    for scope, scoped in scopes.items():
        for (family, arm), group in scoped.groupby(['family', 'model'], sort=False):
            assert len(group) == (7 if scope == 'primary_all_7' else 6)
            delta = group['paired_delta_nll']
            interval = _paired_14day_interval(group, group['day'].min(), delta)
            leave_one_out = (delta.sum() - delta) / (len(delta) - 1)
            rows.append({'scope': scope, 'family': family, 'model': arm,
                         'frozen_weight': group['frozen_weight'].iat[0], 'n': len(group),
                         'mean_nll': group['nll'].mean(), 'top20_hits': group['top20_credit'].sum(),
                         'mean_delta_vs_same_context_geometry': delta.mean(),
                         'descriptive_14day_resampling_low': interval[0],
                         'descriptive_14day_resampling_high': interval[1],
                         'leave_one_out_mean_delta_min': leave_one_out.min(),
                         'leave_one_out_mean_delta_max': leave_one_out.max(),
                         'n_events_better_than_geometry': int((delta < -1e-12).sum())})
    return pd.DataFrame(rows)


def plot(path, matched, scores):
    plt.rcParams.update({'font.family': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'], 'axes.unicode_minus': False})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.4), layout='constrained')
    x = np.arange(len(matched))
    for family, label, clr, offset in [('static', '静态', '#64748B', -.17),
                                        ('matched_front', '同事件日煤壁', '#C76C39', .17)]:
        data = scores.loc[scores['family'].eq(family) & scores['model'].eq('D')].set_index('event_id')
        axes[0].bar(x + offset, data.loc[matched['event_id'], 'paired_delta_nll'], .33, color=clr, label=label)
    axes[0].axhline(0, color='#333333', linewidth=.8)
    axes[0].set(ylabel='相对几何的落点负对数评分差', title='冻结 D 级供体校正')
    axes[0].legend()
    axes[1].scatter(x, matched['reported_behind_front_m'], facecolors='none', edgecolors='#475569',
                    s=49, label='矿方原表')
    axes[1].scatter(x, matched['calculated_behind_front_m'], color='#C76C39', marker='x', s=49, label='原配准重算')
    axes[1].set(ylabel='距煤壁后方（米）', title='逐震煤壁位置核对')
    axes[1].legend()
    for ax in axes:
        ax.set(xticks=x, xticklabels=matched['day'].dt.strftime('%m-%d'), xlabel='2025 年事件日期')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('63上06 后期 D 级矿震条件落点复核', fontsize=14)
    fig.savefig(path, dpi=180, facecolor='white')
    plt.close(fig)


def main(output):
    input_paths = [REPORT, CATALOGUE, FITS, PREVIOUS_SCORES, CAD_REGISTRATION, DOMAIN,
                   OUTLINES, CALIBRATION, CALIBRATION_PAIRS, MODEL_SOURCE, TRANSFER_SOURCE, Path(__file__)]
    input_hashes = {str(path): _sha(path) for path in input_paths}
    receipt = _read(PREVIOUS / 'verified_outputs.json')
    for path in (FITS, PREVIOUS_SCORES):
        assert _sha(path) == receipt[path.name]
    model = _read(FITS)['all_donors']
    for path in (CAD_REGISTRATION, DOMAIN, OUTLINES):
        assert _sha(path) == _read(PREVIOUS / 'protocol.json')['sources_sha256'][str(path)]
    for fit in model['fit'].values():
        assert {item['face_id'] for item in fit['donors']} == {'6303', '6304', '6305'}
    domain, outlines = _read(DOMAIN), load_outlines()
    geometry = make_geometry('6306', outlines, domain)
    maps = receiver_maps(geometry, model['fit'])
    verify_frozen_scores(geometry, outlines['6306'], maps, model['weights'])

    registration = _read(CAD_REGISTRATION)['world_to_face_local']
    offset = _read(CALIBRATION)['offset_m']
    calibration = pd.read_csv(CALIBRATION_PAIRS, parse_dates=['source_day'])
    assert len(calibration) == 33 and calibration['source_day'].dt.year.max() == 2024
    np.testing.assert_allclose(calibration['offset_m'].median(), offset, rtol=0, atol=1e-12)
    cases = geometric_check(read_cases(REPORT, CATALOGUE, registration, domain), outlines['6306'], offset)
    flagged = cases.loc[cases['behind_front_residual_m'].abs().gt(30), 'report_id'].tolist()
    assert flagged == [53]
    scores = score_events(cases, geometry, maps, model['weights'])
    summary = summarize(scores)
    output.mkdir(parents=True, exist_ok=False)
    for frame, name in [(cases, 'event_geometry_audit.csv'), (scores, 'paired_event_scores.csv'),
                        (summary, 'summary.csv')]:
        frame.to_csv(output / name, index=False, encoding='utf-8-sig')
    plot(output / '6306_late_event_replay.png', cases, scores)
    _write(output / 'protocol.json', {
        'comparison': 'Seven time-matched 2025 63上06 reported D events in the original XYZ domain. '
                      'Score 5 m XY conditional location. All models share exactly the same support and front in each comparison.',
        'frozen_verification': 'Reproduced static and matched-front NLL and top-20 scores on 54 archived outcomes each before opening the 2025 events.',
        'span': [str(cases['day'].min().date()), str(cases['day'].max().date())],
        'frozen_weights': model['weights'], 'refits': 0, 'new_thresholds_selected': 0,
        'chainage_to_u_frozen_offset_m': offset,
        'front_assignment': 'Event-day archive advance plus frozen additive offset from 33 2020–2024 CAD calibration pairs. '
                            'Cross-lane bounds come from the same archived coal outline. '
                            'Reported distances from each seismic point are audit observations, not inputs, and do not move the front.',
        'scope': 'Retrospective same-event-day chainage with unverified availability timestamps. '
                 'Conditional location scatter and scores. No forecast probability calibration, daily exposure, or occurrence-rate model.',
        'front_distance_quality': 'Primary comparison keeps all seven D events. '
                                  'Sensitivity omits the unique 2025-01-10 case with a front mismatch over 30 m. Cause unverified.',
        'interval_interpretation': 'Descriptive 14-day block resampling of observed case differences only. '
                                   'The sparse single-face cohort does not support population generalization.',
        'vertical_note': 'Implied roof Z is only catalogue Z minus reported height. Absolute Z datum and independent roof survey remain unverified.',
        'input_sha256': input_hashes,
    })
    _write(output / 'verified_outputs.json', {path.name: _sha(path) for path in output.iterdir() if path.is_file()})
    assert all(_sha(path) == input_hashes[str(path)] for path in input_paths)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
