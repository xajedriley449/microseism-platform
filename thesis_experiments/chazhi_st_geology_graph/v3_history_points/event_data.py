"""Read-only causal event adapter for the two frozen historical forecast cohorts."""

from __future__ import annotations

import csv
import hashlib
import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np


SOURCE_ROOT = Path(__file__).resolve().parents[2]
BJT = timezone(timedelta(hours=8))
THRESHOLDS_J = (1000, 10000, 100000)
HISTORY_LAGS = tuple(range(9, 0, -1))
ADVANCE_ELIGIBILITY_LAGS = tuple(range(8, 1, -1))
KNOWN_1208 = {'catalog_has_records', 'report_confirmed_zero'}


@dataclass(frozen=True)
class Day:
    day: str
    split: str
    history_xyz: np.ndarray
    history_age_days: np.ndarray
    history_energy_j: np.ndarray
    history_band: np.ndarray
    history_ids: tuple[str, ...]
    target_xyz: np.ndarray
    target_energy_j: np.ndarray
    target_ids: tuple[str, ...]
    target_source_rows: tuple[int, ...]
    target_timestamp: tuple[str, ...]
    history_days: tuple[str, ...]
    history_status: tuple[str, ...]
    target_coverage: str


@dataclass(frozen=True)
class MineData:
    mine: str
    edges_xyz: tuple[np.ndarray, np.ndarray, np.ndarray]
    splits: dict[str, tuple[Day, ...]]
    audit: dict


@dataclass(frozen=True)
class Event:
    event_id: str
    source_row: int
    timestamp: datetime
    xyz: tuple[float, float, float]
    energy_j: float
    band: int
    type_hint: str


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def file_sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def days_between(first, last):
    start, stop = map(date.fromisoformat, (first, last))
    return tuple((start + timedelta(days=offset)).isoformat() for offset in range((stop - start).days + 1))


def prior_days(day, lags=HISTORY_LAGS):
    origin = date.fromisoformat(day)
    return tuple((origin - timedelta(days=lag)).isoformat() for lag in lags)


def freeze(values, dtype=float, *, xyz=False):
    array = np.array(values, dtype=dtype)
    if xyz:
        array = array.reshape((-1, 3))
    array.flags.writeable = False
    return array


def edges_for(bounds, width):
    edges = []
    for lower, upper in bounds:
        if upper <= lower:
            raise ValueError(f'Invalid domain interval {lower} to {upper}')
        interior = np.arange(lower, upper, width)
        if np.isclose(interior[-1], upper, atol=1e-8, rtol=0):
            interior = interior[:-1]
        edges.append(freeze(np.append(interior, upper)))
    return tuple(edges)


def cell_xyz(event: Event, edges_xyz):
    return tuple(min(len(axis) - 2, np.searchsorted(axis, value, side='right') - 1)
                 for axis, value in zip(edges_xyz, event.xyz, strict=True))


def load_catalog(path, calendar, edges_xyz, *, strictly_inside):
    raw_by_day, inside_by_day = defaultdict(list), defaultdict(list)
    identifiers = set()
    excluded = Counter()
    for row in read_csv(path):
        stamp = datetime.fromisoformat(row['timestamp'])
        event_day = stamp.date().isoformat()
        coords = tuple(float(row[key]) for key in ('local_x_m', 'local_y_m', 'z_m'))
        energy = float(row['energy_j'])
        band = int(row['energy_band'])
        key = row['event_id']
        if (stamp.utcoffset() != timedelta(hours=8) or event_day not in calendar or not key or key in identifiers
                or not np.isfinite([*coords, energy]).all() or energy < 0 or band != bisect_right(THRESHOLDS_J, energy)):
            raise ValueError(f'Invalid event catalogue row in {path}: {key}')
        identifiers.add(key)
        event = Event(key, int(row['source_row']), stamp, coords, energy, band, row.get('event_type_hint', ''))
        raw_by_day[event_day].append(event)
        if all(axis[0] <= value <= axis[-1] for axis, value in zip(edges_xyz, coords, strict=True)):
            inside_by_day[event_day].append(event)
        elif strictly_inside:
            raise ValueError(f'Frozen 1208 event {key} outside the spatial pilot rectangle')
        else:
            excluded['c_plus_d' if energy >= THRESHOLDS_J[1] else 'a_plus_b'] += 1
    catalog = {day: tuple(sorted(inside_by_day[day], key=lambda e: (e.timestamp, e.source_row, e.event_id)))
               for day in sorted(calendar)}
    return catalog, raw_by_day, dict(excluded)


def forecast_day(day, split, catalog, status):
    origin = datetime.combine(date.fromisoformat(day), time(), BJT)
    history_days = prior_days(day)
    history = [event for previous in history_days for event in catalog[previous]]
    target = [event for event in catalog[day] if event.energy_j >= THRESHOLDS_J[1]]
    if any(not origin - timedelta(days=9) <= e.timestamp < origin for e in history):
        raise AssertionError(f'Noncausal history for target day {day}')
    if any(not origin <= e.timestamp < origin + timedelta(days=1) for e in target):
        raise AssertionError(f'Target timestamp falls outside the forecast interval: {day}')
    return Day(day, split, freeze([e.xyz for e in history], xyz=True),
               freeze([(origin - e.timestamp).total_seconds() / 86400 for e in history]),
               freeze([e.energy_j for e in history]), freeze([e.band for e in history], dtype=np.uint8),
               tuple(e.event_id for e in history), freeze([e.xyz for e in target], xyz=True),
               freeze([e.energy_j for e in target]), tuple(e.event_id for e in target),
               tuple(e.source_row for e in target), tuple(e.timestamp.isoformat(sep=' ') for e in target),
               history_days, tuple(status[d] for d in history_days), status[day])


def cohort_census(splits, catalog):
    output = {}
    for split, days in splits.items():
        targets = [event for day in days for event in catalog[day.day] if event.energy_j >= THRESHOLDS_J[1]]
        coverage = Counter(day.target_coverage for day in days)
        unique_history = {older: status for day in days for older, status in zip(day.history_days, day.history_status, strict=True)}
        output[split] = {
            'days': len(days), 'cd_events': len(targets), 'positive_days': sum(bool(day.target_ids) for day in days),
            'zero_in_catalog_days': sum(not day.target_ids for day in days),
            'c_events': sum(event.band == 2 for event in targets), 'd_events': sum(event.band == 3 for event in targets),
            'target_coverage_counts': dict(coverage),
            'unique_history_days': len(unique_history),
            'unique_history_coverage_counts': dict(Counter(unique_history.values())),
            'target_days_with_empty_point_history': sum(not day.history_ids for day in days),
            'explicit_blast_or_presplit_target_hints': sum(event.type_hint == 'explicit_blast_or_presplit' for event in targets),
        }
    return output


def optional_advance_present(row):
    """Match the existing spatial cohort's lagged reporting-availability gate."""
    value = row['direct_report_daily_advance_m']
    if not value and row['advance_step_mismatch'] != '1':
        value = row['daily_advance_m']
    if not value:
        return False
    numeric = float(value)
    if not np.isfinite(numeric) or numeric < 0:
        raise ValueError(f"Unexpected negative or invalid advance on {row['date']}")
    return True


def load_1208(root):
    paths = {'config': root / 'config/spatial_pilot.json', 'domain': root / 'config/domain.json',
             'events': root / 'data/source/events_local.csv', 'sos_calendar': root / 'data/source/daily_catalog.csv'}
    config, domain = read_json(paths['config']), read_json(paths['domain'])
    if list(HISTORY_LAGS) != config['cohort']['history_lags_days'] or list(ADVANCE_ELIGIBILITY_LAGS) != config['cohort']['advance_lags_days']:
        raise ValueError('Upstream 1208 eligibility lags changed')
    edges = edges_for(config['grid']['bounds_xyz_m'], config['grid']['cell_m'])
    calendar = days_between(*domain['calendar'])
    ledger_rows = read_csv(paths['sos_calendar'])
    ledger = {row['date']: row for row in ledger_rows}
    if tuple(ledger) != calendar or len(ledger) != len(ledger_rows):
        raise ValueError('The daily SOS ledger calendar differs from source config')
    for role in ('events', 'sos_calendar'):
        path = paths[role]
        if file_sha256(path) != config['sources'][path.name]:
            raise ValueError(f'1208 frozen source hash changed: {path}')
    catalog, _, excluded = load_catalog(paths['events'], set(calendar), edges, strictly_inside=True)
    status = {day: row['catalog_status'] for day, row in ledger.items()}
    known = {day for day, row in ledger.items() if status[day] in KNOWN_1208 and row['n_cd'] != ''}
    cd_agreed = set()
    for day, row in ledger.items():
        events = catalog[day]
        if len(events) != int(row['n_catalog']) or bool(events) != (status[day] == 'catalog_has_records'):
            raise ValueError(f'1208 ledger/catalog coverage disagree on {day}')
        totals = np.bincount([e.band for e in events], minlength=4)
        if row['n_cd'] and totals.tolist() != [int(row[f'n_{suffix}']) for suffix in 'abcd']:
            raise ValueError(f'1208 band total mismatch on {day}')
        if status[day] == 'report_confirmed_zero' and not (row['sos_report_status'] == 'corroborated_zero'
                and int(row['sos_report_events']) == 0 and int(row['sos_full_day_report_count']) > 0):
            raise ValueError(f'Expected an all-day SOS corroboration for {day}')
        if row['sos_matches_cd'] == 'True' and day in known:
            if not row['sos_report_cd_events'] or int(row['sos_report_cd_events']) != int(totals[2:].sum()):
                raise ValueError(f'1208 SOS claim and C+D count disagree on {day}')
            cd_agreed.add(day)
    lagged_advance = {day for day, row in ledger.items() if optional_advance_present(row)}
    splits, exclusions = {}, {}
    for split, limits in config['splits'].items():
        selected, rejection = [], Counter()
        for day in days_between(*limits):
            if day not in cd_agreed:
                rejection['target_sos_cd_not_matched_or_unknown'] += 1
            elif not known.issuperset(prior_days(day)):
                rejection['unknown_or_outside_calendar_history_day'] += 1
            elif not lagged_advance.issuperset(prior_days(day, ADVANCE_ELIGIBILITY_LAGS)):
                rejection['original_pilot_d_minus_2_advance_eligibility'] += 1
            else:
                selected.append(forecast_day(day, split, catalog, status))
        splits[split] = tuple(selected)
        exclusions[split] = dict(rejection)
    totals = np.bincount([event.band for day in calendar for event in catalog[day]], minlength=4).tolist()
    if totals != config['grid']['expected_catalog_abcd']:
        raise ValueError('1208 full catalogue band totals changed')
    census = cohort_census(splits, catalog)
    for split, expected in config['cohort']['expected'].items():
        if {key: census[split][key] for key in expected} != expected:
            raise ValueError(f'1208 frozen SOS/spatial cohort changed: {split}, {census[split]}')
    return edges, splits, paths, {
        'domain_role': config['role'], 'domain_grid_source': 'chazhi_1208_new6/config/spatial_pilot.json',
        'calendar_coverage_counts': dict(Counter(status.values())),
        'calendar_sos_status_counts': dict(Counter(row['sos_report_status'] for row in ledger.values())),
        'cohort': census, 'rejected_days_by_first_reason': exclusions, 'catalog_abcd': totals,
        'out_of_domain_events': excluded, 'date_limits': config['splits'],
        'sos_count_scoring': True,
        'mining': 'D-8 through D-2 availability gate copied from the frozen pilot; mining values never enter features.',
        'monitoring_limitation': 'Target same-day SOS is an outcome/cohort check only. D-1 report publication latency is not observed; all history-day status is an audit label only. The common target cohort is conditioned on eventual reconciliation. Events recorded in the catalogue are replayed by origin timestamp; ingestion delay is unknown.',
    }


def check_6306_event_keys(path, splits, catalog, edges):
    canonical = {}
    for row in read_csv(path):
        key = row['event_id'], int(row['source_row'])
        if key in canonical:
            raise ValueError('Repeated canonical 6306 event key')
        canonical[key] = row
    found = set()
    for split in ('validation', 'evaluation'):
        for day in splits[split]:
            for event in catalog[day.day]:
                if event.energy_j < THRESHOLDS_J[1]:
                    continue
                key = event.event_id, event.source_row
                row = canonical[key]
                coords = [float(row[f'{axis}_m']) for axis in 'xyz']
                indexes = tuple(int(row[f'i{axis}']) for axis in 'xyz')
                if (row['date'] != day.day or row['split'] != split or int(row['energy_band']) != event.band
                        or not np.array_equal(coords, event.xyz) or indexes != cell_xyz(event, edges)):
                    raise ValueError(f'Frozen 6306 key or physical coordinates disagree for {key}')
                found.add(key)
    if found != canonical.keys():
        raise ValueError('6306 target C+D events did not match the prior aligned canonical keys')
    return len(found)


def load_6306(root):
    paths = {'domain': root / 'config/domain.json', 'events': root / 'data/source/events_local.csv',
             'canonical_target_keys': root / 'results/new6_spatial_aligned_final_v1/canonical_event_keys.csv'}
    domain = read_json(paths['domain'])
    edges = edges_for([(domain[f'{axis}_min_m'], domain[f'{axis}_max_m']) for axis in 'xyz'], domain['xy_cell_m'])
    if [len(edge) - 1 for edge in edges] != domain['shape_xyz']:
        raise ValueError('Reconstructed 6306 grid shape differs from the canonical grid')
    calendar = days_between(*domain['calendar'])
    catalog, raw, excluded = load_catalog(paths['events'], set(calendar), edges, strictly_inside=False)
    status = {day: ('catalog_has_records_proxy' if raw[day] else 'catalog_no_records_coverage_unknown') for day in calendar}
    limits = {'train': [calendar[0], domain['splits']['train_end']],
              'validation': ['2022-01-01', '2022-12-31'],
              'evaluation': [domain['splits']['evaluation_start'], calendar[-1]]}
    warmup_end = calendar[9]
    splits = {split: tuple(forecast_day(day, split, catalog, status) for day in days_between(*interval)
                           if day >= warmup_end) for split, interval in limits.items()}
    census = cohort_census(splits, catalog)
    verified_keys = check_6306_event_keys(paths['canonical_target_keys'], splits, catalog, edges)
    if [census[name]['cd_events'] for name in ('train', 'validation', 'evaluation')] != [515, 36, 139]:
        raise ValueError('Unexpected 6306 reconstructed C+D target counts')
    return edges, splits, paths, {
        'domain_role': domain['role'], 'domain_grid_source': 'chazhi_6306_new6/config/domain.json',
        'calendar_coverage_counts': dict(Counter(status.values())), 'cohort': census,
        'verified_validation_evaluation_canonical_event_keys': verified_keys,
        'catalog_abcd': np.bincount([event.band for day in calendar for event in raw[day]], minlength=4).tolist(),
        'out_of_domain_events': excluded, 'date_limits': limits,
        'omitted_initial_history_days': calendar[:9], 'sos_count_scoring': False,
        'mining': 'Mining features omitted in all arms. Any future mining comparison is restricted to D-2 and earlier.',
        'monitoring_limitation': 'Catalogue presence is a coverage proxy only. A calendar day with no records is allowed as an empty replay input with unknown monitoring coverage, not a corroborated zero target. No count or joint claim is made from 6306; its forecast mu is a catalogue proxy. Ingestion delays are not available.',
    }


def load_mine(mine: str) -> MineData:
    """Load and verify the canonical cohorts; all data remain read-only."""
    if mine == '1208':
        adapter = load_1208
    elif mine == '6306':
        adapter = load_6306
    else:
        raise ValueError('Mine identifier must be 1208 or 6306')
    edges, splits, sources, audit = adapter(SOURCE_ROOT / f'chazhi_{mine}_new6')
    audit.update({
        'mine': mine, 'timezone': 'Asia/Shanghai', 'forecast_origin_local_time': '00:00:00',
        'window_hours': 24, 'energy_cutoff_j': THRESHOLDS_J[1], 'history_lags_days': HISTORY_LAGS,
        'bounds_xyz_m': [[float(e[0]), float(e[-1])] for e in edges],
        'shape_xyz': [len(e) - 1 for e in edges], 'last_cell_width_xyz_m': [float(e[-1] - e[-2]) for e in edges],
        'source_sha256': {str(path): file_sha256(path) for path in sources.values()},
        'labels': 'historical replay in all fitted and scored splits; holdout already studied',
    })
    return MineData(mine, edges, splits, audit)


if __name__ == '__main__':
    print(json.dumps({mine: load_mine(mine).audit for mine in ('1208', '6306')}, ensure_ascii=False, indent=2))
