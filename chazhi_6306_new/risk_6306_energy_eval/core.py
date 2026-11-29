"""Numerical definitions shared by the evaluator and its independent tests."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

THRESHOLDS = (1e3, 1e4, 1e5)
ARMS = ('common_micro', 'common_engineering', 'independent_micro', 'independent_engineering')
GROUPS = {
    'band1': (1e3, 1e4), 'band2': (1e4, 1e5), 'band3': (1e5, None),
    'ge1e3': (1e3, None), 'ge1e4': (1e4, None), 'ge1e5': (1e5, None),
    'lt1e3_catalog_events': (0., 1e3), 'all_catalog_events': (0., None),
}
BASELINES = ('uniform_area', 'history_ge1e5', 'history_matched_band')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def clean(obj):
    if isinstance(obj, dict): return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)): return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray): return clean(obj.tolist())
    if isinstance(obj, np.generic): return clean(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj): return None
    if isinstance(obj, Path): return str(obj)
    return obj


def dump(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.pending')
    tmp.write_text(json.dumps(clean(obj), ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def table(folder, name, rows):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    df = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    df.to_csv(folder / (name + '.csv'), index=False, encoding='utf-8-sig')
    # Bounded text parts allow later inspection through the VS Code connector.
    if len(df):
        header = df.iloc[:0].to_csv(index=False)
        lines = df.to_csv(index=False, header=False).splitlines(keepends=True)
        part = []; size = len(header.encode('utf-8')) + 3; index = 0
        sub = folder / 'readable_parts'; sub.mkdir(exist_ok=True)
        for line in lines:
            length = len(line.encode('utf-8'))
            if part and size + length > 85000:
                (sub / f'{name}_{index:03d}.csv').write_text(header + ''.join(part), encoding='utf-8-sig')
                index += 1; part = []; size = len(header.encode('utf-8')) + 3
            part.append(line); size += length
        if part:
            (sub / f'{name}_{index:03d}.csv').write_text(header + ''.join(part), encoding='utf-8-sig')
    return df


def probability(rate):
    return -np.expm1(-np.asarray(rate, dtype=np.float64))


def average_precision(target, score):
    """Non-interpolated AP; tied scores enter together, matching sklearn AP."""
    y = np.asarray(target, bool).ravel(); s = np.asarray(score, float).ravel()
    require(y.shape == s.shape and np.isfinite(s).all(), 'Invalid AP inputs')
    positives = int(y.sum())
    if not positives: return None
    order = np.argsort(-s, kind='stable'); ranked = s[order]
    ends = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked)-1]
    tp = np.cumsum(y[order])[ends].astype(float)
    return float(np.sum(np.diff(np.r_[0., tp]) / positives * tp / (ends + 1)))


def alarm_weights(score, area, fraction):
    """Original experiment's score ordering and exact physical-area budget.

    Partial boundary cells and tied groups receive an expected inclusion weight,
    not an assertion that a particular event was definitely hit.
    """
    score = np.asarray(score); area = np.asarray(area, float)
    require(score.shape == area.shape and np.isfinite(score).all(), 'Invalid spatial scores')
    require(np.isfinite(area).all() and (area >= 0).all() and area.sum() > 0, 'Invalid area')
    require(0 <= fraction <= 1, 'Invalid area fraction')
    ids = np.flatnonzero(area.ravel() > 0); s = score.ravel()[ids]; a = area.ravel()[ids]
    order = np.argsort(-s, kind='stable'); out = np.zeros(score.size)
    remaining = float(area.sum() * fraction); j = 0
    while j < len(order) and remaining > 1e-9:
        end = j + 1
        while end < len(order) and s[order[end]] == s[order[j]]: end += 1
        group = order[j:end]; total = float(a[group].sum()); take = min(1., remaining / total)
        out[ids[group]] = take; remaining = max(0., remaining-take*total); j = end
    return out.reshape(score.shape)


def energy_level(energy):
    """0 means below 1e3; no-event units also have maximum level 0."""
    a = np.asarray(energy, float)
    require(np.isfinite(a).all() and (a >= 0).all(), 'Invalid energy')
    return np.searchsorted(THRESHOLDS, a, side='right').astype(np.int8)


def group_mask(energy, group):
    low, high = GROUPS[group]; a = np.asarray(energy)
    return (a >= low) & ((a < high) if high is not None else True)


def build_labels(events, days, shape, bins=4):
    ny, nx = shape
    d, y, x, t = [events[k].to_numpy(int) for k in ('day_index', 'y_index', 'x_index', 'time_bin')]
    energy = events.energy_J.to_numpy(float)
    labels = {}
    for group in GROUPS:
        mask = group_mask(energy, group)
        xy = np.zeros((days, ny, nx), np.int32); time = np.zeros((days, bins), np.int32)
        np.add.at(xy, (d[mask], y[mask], x[mask]), 1)
        np.add.at(time, (d[mask], t[mask]), 1)
        labels[group] = dict(xy=xy, time=time)
    maximum = np.zeros((days, ny, nx), float)
    np.maximum.at(maximum, (d, y, x), energy)
    cell_grade = energy_level(maximum)
    day_grade = energy_level(maximum.max((1, 2)))
    return labels, cell_grade, day_grade


def score_group(scores, xy, time_count, area, fractions, weights=None):
    active = area > 0; y = xy > 0; yd = y.any((1, 2)); events = int(xy.sum())
    require(np.array_equal(xy.sum((1, 2)), time_count.sum(1)), 'XY/time count disagreement')
    row = dict(days=len(xy), events=events, positive_days=int(yd.sum()),
               positive_cells=int(y[:, active].sum()), cell_prevalence=float(y[:, active].mean()),
               day_prevalence=float(yd.mean()), time_bin_prevalence=float((time_count > 0).mean()),
               cell_AP=average_precision(y[:, active], scores['xy'][:, active]),
               day_AP=average_precision(yd, scores['day']),
               time_bin_AP=average_precision(time_count > 0, scores['time']))
    daily = dict(events=xy.sum((1, 2)))
    weights = weights or {k: np.stack([alarm_weights(s, area, f) for s in scores['xy']])
                          for k, f in fractions.items()}
    for k, w in weights.items():
        hits = (w * xy).sum((1, 2)); amount = float((w * area).sum() / len(xy) / area.sum())
        row['expected_hits_top' + k] = float(hits.sum())
        row['recall_top' + k] = float(hits.sum() / events) if events else None
        row['area_top' + k] = amount
        row['lift_vs_uniform_top' + k] = row['recall_top' + k] / amount if events and amount else None
        daily['expected_hits_top' + k] = hits
    best = scores['time'] == scores['time'].max(1, keepdims=True)
    hits = (time_count * best / best.sum(1, keepdims=True)).sum(1)
    row['event_time_top1_recall'] = float(hits.sum() / events) if events else None
    daily['expected_time_top1_hits'] = hits
    return row, daily


def grade_diagnostics(scores, weights, cell_grade, day_grade, area):
    rows = []; active = area > 0
    for unit, truth, values in [('day', day_grade, scores['day']),
                                 ('cell_day', cell_grade[:, active], scores['xy'][:, active])]:
        for grade in range(4):
            m = truth == grade; v = values[m]; count = int(m.sum())
            row = dict(unit=unit, true_grade=grade, units=count, total_units=int(truth.size),
                       prevalence=count/truth.size, mean_high_energy_score=float(v.mean()) if count else None,
                       median_high_energy_score=float(np.median(v)) if count else None)
            if unit == 'cell_day':
                for k, w in weights.items():
                    wa = w[:, active]; weighted = wa * area[active]
                    row['mean_inclusion_weight_top'+k] = float(wa[m].mean()) if count else None
                    row['alarm_area_share_on_grade_top'+k] = float(weighted[m].sum()/weighted.sum())
            rows.append(row)
    return rows
