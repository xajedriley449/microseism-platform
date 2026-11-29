"""Causal production features and approximate face geometry on the ORIGINAL grid."""
from pathlib import Path
import hashlib
import json
import re
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ORIGIN = np.array([39489249.8160, 3921105.0496])
ANGLE_DEG = 10.28178
WIDTH_M = 250.0  # Reported road-centre spacing; approximate face segment, not surveyed coal wall.
AUX_NAMES = ['advance_m', 'stop_opinion', 'advance_valid', 'opinion_valid',
             'face_segment_distance_km', 'signed_ahead_distance_km', 'face_position_valid']
STOP = {'停止生产', '未生产', '停产检修', '矿井检修', '放假停产', '停采'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def to_local(x, y):
    """CAD XY -> face-local u,v: clockwise rotation; origin removed."""
    a = np.deg2rad(ANGLE_DEG)
    dx, dy = np.asarray(x)-ORIGIN[0], np.asarray(y)-ORIGIN[1]
    return dx*np.cos(a)+dy*np.sin(a), -dx*np.sin(a)+dy*np.cos(a)


def to_world(u, v):
    a = np.deg2rad(ANGLE_DEG)
    return ORIGIN[0]+u*np.cos(a)-v*np.sin(a), ORIGIN[1]+u*np.sin(a)+v*np.cos(a)


def face_distance(u, v, station):
    ahead = np.asarray(u)-station
    side = np.maximum(np.maximum(-np.asarray(v), np.asarray(v)-WIDTH_M), 0.)
    return np.hypot(ahead, side), ahead


def normalize_date(raw):
    text = str(raw).strip()
    if re.fullmatch(r'\d+\.0', text):
        text = text[:-2]
    repair = ''
    # Exact, documented format defect in September 2020. No inference from outcomes.
    if re.fullmatch(r'20009\d{2}', text):
        text = text[:2]+text[3:]
        repair = 'extra_zero_2020_09'
    elif re.fullmatch(r'210301\d', text):
        text = text[:4]+text[5:]
        repair = 'extra_zero_2021_03_day'
    if not re.fullmatch(r'\d{6}', text):
        return None, 'invalid_date'
    try:
        d = pd.to_datetime(text, format='%y%m%d').strftime('%Y-%m-%d')
    except ValueError:
        return None, 'invalid_date'
    if not '2020-01-01' <= d <= '2024-12-31':
        return None, 'date_out_of_scope'
    return d, repair


def clean_reports(raw):
    """Never use future rows to interpolate/repair values; ambiguous duplicate dates are masked."""
    frame = raw.copy()
    parsed = frame.date_raw.map(normalize_date)
    frame['date'] = [a for a, _ in parsed]
    frame['date_note'] = [b for _, b in parsed]
    for col in ['advance_m', 'cumulative_m', 'remaining_m']:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    candidates = frame[frame.date.notna()].copy()
    duplicated = set(candidates.loc[candidates.date.duplicated(keep=False), 'date'])
    # One unresolved placeholder per duplicate day. All original rows remain in audit CSV.
    unique = candidates.drop_duplicates('date', keep='first').sort_values('date').copy()
    total0 = float(unique.iloc[0].cumulative_m + unique.iloc[0].remaining_m)
    if not np.isfinite(total0) or total0 <= 0:
        raise ValueError('First dated report cannot anchor the length consistency check')
    prev = None
    items = []
    for r in unique.itertuples(index=False):
        issues = []
        ok = r.date not in duplicated
        if not ok:
            issues.append('unresolved_duplicate_date')
        av = bool(ok and np.isfinite(r.advance_m) and r.advance_m >= 0)
        pv = bool(ok and np.isfinite(r.cumulative_m) and 0 <= r.cumulative_m <= total0)
        if pv and np.isfinite(r.remaining_m) and abs(r.cumulative_m+r.remaining_m-total0) > .1:
            pv = False
            issues.append('cumulative_plus_remaining_inconsistent')
        if prev is not None and ok and prev['unique'] and (pd.Timestamp(r.date)-pd.Timestamp(prev['date'])).days == 1:
            if np.isfinite(r.cumulative_m) and np.isfinite(prev['raw_cumulative']):
                delta = r.cumulative_m-prev['raw_cumulative']
                if delta < -.02:
                    pv = False
                    issues.append('cumulative_decreased')
                if av and abs(delta-r.advance_m) > .02:
                    av = False
                    issues.append('advance_differs_from_cumulative_increment')
        status = str(r.production_opinion).strip()
        sv = bool(ok and (status in STOP or status == '正常生产'))
        items.append(dict(date=r.date, source_row=int(r.source_row), date_raw=str(r.date_raw),
                          date_note=r.date_note, advance_m=float(r.advance_m) if av else 0.,
                          cumulative_m=float(r.cumulative_m) if pv else 0.,
                          production_opinion=status, stop_opinion=int(status in STOP) if sv else 0,
                          advance_valid=int(av), opinion_valid=int(sv), position_valid=int(pv),
                          issues=';'.join(issues)))
        prev = dict(date=r.date, unique=ok, raw_cumulative=r.cumulative_m)
    clean = pd.DataFrame(items)
    audit = dict(raw_rows=len(raw), dated_rows=int(frame.date.notna().sum()),
                 dates=len(clean), duplicate_dates=sorted(duplicated),
                 invalid_date_rows=frame.loc[frame.date.isna(), ['source_row', 'date_raw']].to_dict('records'),
                 repaired_date_rows=frame.loc[frame.date.notna() & frame.date_note.ne(''), ['source_row','date_raw','date','date_note']].to_dict('records'),
                 length_check_m=total0, invalid_advance_days=int((clean.advance_valid==0).sum()),
                 invalid_position_days=int((clean.position_valid==0).sum()),
                 invalid_opinion_days=int((clean.opinion_valid==0).sum()),
                 assumptions=['E cumulative_m is chainage from the user-identified cut-eye point',
                              '250 m road-centre spacing approximates a straight coal-face segment',
                              'production opinion is a reported opinion, not independently verified actual production',
                              'No forward/backward fill; missing and ambiguous reports use validity masks'])
    return clean, audit


def build_aux(clean, dates, xe, ye, lag_days=1):
    """Frame h uses report h-lag; a target D uses frames through D-1, reports through D-2."""
    if lag_days < 1:
        raise ValueError('At least one extra day lag required while report release times are unknown')
    tab = clean.set_index('date')
    gx, gy = np.meshgrid((xe[:-1]+xe[1:])/2, (ye[:-1]+ye[1:])/2)
    u, v = to_local(gx, gy)
    out = np.zeros((len(dates), 7, len(ye)-1, len(xe)-1), dtype=np.float32)
    lineage = []
    for i, day in enumerate(dates):
        report_day = (pd.Timestamp(str(day))-pd.Timedelta(days=lag_days)).strftime('%Y-%m-%d')
        row = dict(frame_date=str(day), report_date=report_day, source_row='',
                   advance_valid=0, opinion_valid=0, position_valid=0)
        if report_day in tab.index:
            r = tab.loc[report_day]
            out[i, 0] = r.advance_m
            out[i, 1] = r.stop_opinion
            out[i, 2] = r.advance_valid
            out[i, 3] = r.opinion_valid
            if r.position_valid:
                distance, ahead = face_distance(u, v, r.cumulative_m)
                out[i, 4] = distance/1000.
                out[i, 5] = ahead/1000.
                out[i, 6] = 1
            row.update(source_row=int(r.source_row), advance_valid=int(r.advance_valid),
                       opinion_valid=int(r.opinion_valid), position_valid=int(r.position_valid))
        lineage.append(row)
    return out, pd.DataFrame(lineage)


def scale_advance(aux, ids, length):
    h = np.unique(np.concatenate([np.arange(i-length, i) for i in ids]))
    return max(float(aux[h, 0].max()), 1.)


def sequence_input(micro, aux, ids, length, micro_scales, advance_scale, mode):
    if mode not in ('production', 'face'):
        raise ValueError(mode)
    n = 4 if mode == 'production' else 7
    batches = []
    for i in ids:
        m = np.log1p(micro[i-length:i]).astype(np.float32)/micro_scales[:, None, None]
        a = aux[i-length:i, :n].copy()
        a[:, 0] /= advance_scale
        batches.append(np.concatenate([m, a], axis=1))
    return np.stack(batches)


def daily_ap(scores, targets):
    from sklearn.metrics import average_precision_score
    y = np.asarray(targets).reshape(len(targets), -1).any(1).astype(int)
    s = np.asarray(scores).reshape(len(scores), -1).max(1)
    return float(average_precision_score(y, s)) if y.sum() else None



