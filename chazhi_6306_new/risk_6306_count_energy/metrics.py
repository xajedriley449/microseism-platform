"""Exact physical-volume budgets, proper mean scores, and Poisson working probabilities."""
import numpy as np
from scipy.special import gammaln
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from .utils import require

BUDGETS = (.01, .025, .05, .10, .20)


def ap(y, score):
    y = np.asarray(y).ravel(); score = np.asarray(score).ravel()
    return float(average_precision_score(y, score)) if y.sum() else np.nan


def alarm_weights(mass, volume, fractions=BUDGETS):
    mass = np.asarray(mass, float); volume = np.asarray(volume, float)
    require(mass.shape == volume.shape and np.isfinite(mass).all() and (mass >= 0).all(), 'Invalid budget field')
    ids = np.flatnonzero(volume.ravel() > 0); v = volume.ravel()[ids]
    require(len(ids) and all(0 <= f <= 1 for f in fractions), 'Invalid physical budget')
    density = mass.ravel()[ids] / v
    # Uniform physical-density references may be cached as float32 masses.
    # Remove only globally uniform roundoff, otherwise preserve exact score ties.
    if np.allclose(density, density[0], rtol=2*np.finfo(np.float32).eps, atol=0):
        result = np.zeros((len(fractions), mass.size))
        result[:, ids] = np.asarray(fractions)[:, None]
        return result.reshape((len(fractions), *mass.shape))
    order = np.argsort(-density, kind='stable'); ordered = density[order]; vol = v[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ordered) != 0) + 1]
    group_volume = np.add.reduceat(vol, starts)
    before = np.r_[0., np.cumsum(group_volume)[:-1]]
    lengths = np.diff(np.r_[starts, len(order)])
    out = np.zeros((len(fractions), mass.size))
    for j, fraction in enumerate(fractions):
        take = np.clip((fraction * v.sum() - before) / group_volume, 0, 1)
        out[j, ids[order]] = np.repeat(take, lengths)
        require(np.isclose(np.dot(out[j], volume.ravel()), fraction * v.sum(), rtol=1e-10, atol=1e-8), 'Budget mismatch')
    return out.reshape((len(fractions), *mass.shape))


def grade_probabilities(rates):
    a = np.asarray(rates, dtype=np.float64)
    require(a.shape[1] == 3 and np.isfinite(a).all() and (a >= 0).all(), 'Invalid rates')
    x, y, z = a[:, 0], a[:, 1], a[:, 2]
    p = np.stack([np.exp(-x-y-z), np.exp(-y-z)*(-np.expm1(-x)),
                  np.exp(-z)*(-np.expm1(-y)), -np.expm1(-z)], -1)
    np.testing.assert_allclose(p.sum(-1), 1., atol=1e-12)
    return p


def grade_truth(count):
    levels = np.arange(1, 4).reshape((1, 3) + (1,) * (count.ndim-2))
    return ((count > 0) * levels).max(1).astype(int)


def classify(count, rates, unit):
    truth = grade_truth(count).ravel(); p = grade_probabilities(rates).reshape(-1, 4)
    pred = p.argmax(1); matrix = confusion_matrix(truth, pred, labels=[0, 1, 2, 3])
    recalls = np.divide(matrix.diagonal(), matrix.sum(1), out=np.full(4, np.nan), where=matrix.sum(1) > 0)
    row = dict(unit=unit, samples=len(truth), macro_F1=float(f1_score(truth, pred, labels=[0,1,2,3], average='macro', zero_division=0)),
               NLL=float(-np.log(p[np.arange(len(truth)), truth].clip(1e-12)).mean()),
               Brier=float(((p-np.eye(4)[truth])**2).sum(1).mean()), ordinal_MAE=float(np.abs(truth-pred).mean()))
    for j in range(4):
        row.update({f'grade{j}_support': int((truth == j).sum()), f'grade{j}_recall': recalls[j]})
    calibration = []
    for j in range(4):
        bins = np.minimum((p[:, j] * 10).astype(int), 9)
        for b in range(10):
            mask = bins == b
            calibration.append(dict(unit=unit, grade=j, bin=b, samples=int(mask.sum()),
                 predicted_probability=float(p[mask,j].mean()) if mask.any() else np.nan,
                 observed_frequency=float((truth[mask] == j).mean()) if mask.any() else np.nan))
    return row, matrix, calibration


def field_scores(count, energy, pred_count, pred_energy, volume, ids, dates):
    active = volume > 0; observed_c = count[:, active].astype(float); observed_e = energy[:, active]
    ce = None if pred_count is None else np.asarray(pred_count[:, active], float)
    pe = np.asarray(pred_energy[:, active], float)
    result = []; event_weights = []
    for i, target_id in enumerate(ids):
        n = float(observed_c[i].sum()); q = float(observed_e[i].sum()); mu_e = pe[i].clip(1e-12)
        positive = observed_e[i] > 0
        row = dict(index=int(target_id), date=str(dates[target_id]), events=n, energy_J=q,
            predicted_energy_J=float(pe[i].sum()), energy_abs_error_J=float(np.abs(pe[i]-observed_e[i]).sum()),
            energy_daily_abs_error_J=float(abs(pe[i].sum()-q)),
            energy_log_abs_error=float(np.abs(np.log1p(pe[i])-np.log1p(observed_e[i])).sum()),
            energy_positive_abs_error_J=float(np.abs(pe[i,positive]-observed_e[i,positive]).sum()),
            positive_voxels=int(positive.sum()), voxels=int(active.sum()), volume_m3=float(volume.sum()),
            energy_tweedie_deviance_Jhalf=float((4*(np.sqrt(mu_e)+observed_e[i]/np.sqrt(mu_e)-2*np.sqrt(observed_e[i]))).sum()))
        alarm_e = alarm_weights(pred_energy[i], volume)
        for k, b in enumerate(BUDGETS):
            row[f'energy_covered_{b:g}_J'] = float((alarm_e[k] * energy[i]).sum())
        if ce is not None:
            mu = ce[i].clip(1e-12); total = ce[i].sum()
            row.update(predicted_count=float(total), count_NLL=float((mu-observed_c[i]*np.log(mu)+gammaln(observed_c[i]+1)).sum()),
                       count_spatial_NLL_sum=float(-(observed_c[i]*np.log((ce[i]/max(total,1e-12)).clip(1e-12))).sum()),
                       count_daily_abs_error=float(abs(total-n)))
            alarm_c = alarm_weights(pred_count[i], volume)
            for k, b in enumerate(BUDGETS):
                row[f'events_covered_{b:g}'] = float((alarm_c[k] * count[i]).sum())
        else:
            alarm_c = None
        result.append(row)
        event_weights.append((alarm_c, alarm_e))
    return result, event_weights


def summarize_daily(frame, grid_ap=np.nan, day_ap=np.nan):
    n = frame.events.sum(); energy = frame.energy_J.sum(); voxels = frame.voxels.sum()
    row = dict(days=len(frame), events=int(n), observed_energy_J=energy,
        predicted_energy_J=frame.predicted_energy_J.sum(),
        energy_MAE_J_per_voxel=frame.energy_abs_error_J.sum()/voxels,
        energy_density_volume_weighted_MAE_J_per_m3=frame.energy_abs_error_J.sum()/frame.volume_m3.sum(),
        energy_log1p_MAE=frame.energy_log_abs_error.sum()/voxels,
        energy_daily_MAE_J=frame.energy_daily_abs_error_J.mean(),
        energy_positive_MAE_J=frame.energy_positive_abs_error_J.sum()/frame.positive_voxels.sum() if frame.positive_voxels.sum() else np.nan,
        energy_tweedie_deviance_per_day=frame.energy_tweedie_deviance_Jhalf.mean(),
        grid_AP=grid_ap, day_AP=day_ap)
    if 'predicted_count' in frame and frame.predicted_count.notna().all():
        row.update(predicted_count=frame.predicted_count.sum(), count_NLL_per_day=frame.count_NLL.mean(),
                   count_spatial_NLL_per_event=frame.count_spatial_NLL_sum.sum()/n if n else np.nan,
                   count_daily_MAE=frame.count_daily_abs_error.mean())
    for b in BUDGETS:
        row[f'energy_coverage_{b:g}'] = frame[f'energy_covered_{b:g}_J'].sum()/energy if energy else np.nan
        col = f'events_covered_{b:g}'
        if col in frame and frame[col].notna().all():
            row[f'event_coverage_{b:g}'] = frame[col].sum()/n if n else np.nan
    return row


def moving_blocks(n, rng, block):
    starts = rng.integers(0, n, size=int(np.ceil(n/block)))
    return ((starts[:,None] + np.arange(block)) % n).ravel()[:n]
