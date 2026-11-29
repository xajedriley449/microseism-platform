"""Common history-derived Gaussian basis and day statistics for all learned arms."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

BACKGROUND = 1e-4
N_COMPONENTS = 10


def history_points(day):
    return np.column_stack((day.history_xyz, -day.history_age_days, day.history_energy_j))


def day_statistics(history, bounds_xyz):
    elapsed = -history[:, 3]
    if len(elapsed) and not ((elapsed > 0) & (elapsed <= 9)).all():
        raise ValueError('History includes events outside the nine days preceding origin')
    lag_index = np.ceil(elapsed).astype(int) - 1
    level = (history[:, 4] >= 10000).astype(int)
    counts = np.bincount(2 * lag_index + level, minlength=18)
    if not len(elapsed):
        return np.r_[np.log1p(counts), np.zeros(11)]
    normalized_xyz = (history[:, :3] - bounds_xyz[:, 0]) / np.diff(bounds_xyz, axis=1).ravel()
    features = np.column_stack((normalized_xyz, elapsed / 9, np.log1p(history[:, 4]) / np.log1p(1e6)))
    return np.r_[np.log1p(counts), features.mean(axis=0), features.std(axis=0), features[:, -1].max()]


def global_anchor(training):
    xyz = np.concatenate([day.target_xyz for day in training], axis=0)
    return xyz.mean(axis=0), np.maximum(xyz.std(axis=0), [80, 50, 40])


def components(history, center, scale):
    centers = [center, center]  # The first row indexes the physical-uniform component.
    scales = [scale, scale]
    younger = history[:, 3] >= -3
    cd = history[:, 4] >= 10000
    for include in (~cd, cd, younger, ~younger):
        if include.any():
            points = history[include, :3]
            anchor = points.mean(axis=0)
            bandwidth = np.clip(points.std(axis=0), [25, 25, 15], [300, 160, 160])
            centers.extend((anchor, anchor))
            scales.extend((0.75 * bandwidth, 1.5 * bandwidth))
        else:
            centers.extend((center, center))
            scales.extend((scale, scale))
    return np.stack(centers), np.stack(scales)


def linear_fit(statistics, component_density, event_day_index, *, intercept_only=False):
    """Ridge-regularized conditional mixture regression, optimized in event units."""
    predictor = (np.ones((len(statistics), 1)) if intercept_only
                 else np.column_stack((np.ones(len(statistics)), statistics)))
    rows = predictor[event_day_index]
    n_columns = predictor.shape[1]
    penalty = 0.1

    def objective(flat):
        coefficients = flat.reshape(n_columns, N_COMPONENTS)
        p = softmax(rows @ coefficients, axis=1)
        weighted_components = p * component_density
        density = weighted_components.sum(axis=1)
        gradient = rows.T @ (p - weighted_components / density[:, None]) / len(rows)
        regularizer = coefficients.copy()
        if not intercept_only:
            regularizer[0] = 0
        loss = -np.log(density).mean() + (penalty / 2) * np.square(regularizer).sum()
        return loss, (gradient + penalty * regularizer).ravel()

    fit = minimize(objective, np.zeros(n_columns * N_COMPONENTS), jac=True, method='L-BFGS-B',
                   options={'maxiter': 500, 'gtol': 1e-8, 'ftol': 1e-11})
    if not fit.success:
        raise RuntimeError(f'Statistical reference failed to converge: {fit.message}')
    return fit.x.reshape(n_columns, N_COMPONENTS), {'iterations': int(fit.nit), 'objective': float(fit.fun)}


def linear_predict(statistics, coefficients):
    row = np.ones(1) if len(coefficients) == 1 else np.r_[1.0, statistics]
    return softmax(row @ coefficients)
