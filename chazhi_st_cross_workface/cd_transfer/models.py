"""Daily Poisson regression and a mixture of XY historical and face-relative KDEs."""

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

from .catalog import CELL_M, LOOKBACK


HISTORY_SIGMA_M = 40
RELATIVE_SIGMA_M = 100
RELATIVE_BOUNDS = (-4000, 4000, -1200, 1200)
COUNT_RIDGE = 0.10
CAL_COUNT_PRIOR = 5
CAL_SPACE_PRIOR = 25
SPATIAL_FOLDS = 4
BASE_COMPONENTS = ("uniform", "history_AB", "history_CD")
FRONT_COMPONENTS = (*BASE_COMPONENTS, "relative_CD")


def target_counts(cohort, dates):
    return np.asarray([len(cohort.cd(day)) for day in dates], dtype=float)


def design(cohort, dates):
    return np.column_stack([np.ones(len(dates)), [cohort.history_features[day] for day in dates]])


def estimate_count(cohort, dates):
    matrix = design(cohort, dates)
    y = target_counts(cohort, dates)
    if not y.any():
        return np.r_[np.log(0.5 / len(y)), np.zeros(matrix.shape[1] - 1)]

    def objective(beta):
        eta = matrix @ beta
        mu = np.exp(eta)
        cost = np.mean(mu - y * eta) + 0.5 * COUNT_RIDGE * np.sum(beta[1:] ** 2)
        jac = matrix.T @ (mu - y) / len(y)
        jac[1:] += COUNT_RIDGE * beta[1:]
        return cost, jac

    model = minimize(
        objective, np.r_[np.log(y.mean()), np.zeros(matrix.shape[1] - 1)],
        jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-8},
    )
    if not model.success:
        raise RuntimeError(model.message)
    return model.x


def count_calibration(beta, target, dates):
    fitted = beta.copy()
    total = np.exp(design(target, dates) @ beta).sum()
    actual = target_counts(target, dates).sum()
    fitted[0] += np.log((actual + CAL_COUNT_PRIOR) / (total + CAL_COUNT_PRIOR))
    return fitted


def indexes(xy, bounds):
    x0, x1, y0, y1 = bounds
    nx, ny = int((x1 - x0) / CELL_M), int((y1 - y0) / CELL_M)
    assert np.all((xy >= [x0, y0]) & (xy <= [x1, y1]))
    ix, iy = ((xy - [x0, y0]) / CELL_M).astype(int).T
    return np.minimum(iy, ny - 1) * nx + np.minimum(ix, nx - 1)


def histogram(xy, bounds):
    x0, x1, y0, y1 = bounds
    nx, ny = int((x1 - x0) / CELL_M), int((y1 - y0) / CELL_M)
    return np.bincount(indexes(xy, bounds), minlength=ny * nx).reshape(ny, nx).astype(float)


def normalized(mass):
    total = np.sum(mass)
    return mass / total if total > 0 else np.full(mass.shape, 1.0 / mass.size)


def smoothed(points, bounds, sigma_m):
    return gaussian_filter(histogram(points, bounds), sigma=sigma_m / CELL_M, mode="constant")


def train_relative_prior(cohort, dates):
    usable = [day for day in dates if day in cohort.front and len(cohort.cd(day))]
    if not usable:
        return None, 0
    xy = np.concatenate([cohort.cd(day).xy - cohort.front[day] for day in usable])
    mass = normalized(smoothed(xy, RELATIVE_BOUNDS, RELATIVE_SIGMA_M))
    mass.setflags(write=False)
    return mass, len(xy)


def dynamic_grids(cohort, day):
    x, y = cohort.axes
    shape = (len(y), len(x))
    uniform = np.full(shape, 1.0 / (shape[0] * shape[1]))
    history = [cohort.events[day - timedelta(days=i)] for i in range(1, LOOKBACK + 1)]
    arrays = [
        normalized(smoothed(np.concatenate([pair[i].xy for pair in history]), cohort.bounds, HISTORY_SIGMA_M))
        for i in (0, 1)
    ]
    return np.stack([uniform, *arrays])


def relative_grid(cohort, day, prior, uniform):
    if prior is None or day not in cohort.front:
        return uniform
    x, y = cohort.axes
    fx, fy = cohort.front[day]
    x0, _, y0, _ = RELATIVE_BOUNDS
    rel_x = (x - fx - x0) / CELL_M - 0.5
    rel_y = (y - fy - y0) / CELL_M - 0.5
    yy, xx = np.meshgrid(rel_y, rel_x, indexing="ij")
    return normalized(map_coordinates(prior, [yy, xx], order=1, mode="constant", cval=0))


def mix_weights(event_terms, pseudocount):
    pseudo = np.asarray(pseudocount, dtype=float)
    weights = pseudo / pseudo.sum()
    for _ in range(3000):
        weighted = event_terms * weights
        responsibilities = weighted / weighted.sum(axis=1, keepdims=True)
        updated = (responsibilities.sum(axis=0) + pseudo) / (len(event_terms) + pseudo.sum())
        if np.max(np.abs(updated - weights)) < 1e-11:
            return updated
        weights = updated
    raise RuntimeError("KDE mixture weights did not converge")


@dataclass(frozen=True)
class Model:
    beta: np.ndarray
    base_weights: np.ndarray
    front_weights: np.ndarray
    relative_prior: np.ndarray | None
    relative_prior_events: int


def fit_source(cohort):
    dates = cohort.days["train"]
    terms = []
    for fold in np.array_split(dates, SPATIAL_FOLDS):
        excluded = set(fold)
        prior, _ = train_relative_prior(cohort, [d for d in dates if d not in excluded])
        for day in fold:
            event = cohort.cd(day)
            if len(event):
                grids = dynamic_grids(cohort, day)
                ix = indexes(event.xy, cohort.bounds)
                local = grids.reshape(3, -1)[:, ix].T
                relative = relative_grid(cohort, day, prior, grids[0]).ravel()[ix]
                terms.append(np.column_stack([local, relative]))
    terms = np.concatenate(terms)
    prior, support = train_relative_prior(cohort, dates)
    return Model(
        estimate_count(cohort, dates), mix_weights(terms[:, :3], np.ones(3)),
        mix_weights(terms, np.ones(4)), prior, support,
    )


def calibrate(source, target, dates, dynamic_terms):
    terms = []
    for day, dynamic in dynamic_terms.items():
        grid = relative_grid(target, day, source.relative_prior, np.full(
            (len(target.axes[1]), len(target.axes[0])),
            1.0 / (len(target.axes[0]) * len(target.axes[1])),
        ))
        pos = indexes(target.cd(day).xy, target.bounds)
        terms.append(np.column_stack([dynamic, grid.ravel()[pos]]))
    terms = np.concatenate(terms) if terms else np.empty((0, 4))
    return Model(
        count_calibration(source.beta, target, dates),
        mix_weights(terms[:, :3], CAL_SPACE_PRIOR * source.base_weights),
        mix_weights(terms, CAL_SPACE_PRIOR * source.front_weights),
        source.relative_prior, source.relative_prior_events,
    )


def calibration_samples(target, dates):
    dynamic_terms = {}
    for day in dates:
        event = target.cd(day)
        if len(event):
            grids = dynamic_grids(target, day).reshape(3, -1)
            dynamic_terms[day] = grids[:, indexes(event.xy, target.bounds)].T
    return dynamic_terms
