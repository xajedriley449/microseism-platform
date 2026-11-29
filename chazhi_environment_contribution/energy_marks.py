"""Conditional single-event energy distributions on the forecast XYZ grid."""

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression

ENERGY_BANDS = {"6306": (10_000, 15_000, 25_000), "1208": (10_000, 15_000, 25_000),
                "7303": (5_000, 6_000, 8_000), "7304": (5_000, 6_000, 8_000)}
N_BANDS = 3
RIDGES = (0.01, 0.1, 1.0)
HISTORY_MODELS = ("static", "recent", "daily_ridge")
LOCAL_MODELS = ("depth", "local_recent", "local_ridge", "environment_ridge")
MODELS = HISTORY_MODELS + LOCAL_MODELS


def bands(energy, edges):
    return np.searchsorted(edges[1:], energy, side="right")


def probabilities(counts, prior, shrinkage):
    adjusted = counts + shrinkage * prior
    return adjusted / adjusted.sum(axis=-1, keepdims=True)


def log_ratios(p):
    return np.log(p[:, :2] / p[:, 2:])


class MarkFeatures:
    def __init__(self, fields, edges, prior):
        self.fields = fields
        self.edges = np.asarray(edges)
        self.prior = prior
        self.energy_bands = bands(fields.energy, self.edges)
        extent = np.ptp(fields.grid.query, axis=0)
        self.xyz = ((fields.grid.query - fields.grid.query.mean(axis=0)) / extent).astype(np.float32)
        self.height_bin = np.clip(((self.xyz[:, 2] + 0.5) * 5).astype(int), 0, 4)
        self.width = np.array([100., 100., 45.])
        self.kernel_scale = (2 * np.pi)**1.5 * np.prod(self.width / fields.grid.steps)

    def recent(self, day):
        indices, _, _ = self.fields.rows(day)
        selection = self.fields.is_high[indices]
        group = self.energy_bands[indices][selection]
        voxels = self.fields.voxels[indices][selection]
        energy = self.fields.energy[indices][selection]
        observed = self.fields.day[indices][selection]
        assert (observed < day).all()
        prior = probabilities(np.bincount(group, minlength=N_BANDS), self.prior, 20)
        # Expanding one row on prediction avoids allocating identical per-voxel values here.
        day_row = np.r_[log_ratios(prior[None, :])[0], np.log1p(len(group)),
                       np.log1p(indices.stop - indices.start),
                       np.log10(np.median(energy) / self.edges[0]) if len(energy) else 0.]
        return prior, day_row, group, voxels

    def make(self, day, observation, ids=slice(None)):
        recent, day_row, group, voxels = self.recent(day)
        local_counts = np.column_stack([
            self.fields.grid.blur(voxels[group == band], np.ones(np.sum(group == band)), self.width)[ids]
            for band in range(N_BANDS)]) * self.kernel_scale
        local = probabilities(local_counts, recent, 3)
        xyz = self.xyz[ids]
        daily = np.broadcast_to(day_row, (len(local), len(day_row)))
        spatial = np.column_stack([daily, log_ratios(local), xyz])
        return {"recent": np.broadcast_to(recent, local.shape), "local_recent": local,
                "depth": self.height_bin[ids], "daily_ridge": daily,
                "local_ridge": spatial, "environment_ridge": np.column_stack([spatial, observation.features[ids]])}


def stack_features(rows):
    return {key: np.concatenate([row[key] for row in rows], axis=0) for key in rows[0]}


def fit_one(train, truth, valid, valid_truth):
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 0.05)
    x = np.clip((train - center) / scale, -6, 6)
    v = np.clip((valid - center) / scale, -6, 6)
    candidates = []
    for c in RIDGES:
        fitted = LogisticRegression(C=c, max_iter=500, tol=1e-7).fit(x, truth)
        if np.max(fitted.n_iter_) >= fitted.max_iter:
            raise RuntimeError("Energy classifier did not converge")
        np.testing.assert_array_equal(fitted.classes_, np.arange(N_BANDS))
        score = -np.log(fitted.predict_proba(v)[np.arange(len(v)), valid_truth]).mean()
        candidates.append((score, c, fitted))
    _, c, fitted = min(candidates, key=lambda row: (round(row[0], 10), row[1]))
    return {"center": center, "scale": scale, "coef": fitted.coef_, "intercept": fitted.intercept_, "C": c}


def fit_marks(train, truth, valid, valid_truth, prior):
    count = np.bincount(train["depth"] * N_BANDS + truth, minlength=5 * N_BANDS).reshape(5, N_BANDS)
    depth = probabilities(count, prior, 20)
    fitted = {name: fit_one(train[name], truth, valid[name], valid_truth)
              for name in MODELS if name.endswith("_ridge")}
    return {"prior": prior, "depth": depth, **fitted}


def predict_marks(settings, features, name):
    if name == "static":
        return np.broadcast_to(settings["prior"], features["recent"].shape)
    if name == "depth":
        return settings[name][features[name]]
    if name in ("recent", "local_recent"):
        return features[name]
    fit = settings[name]
    x = np.clip((features[name] - fit["center"]) / fit["scale"], -6, 6)
    return softmax(x @ fit["coef"].T + fit["intercept"], axis=1)


def energy_samples(train_energy, train_band):
    raw = [np.sort(train_energy[train_band == k]) for k in range(N_BANDS)]
    cap = float(np.quantile(train_energy, .98))
    guarded = [*raw[:-1], np.minimum(raw[-1], cap)]
    return {"empirical": raw, "limited_tail": guarded}, cap


def quantile_j(p, samples, quantile):
    shape = p.shape[:-1]
    p = p.reshape(-1, N_BANDS)
    cumulative = np.cumsum(p, axis=-1)
    index = np.minimum(np.sum(cumulative < quantile, axis=-1), N_BANDS - 1)
    previous = np.column_stack([np.zeros(len(p)), cumulative[:, :-1]])
    result = np.empty(len(p))
    for k, support in enumerate(samples):
        mask = index == k
        fraction = (quantile - previous[mask, k]) / np.maximum(p[mask, k], 1e-15)
        rank = np.clip(np.ceil(fraction * len(support)).astype(int) - 1, 0, len(support) - 1)
        result[mask] = support[rank]
    return result.reshape(shape)


def mark_scores(p, energy, group, samples):
    e = np.log10(energy)
    values = [np.log10(x) for x in samples]
    first = np.column_stack([np.abs(e[:, None] - v).mean(axis=1) for v in values])
    pair = np.array([[np.abs(u[:, None] - v).mean() for v in values] for u in values])
    crps = np.sum(p * first, axis=1) - .5 * np.sum((p @ pair) * p, axis=1)
    loss = -np.log(p[np.arange(len(group)), group])
    med = quantile_j(p, samples, .5)
    return {"band_nll": loss, "upper_brier": (p[:, -1] - (group == 2))**2,
            "log_energy_crps": crps, "log_energy_abs_error": np.abs(np.log10(med) - e),
            "median_j": med, "interval80_hit": (quantile_j(p, samples, .1) <= energy) &
                                               (energy <= quantile_j(p, samples, .9))}
