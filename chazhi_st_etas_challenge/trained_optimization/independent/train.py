"""Fit a causal XYZ and three-view probability decoder on original catalogue points."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, softmax


OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[1]
WORKSPACE = EXPERIMENT.parent
EVENT_PROCESS = WORKSPACE / "chazhi_st_event_process"
V4 = EVENT_PROCESS / "results/v4_energy_attribution"
sys.path[:0] = [str(EVENT_PROCESS), str(V4), str(EVENT_PROCESS / "results/v3_marked_process"), str(EXPERIMENT)]
from catalog import load_site
from compare import paired_blocks
from face import load_face
from run_attribution import tight_volume


HISTORY_DAYS = 9
BACK_DAYS = 180
THRESHOLD = 10000.0
CUT = 3.5
GEOMETRIES = ((15, 15, 7.5), (30, 30, 15), (60, 60, 30), (120, 120, 60), (45, 22, 12))
RECENCY = ((1.5, 0.0), (4.0, 1.0), (9.0, 2.0))
RIDGES = (0.0002, 0.001, 0.006, 0.035)
VIEWS = ((0, 1), (0, 2), (1, 2))
# An expert is geometry, causal face translation, recency/mark channel, and view.
# Empty view denotes the joint XYZ component. -1/-2 name two background components.
EXPERTS = ((-1, False, -1, ()), (-2, False, -1, ())) + tuple(
    (g, shift, w, ()) for g in range(len(GEOMETRIES)) for shift in (False, True) for w in range(len(RECENCY))
) + tuple((g, False, w, view) for g in (1, 2) for w in (1,) for view in VIEWS)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def axis_mass(centers, axis_edges, sigma, cells=None):
    # Integrate the truncated Gaussian on precisely the target voxel edges.
    if cells is None:
        low, high = axis_edges[:-1], axis_edges[1:]
    else:
        low, high = axis_edges[cells], axis_edges[cells + 1]
    center = centers[:, None]
    a = np.clip((low[None, :] - center) / sigma, -CUT, CUT)
    b = np.clip((high[None, :] - center) / sigma, -CUT, CUT)
    norm = ndtr(np.clip((axis_edges[-1] - centers) / sigma, -CUT, CUT)) \
        - ndtr(np.clip((axis_edges[0] - centers) / sigma, -CUT, CUT))
    return (ndtr(b) - ndtr(a)) / norm[:, None]


class History:
    def __init__(self, site):
        self.site = site
        self.front, self.front_audit = load_face(site)
        self.widths = tuple(np.diff(axis) for axis in site.edges)
        self.uniform_axes = tuple(width / width.sum() for width in self.widths)
        self.size = tuple(len(axis) for axis in self.widths)
        self.time_bins = np.floor(site.times).astype(int)
        self.starts = np.searchsorted(site.times, np.arange(len(site.dates) + 1))

    def issue(self, day):
        site = self.site
        recent = slice(self.starts[max(0, day - HISTORY_DAYS)], self.starts[day])
        past = slice(self.starts[max(0, day - BACK_DAYS)], self.starts[day])
        xyz = site.xyz[recent]
        energy = site.energy_j[recent]
        delta = day - site.times[recent]
        previous = self.time_bins[recent]
        assert np.all(delta > 0)
        bg_axes = []
        for axis, size in enumerate(self.size):
            historical = site.voxels[past, axis]
            weight = np.where(site.energy_j[past] >= THRESHOLD, 2., 1.)
            hist = np.bincount(historical, weights=weight, minlength=size).astype(float)
            p = gaussian_filter1d(hist, (60, 35, 24)[axis] / 5.0, mode="constant") + 0.1*self.uniform_axes[axis]
            bg_axes.append(p / np.sum(p))
        if len(xyz):
            old_front = self.front[np.minimum(previous + 2, day)]
            step = np.nan_to_num(self.front[day] - old_front)
            shifted = xyz.copy()
            shifted[:, 0] = np.clip(xyz[:, 0] + np.clip(step, -100, 100),
                                     site.edges[0][0], site.edges[0][-1])
            weights = []
            for tau, gamma in RECENCY:
                mark = np.log1p(energy / THRESHOLD)
                raw = np.exp(-delta / tau) * (1.0 + gamma * mark)
                weights.append(raw / raw.sum())
            spread = np.sqrt(np.mean(np.square(np.std(xyz, axis=0))))
            hot_share = float(np.mean(energy >= THRESHOLD))
        else:
            shifted = xyz
            weights = [np.empty(0) for _ in RECENCY]
            spread, hot_share = 0.0, 0.0
        features = np.array([np.log1p(len(xyz)), hot_share, np.log1p(spread),
                             np.log1p(max(0, np.nan_to_num(site.mining[day, 0]))),
                             float(np.isfinite(self.front[day]))])
        return (xyz, shifted), tuple(weights), tuple(bg_axes), features

    def axis_predictions(self, xyz, g, cells=None):
        return tuple(axis_mass(xyz[:, i], axis, GEOMETRIES[g][i], None if cells is None else cells[:, i])
                     for i, axis in enumerate(self.site.edges))

    def event_experts(self, day, cells):
        xyz, weights, backgrounds, features = self.issue(day)
        outer = lambda axes: np.prod(np.column_stack([axis[cells[:, i]] for i, axis in enumerate(axes)]), axis=1)
        uniform, bg = outer(self.uniform_axes), outer(backgrounds)
        cols = [uniform, bg]
        memo = {}
        for g, shift, k, view in EXPERTS[2:]:
            if not len(xyz[0]):
                cols.append(bg)
                continue
            key = g, shift
            if key not in memo:
                memo[key] = self.axis_predictions(xyz[int(shift)], g, cells)
            axes = memo[key]
            w = weights[k]
            if not view:
                p = w @ (axes[0] * axes[1] * axes[2])
            else:
                i, j = view
                orth = 3 - i - j
                p = (w @ (axes[i] * axes[j])) * (w @ axes[orth])
            cols.append(p)
        return np.column_stack(cols), features

    def field(self, day, coefficient):
        xyz, weights, backgrounds, _ = self.issue(day)
        if not len(xyz[0]):
            coefficient = coefficient.copy()
            coefficient[1] = coefficient[1:].sum()
            coefficient[2:] = 0
        field = np.zeros(self.size, dtype=np.float32)
        for c, axes in zip(coefficient[:2], (self.uniform_axes, backgrounds), strict=True):
            field += np.einsum("i,j,k->ijk", *axes, dtype=np.float32, casting="unsafe") * c
        # Experts with the same finite-support geometry share their event coefficients.
        point_weights = defaultdict(lambda: np.zeros(len(xyz[0])))
        projections = []
        axes_cache = {}
        for c, (g, shift, k, view) in zip(coefficient[2:], EXPERTS[2:], strict=True):
            if c == 0.0:
                continue
            if view:
                projections.append((c, g, shift, k, view))
            else:
                point_weights[g, shift] += c * weights[k]
        for (g, shift), w in point_weights.items():
            axes = self.axis_predictions(xyz[int(shift)], g)
            axes_cache[g, shift] = axes
            for i, weight in enumerate(w):
                if weight == 0.0:
                    continue
                limits = [np.flatnonzero(axis[i]) for axis in axes]
                slices = tuple(slice(limit[0], limit[-1] + 1) for limit in limits)
                values = tuple(axis[i, part].astype(np.float32) for axis, part in zip(axes, slices, strict=True))
                result = (np.float32(weight) * values[0][:, None, None]) * values[1][None, :, None]
                result = result * values[2][None, None, :]
                field[slices] += result
        for c, g, shift, k, view in projections:
            key = g, shift
            if key not in axes_cache:
                axes_cache[key] = self.axis_predictions(xyz[int(shift)], g)
            axes = axes_cache[key]
            i, j = view
            orth = 3 - i - j
            w = weights[k]
            pair = (axes[i].T * w) @ axes[j]
            cross = w @ axes[orth]
            result = np.einsum("ij,k->ijk", pair, cross, dtype=np.float32, casting="unsafe")
            inverse = np.argsort([i, j, orth])
            field += np.float32(c) * result.transpose(inverse)
        total = field.sum(dtype=np.float64)
        if not np.isclose(total, 1.0, atol=3e-6, rtol=0):
            raise ValueError(f"Non-normalized field {total} on day {day}")
        return field


def design(raw, center, scale):
    return np.column_stack([np.ones(len(raw)), np.clip((raw - center) / scale, -4.0, 4.0)])


def fit(gate, mass, ridge):
    n, n_experts = mass.shape
    x_dim = gate.shape[1]
    with np.errstate(divide="ignore"):
        log_y = np.log(mass)

    def loss(flat):
        theta = flat.reshape(n_experts, x_dim)
        eta = gate @ theta.T
        one = logsumexp(eta, axis=1)
        two = logsumexp(eta + log_y, axis=1)
        g = np.exp(eta - one[:, None]) - np.exp(eta + log_y - two[:, None])
        obj = np.mean(one - two) + ridge * np.sum(theta**2) / 2.0
        grad = g.T @ gate / n + ridge * theta
        return obj, grad.ravel()

    result = minimize(loss, np.zeros(n_experts * x_dim), jac=True, method="L-BFGS-B",
                      options={"maxiter": 350, "ftol": 1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x.reshape(n_experts, x_dim)


def archive_events(site):
    path = EXPERIMENT / "results/event_forecasts.csv"
    rows = pd.read_csv(path, dtype={"site": str, "event_id": str})
    return rows[(rows.site == site.name) & (rows.method == "route3")].copy(), path


def prepare(h, selected):
    site = h.site
    pieces, features = [], []
    for day, positions in selected.groupby("day", sort=True):
        mass, f = h.event_experts(day, positions[["ix", "iy", "iz"]].to_numpy(dtype=int))
        pieces.append(mass)
        features.append(np.repeat(f[None, :], len(positions), axis=0))
    return np.concatenate(pieces), np.concatenate(features)


def compare(events):
    rows = []
    for (site, cohort, method), subset in events.groupby(["site", "cohort", "method"], sort=True):
        for metric in ("mass_nll", "hit_1", "hit_2p5"):
            value = subset[metric]
            anchor = subset[f"{metric}_route3"]
            diff = (value - anchor).to_numpy()
            rows.append({"site": site, "cohort": cohort, "method": method, "metric": metric, "events": len(subset),
                         "score": value.mean(), "route3": anchor.mean(), "delta": diff.mean(),
                         **paired_blocks(subset.date, diff)})
    return pd.DataFrame(rows)


def run(site_name):
    site = load_site(site_name)
    h = History(site)
    out_dir = OUT / site_name
    out_dir.mkdir(exist_ok=True)
    day_index = {d.isoformat(): i for i, d in enumerate(site.dates)}
    rows = pd.DataFrame(site.voxels, columns=["ix", "iy", "iz"])
    rows["day"] = h.time_bins
    rows["event_id"] = site.event_ids
    cd = site.energy_j >= THRESHOLD
    tr, val = [rows[site.strict[h.time_bins] & cd & (site.split[h.time_bins] == split)].sort_values("day", kind="stable")
               for split in ("train", "validation")]
    expected = (415, 33) if site_name == "6306" else (83, 56)
    assert (len(tr), len(val)) == expected
    run_modes = {"xyz": np.array([not e[-1] for e in EXPERTS]), "xyz_and_views": np.ones(len(EXPERTS), dtype=bool)}
    p_train, f_train = prepare(h, tr)
    p_validation, f_validation = prepare(h, val)
    center = f_train.mean(axis=0)
    scale = np.maximum(f_train.std(axis=0), 0.05)
    train_gate = design(f_train, center, scale)
    validation_gate = design(f_validation, center, scale)
    all_results, winners = [], {}
    for label, include in run_modes.items():
        for dim in (1, train_gate.shape[1]):
            for ridge in RIDGES:
                theta = fit(train_gate[:, :dim], p_train[:, include], ridge)
                coeff = softmax(validation_gate[:, :dim] @ theta.T, axis=1)
                val_nll = float(-np.mean(np.log(np.sum(p_validation[:, include] * coeff, axis=1))))
                record = {"model": label, "dim": dim, "ridge": ridge, "validation_nll": val_nll}
                all_results.append(record)
                if label not in winners or val_nll < winners[label][0]["validation_nll"]:
                    winners[label] = (record, theta, include)
    pd.DataFrame(all_results).to_csv(out_dir / "validation_summary.csv", index=False)
    lock = {"site": site_name, "selection": "lowest validation event mass NLL separately for each model",
            "n_train": len(tr), "n_validation": len(val), "workspace_sources_sha256": site.source_hashes,
            "face_sha256": h.front_audit["sources_sha256"], "code_sha256": sha(Path(__file__)),
            "experts": EXPERTS, "geometries": GEOMETRIES, "history_days": HISTORY_DAYS,
            "training_feature_center": center.tolist(), "training_feature_scale": scale.tolist(),
            "locked_models": {k: {**r, "weights": w.tolist(), "expert_mask": m.tolist()}
                              for k, (r, w, m) in winners.items()}}
    (out_dir / "validation_lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(f"{site_name}: locked candidates {[(k, v[0]) for k, v in winners.items()]}", flush=True)
    refs, source = archive_events(site)
    refs["day"] = refs.date.map(day_index)
    assert refs.groupby("cohort").size().to_dict() == (
        {"common": 137, "report_assisted": 139} if site_name == "6306" else {"common": 105})
    duplicated = refs.drop_duplicates("event_id")
    np.testing.assert_array_equal(duplicated[["ix", "iy", "iz"]].to_numpy(dtype=int),
                                  rows.set_index("event_id").loc[duplicated.event_id, ["ix", "iy", "iz"]].to_numpy())
    groups = list(refs.groupby("day", sort=True))
    predictions = []
    for n, (day, same_day) in enumerate(groups, 1):
        cells = same_day[["ix", "iy", "iz"]].to_numpy(dtype=int)
        masses, feature = h.event_experts(day, cells)
        features = design(feature[None, :], center, scale)
        for name, (meta, theta, selected) in winners.items():
            coeff = np.zeros(len(EXPERTS))
            coeff[selected] = softmax(features[:, :meta["dim"]] @ theta.T, axis=1)[0]
            expected_event_mass = masses @ coeff
            dense = h.field(day, coeff)
            # The dense float32 field accumulates hundreds of small local components.
            # Point scores use float64; this only bounds the rank field's rounding error.
            np.testing.assert_allclose(dense[tuple(cells.T)], expected_event_mass, rtol=2e-5, atol=3e-11)
            hits = tight_volume(dense, cells, site.edges, site_name == "6306")
            pred = same_day.rename(columns={k: k + "_route3" for k in ("mass_nll", "hit_1", "hit_2p5")}).copy()
            pred["method"] = f"independent_{name}"
            pred["mass_nll"] = -np.log(expected_event_mass)
            pred["hit_1"] = hits[0.01][0].astype(int)
            pred["hit_2p5"] = hits[0.025][0].astype(int)
            predictions.append(pred.drop(columns=["day", "density_nll"]))
        if n == 1 or n % 10 == 0 or n == len(groups):
            print(f"{site_name} evaluation {n}/{len(groups)}", flush=True)
    full = pd.concat(predictions, ignore_index=True)
    full.to_csv(out_dir / "evaluation_events.csv", index=False)
    summary = compare(full)
    summary.to_csv(out_dir / "evaluation_pairs.csv", index=False)
    (out_dir / "audit.json").write_text(json.dumps({"frozen_comparison_csv_sha256": sha(source),
        "n_test_events_per_cohort": refs.groupby("cohort").size().to_dict(),
        "normalized_dense_field": True, "exact_probability_verified_at_outcomes": True}, indent=2) + "\n",
        encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("site", choices=("6306", "1208"))
    run(parser.parse_args().site)
