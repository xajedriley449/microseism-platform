"""Optimize stand-alone 3D energy allocation using causal energy-field kernels."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from direct_energy_data import ENVIRONMENT, THRESHOLDS, _module, load_site
from train_direct_energy import records, voxel_volumes


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "energy_optimization"
FLOOR = .02
LIMIT_SIGMA = 3.


@dataclass(frozen=True)
class Kernel:
    name: str
    band: str
    lag_days: int
    half_life_days: float
    widths_zyx_m: tuple
    power: float = .5
    shift: bool = False
    front_shift: float = 0.


KERNELS = (
    Kernel("raw_high_9d", "high", 9, np.inf, (10., 40., 40.), 1.),
    Kernel("fast_high", "high", 9, 3., (6., 24., 24.)),
    Kernel("recent_high", "high", 9, 5., (12., 45., 45.)),
    Kernel("fast_low", "low", 9, 3., (7., 24., 24.)),
    Kernel("recent_low", "low", 9, 5., (15., 47., 47.)),
    Kernel("memory_high", "high", 60, 18., (18., 72., 72.)),
    Kernel("memory_low", "low", 35, 12., (18., 70., 70.)),
    Kernel("moving_high", "high", 9, 4., (8., 29., 29.), shift=True),
    Kernel("moving_low", "low", 9, 4., (8., 29., 29.), shift=True),
)
FAMILIES = {"short": (0, 1, 2, 3, 4), "short_memory": (0, 1, 2, 3, 4, 5, 6),
            "short_memory_motion": tuple(range(len(KERNELS)))}
FRONT_KERNELS = (
    Kernel("face_short_high", "high", 9, 5., (8., 30., 42.), front_shift=1.),
    Kernel("face_short_low", "low", 9, 4., (10., 29., 40.), front_shift=1.),
    Kernel("face_memory_high", "high", 70, 22., (15., 43., 65.), front_shift=1.),
    Kernel("face_memory_low", "low", 45, 14., (16., 43., 60.), front_shift=1.),
)


@dataclass(frozen=True)
class AxisKernels:
    matrix: np.ndarray
    windows: tuple


class EnergyKernels:
    def __init__(self, site, mining_aligned=False):
        self.site = site
        self.configs = KERNELS
        self.families = FAMILIES.copy()
        self.mining = None
        if mining_aligned:
            loader = _module(ENVIRONMENT / "site_data.py", "_direct_energy_zhao_catalog")
            source = loader.mining_source(site.name)
            point = source[["track_x", "transport_x"]].mean(axis=1)
            across = source[["track_y", "transport_y"]].mean(axis=1)
            snapshot = pd.DataFrame({"day": source.day, "x": point, "y": across}).dropna().sort_values("day")
            snapshot = snapshot.drop_duplicates("day", keep="last")
            self.mining = (snapshot.day.to_numpy(), snapshot[["y", "x"]].to_numpy())
            self.configs += FRONT_KERNELS
            aligned = tuple(range(len(KERNELS), len(self.configs)))
            self.families["front_recent_memory"] = (*self.families["short_memory"], *aligned)
            self.families["front_and_motion"] = (*self.families["short_memory_motion"], *aligned)
        self.volumes = voxel_volumes(site)
        self.uniform = self.volumes / self.volumes.sum(dtype=np.float64)
        self.centers = tuple((axis[:-1] + axis[1:]) * .5 for axis in site.edges_xyz[::-1])
        self.steps = np.array([np.median(np.diff(axis)) for axis in site.edges_xyz[::-1]])
        # One observation per occupied cell and day for each input energy band.
        self.catalogue = {}
        for name, selected in (("high", site.event_energy_j >= site.threshold_j),
                               ("low", site.event_energy_j < site.threshold_j)):
            key = np.column_stack((site.event_day[selected], site.event_voxels_zyx[selected]))
            entries, inverse = np.unique(key, axis=0, return_inverse=True)
            values = np.bincount(inverse, weights=site.event_energy_j[selected], minlength=len(entries))
            self.catalogue[name] = (entries, values)
        self.axes = tuple(tuple(self.kernel_axis(axis, sigma) for axis, sigma in enumerate(config.widths_zyx_m))
                          for config in self.configs)

    def kernel_axis(self, dimension, sigma):
        centers = self.centers[dimension]
        widths = np.diff(self.site.edges_xyz[::-1][dimension])
        distances = np.subtract.outer(centers, centers)
        matrix = np.exp(-.5 * (distances / sigma) ** 2) * widths
        matrix[np.abs(distances) >= LIMIT_SIGMA * sigma] = 0.
        matrix /= matrix.sum(axis=1, keepdims=True)
        low = np.searchsorted(centers, centers - LIMIT_SIGMA * sigma, side="right")
        high = np.searchsorted(centers, centers + LIMIT_SIGMA * sigma, side="left")
        windows = tuple(slice(left, right) for left, right in zip(low, high, strict=True))
        return AxisKernels(matrix, windows)

    def align_to_front(self, seeds, dates, issue, fraction):
        days, position = self.mining
        available = issue - 2
        current = np.searchsorted(days, available, side="right") - 1
        gap = 55 if self.site.name == "7303" else 7
        if current < 0 or available - days[current] > gap:
            return seeds
        earlier = np.searchsorted(days, dates - 2, side="right") - 1
        valid = (earlier >= 0) & (dates - 2 - days[np.maximum(earlier, 0)] <= gap)
        motion = np.zeros((len(seeds), 2))
        motion[valid] = fraction * np.clip(position[current] - position[earlier[valid]], -150., 150.)
        shifted = seeds.copy()
        shifted[:, 1:] += np.rint(motion / self.steps[1:]).astype(int)
        return np.clip(shifted, 0, np.array(self.site.shape) - 1)

    def prior(self, issue, kernel):
        config = self.configs[kernel]
        entry, energy = self.catalogue[config.band]
        left, right = np.searchsorted(entry[:, 0], [issue - config.lag_days, issue])
        seeds = entry[left:right, 1:]
        ages = issue - entry[left:right, 0]
        signal = np.power(energy[left:right] / self.site.threshold_j, config.power)
        if config.front_shift and len(seeds):
            seeds = self.align_to_front(seeds, entry[left:right, 0], issue, config.front_shift)
        if config.shift and signal.sum() > 0:
            recent = (ages <= 3) & (signal > 0)
            older = (ages > 3) & (signal > 0)
            if recent.sum() >= 4 and older.sum() >= 4:
                before = np.average(seeds[older], weights=signal[older], axis=0)
                after = np.average(seeds[recent], weights=signal[recent], axis=0)
                max_m = np.array([5., 35., 35.])
                delta = np.rint(np.clip(.5 * (after - before) * self.steps, -max_m, max_m) / self.steps).astype(int)
                seeds = np.clip(seeds + delta, 0, np.array(self.site.shape) - 1)
        weight = signal * np.exp2(-ages / config.half_life_days)
        total = weight.sum()
        if total:
            return seeds, weight / total
        return seeds[:0], weight[:0]

    def at_targets(self, day):
        index = tuple(day.targets_zyx.T)
        uniform = self.uniform[index]
        outputs = []
        for k, axes in enumerate(self.axes):
            seeds, weights = self.prior(day.day, k)
            if not len(seeds):
                outputs.append(uniform)
                continue
            conditional = np.ones((len(seeds), day.n_cd))
            for dimension, axis in enumerate(axes):
                conditional *= axis.matrix[seeds[:, dimension, None], day.targets_zyx[None, :, dimension]]
            outputs.append((1. - FLOOR) * (weights @ conditional) + FLOOR * uniform)
        return np.column_stack(outputs)

    def field(self, day, mixture):
        result = np.zeros(self.site.shape, dtype=np.float32)
        uniform = 0.
        for k in np.flatnonzero(mixture):
            plan = float(mixture[k])
            seeds, weights = self.prior(day.day, k)
            if not len(seeds):
                uniform += plan
                continue
            uniform += plan * FLOOR
            axes = self.axes[k]
            for seed, coefficient in zip(seeds, weights * plan * (1. - FLOOR), strict=True):
                windows = tuple(axis.windows[i] for i, axis in zip(seed, axes, strict=True))
                z, y, x = (axis.matrix[i, window].astype(np.float32, copy=False)
                           for axis, i, window in zip(axes, seed, windows, strict=True))
                result[windows] += coefficient * z[:, None, None] * y[None, :, None] * x[None, None, :]
        result += (uniform * self.uniform).astype(np.float32)
        np.testing.assert_allclose(result.sum(dtype=np.float64), 1., atol=2e-6)
        return result


def score_rows(site, kernels, split):
    days = [site.day(date) for date in site.splits[split]]
    days = [day for day in days if day.n_cd]
    probabilities = np.concatenate([kernels.at_targets(day) for day in days])
    events = pd.DataFrame({"date": np.repeat([day.date for day in days], [day.n_cd for day in days]),
                           "energy_j": np.concatenate([day.energy_j for day in days]),
                           "event_id": np.concatenate([day.event_ids for day in days]),
                           "day_share": np.concatenate([day.energy_j / day.actual_j for day in days])})
    assert (probabilities > 0).all() and np.isfinite(probabilities).all()
    return days, events, probabilities


def optimize_mixture(data, weights, columns):
    components = data[:, columns]
    weights = weights / weights.sum()
    prior = .003 / len(columns)
    mixture = np.full(len(columns), 1. / len(columns))
    for _ in range(1300):
        probability = components @ mixture
        responsibility = components * mixture / probability[:, None]
        updated = responsibility.T @ weights + prior
        updated /= updated.sum()
        change = np.max(np.abs(mixture - updated))
        mixture = updated
        if change < 1e-10:
            break
    result = np.zeros(data.shape[1])
    result[list(columns)] = mixture
    return result


def score_mixture(events, probability, mixture):
    nll = -np.log(probability @ mixture)
    day = events.assign(loss=nll * events.energy_j).groupby("date", sort=False)[["energy_j", "loss"]].sum()
    pooled = day.loss.sum() / day.energy_j.sum()
    average = np.mean(day.loss / day.energy_j)
    leave_peak = day.drop(day.energy_j.idxmax())
    peak_robust = leave_peak.loss.sum() / leave_peak.energy_j.sum()
    return {"energy_nll": pooled, "equal_day_nll": average, "energy_nll_without_peak": peak_robust,
            "rank_nll": .40 * pooled + .35 * average + .25 * peak_robust}


def fit(site, kernels):
    _, train, scores = score_rows(site, kernels, "train")
    _, val, v_scores = score_rows(site, kernels, "validation")
    base = np.eye(len(kernels.configs))[0]
    qmax = float(train.energy_j.quantile(.95))
    raw_capped = np.minimum(train.energy_j.to_numpy(), qmax)
    selectors = {
        "equal_day": train.day_share.to_numpy(),
        "capped_j": raw_capped,
    }
    mixtures = {"history9_raw": base}
    for family, columns in kernels.families.items():
        for loss, values in selectors.items():
            mixtures[f"{family}_{loss}"] = optimize_mixture(scores, values, columns)
    validation = pd.DataFrame([{"site": site.name, "model": name, **score_mixture(val, v_scores, mixture)}
                               for name, mixture in mixtures.items()]).sort_values("rank_nll")
    name = validation.iloc[0].model
    return name, mixtures[name], validation, mixtures


def evaluate(site, kernels, mixture):
    events = []
    days, _, probability = score_rows(site, kernels, "evaluation")
    position = 0
    for day in days:
        dense = kernels.field(day, mixture)
        expected = probability[position:position + day.n_cd] @ mixture
        position += day.n_cd
        np.testing.assert_allclose(dense[tuple(day.targets_zyx.T)], expected, rtol=1.5e-5, atol=1e-10)
        events.append(records("independent_kernels", site, day, dense, kernels.volumes))
    return pd.concat(events, ignore_index=True)


def main(site_name, mining_aligned=False):
    site = load_site(site_name)
    kernels = EnergyKernels(site, mining_aligned)
    name, mixture, validation, all_mixtures = fit(site, kernels)
    print(f"{site.name} validation: {name}  {validation.iloc[0].rank_nll:.4f}", flush=True)
    report = evaluate(site, kernels, mixture)
    directory = OUTPUT / ("mining_aligned" if mining_aligned else "independent") / site.name
    directory.mkdir(parents=True, exist_ok=True)
    validation.to_csv(directory / "validation.csv", index=False)
    report.to_csv(directory / "events.csv", index=False)
    details = {"site": site.name, "threshold_j": site.threshold_j, "selected_model": name,
               "selection": "minimize .40 pooled J NLL + .35 equal-positive-day NLL + .25 pooled J NLL after dropping the largest validation day",
               "energy_inputs": "raw joule sums per voxel/day in below-threshold and at/above-threshold bands, smoothed with a positive volume floor",
               "mining_aligned": mining_aligned,
               "mining_boundary": "each available workface snapshot is no later than two calendar days before the relevant issue; otherwise use uncompensated locations",
               "parameters": {candidate: dict(zip((kernel.name for kernel in kernels.configs), values.tolist(), strict=True))
                              for candidate, values in all_mixtures.items()}}
    (directory / "protocol.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"{site.name}: pooled NLL {np.average(report.nll_mass, weights=report.observed_j):.5f}, "
          f"energy capture at 1% {np.average(report['hit_0.01'], weights=report.observed_j):.3%}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=THRESHOLDS)
    parser.add_argument("--mining-aligned", action="store_true")
    args = parser.parse_args()
    main(args.site, args.mining_aligned)

