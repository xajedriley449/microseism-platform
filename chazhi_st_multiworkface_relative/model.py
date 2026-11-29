"""Transfer source-fitted mine-seismic fields through a workface-relative frame."""

from dataclasses import dataclass
import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr


PROBABILITY_FLOOR = 0.05


@dataclass(frozen=True)
class Workface:
    """One issue's geometry in the target map's aligned metric coordinate frame."""

    front_x: float
    center_y: float
    width: float
    advance_sign: int = 1
    cross_sign: int = 1

    def __post_init__(self):
        if not np.isfinite([self.front_x, self.center_y, self.width]).all() or self.width <= 0:
            raise ValueError("A workface needs a finite front and transverse center, and a positive width")
        if self.advance_sign not in (-1, 1) or self.cross_sign not in (-1, 1):
            raise ValueError("Advance and transverse directions must be expressed as signs")

    def axes(self, x, y, transverse):
        if transverse not in {"width_fraction", "centered_m"}:
            raise ValueError(f"Unrecognized transverse units {transverse}")
        width_scale = self.width if transverse == "width_fraction" else 1.0
        return (self.advance_sign * (np.asarray(x) - self.front_x),
                self.cross_sign * (np.asarray(y) - self.center_y) / width_scale)

    def transform(self, points, transverse, *, roof_z_at_points=None):
        points = np.asarray(points, dtype=float)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.isfinite(points).all():
            raise ValueError("Training points must be finite XY or XYZ rows")
        relative = self.axes(points[:, 0], points[:, 1], transverse)
        if points.shape[1] == 2:
            return np.column_stack(relative)
        roof = np.asarray(roof_z_at_points, dtype=float)
        if roof.shape != (len(points),) or not np.isfinite(roof).all():
            raise ValueError("XYZ requires a verified, aligned roof elevation for each location")
        return np.column_stack((*relative, points[:, 2] - roof))


def physical_uniform(edges):
    widths = [np.diff(np.asarray(axis, dtype=float)) for axis in edges]
    if not widths or any(not size.size or np.any(~np.isfinite(size) | (size <= 0)) for size in widths):
        raise ValueError("Grid cell edges must be finite and strictly increasing")
    result = widths[0] / widths[0].sum()
    for width in widths[1:]:
        result = np.multiply.outer(result, width / width.sum())
    return result


def axis_mass(relative_edges, center, sigma):
    u = (relative_edges - center) / sigma
    a, b = u[..., :-1], u[..., 1:]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    return np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))


@dataclass(frozen=True)
class RelativeGaussian:
    means: tuple[float, ...]
    scales: tuple[float, ...]
    transverse: str = "width_fraction"
    uniform_fraction: float = PROBABILITY_FLOOR

    def __post_init__(self):
        if len(self.means) not in (2, 3) or len(self.means) != len(self.scales):
            raise ValueError("A Gaussian must define either XY or XYZ centers and scales")
        if (not np.isfinite(self.means).all() or not np.isfinite(self.scales).all()
                or min(self.scales) <= 0 or not 0 <= self.uniform_fraction <= 1):
            raise ValueError("Gaussian parameters must be finite, with positive scales and a valid floor")

    @classmethod
    def fit(cls, relative, transverse="width_fraction"):
        relative = np.asarray(relative, dtype=float)
        if relative.ndim != 2 or len(relative) < 2 or not np.isfinite(relative).all():
            raise ValueError("At least two valid source events are required to estimate a Gaussian")
        return cls(tuple(relative.mean(axis=0)), tuple(relative.std(axis=0)), transverse)

    def field(self, edges, target, *, roof_z_xy=None):
        """Integrate Gaussian probability into the target's fixed map grid."""
        if len(edges) != len(self.means):
            raise ValueError("Target geometry dimension must match the fitted Gaussian")
        uniform = physical_uniform(edges)
        x, y = target.axes(edges[0], edges[1], self.transverse)
        mass = np.multiply.outer(axis_mass(x, self.means[0], self.scales[0]),
                                 axis_mass(y, self.means[1], self.scales[1]))
        if len(edges) == 3:
            roof = np.asarray(roof_z_xy, dtype=float)
            if roof.shape != mass.shape or not np.isfinite(roof).all():
                raise ValueError("XYZ requires a finite, verified, aligned roof elevation on each XY cell")
            heights = np.asarray(edges[2], dtype=float) - roof[..., None]
            mass = mass[..., None] * axis_mass(heights, self.means[2], self.scales[2])
        total = float(mass.sum())
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Gaussian has no representable support on the target grid")
        return (1.0 - self.uniform_fraction) * mass / total + self.uniform_fraction * uniform


@dataclass(frozen=True)
class EngineeringCount:
    means: tuple[float, ...]
    scales: tuple[float, ...]
    beta: tuple[float, ...]
    missing_rate: float

    @staticmethod
    def design(values, means, scales):
        values = np.atleast_2d(np.asarray(values, dtype=float))
        observed = np.isfinite(values)
        z = np.divide(np.where(observed, values, means) - means, scales).clip(-3, 3)
        return np.column_stack((np.ones(len(values)), z, ~observed))

    @classmethod
    def fit(cls, values, counts):
        values = np.asarray(values, dtype=float)
        counts = np.asarray(counts, dtype=float)
        if len(values) != len(counts) or len(counts) < 2 or np.any(counts < 0) or not np.isfinite(counts).all():
            raise ValueError("Training count data are empty or inconsistent")
        available = np.isfinite(values)
        sums = available.sum(axis=0)
        means = np.where(available, values, 0).sum(axis=0) / np.maximum(sums, 1)
        scales = np.sqrt((np.where(available, values - means, 0) ** 2).sum(axis=0) / np.maximum(sums, 1))
        scales[scales < 1e-8] = 1
        design = cls.design(values, means, scales)
        baseline = float(max(counts.mean(), 0.01))
        start = np.zeros(design.shape[1])
        start[0] = np.log(baseline)

        def objective(beta):
            linear = design @ beta
            rate = np.exp(linear)
            penalty = beta.copy()
            penalty[0] = 0
            return (np.mean(rate - counts * linear) + 0.05 * (penalty @ penalty),
                    design.T @ (rate - counts) / len(counts) + 0.10 * penalty)

        fit = minimize(objective, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-13})
        if not fit.success:
            raise RuntimeError(f"Source-only count model failed: {fit.message}")
        return cls(tuple(means), tuple(scales), tuple(fit.x), baseline)

    def forecast(self, values):
        design = self.design(values, self.means, self.scales)
        rates = np.exp(design @ self.beta)
        missing = ~np.isfinite(np.atleast_2d(values)).any(axis=1)
        return np.where(missing, self.missing_rate, rates)


def occurrence_fields(mass, expected_count):
    if not math.isfinite(expected_count) or expected_count < 0:
        raise ValueError("Expected count must be finite and nonnegative")
    rate = expected_count * mass
    return rate, -np.expm1(-rate)
