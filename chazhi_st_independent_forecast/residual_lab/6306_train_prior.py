"""Forward-only route 3 style priors for residual training on 6306."""

from argparse import ArgumentParser
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit


PROJECT = Path(__file__).resolve().parents[1]
ROUTE = PROJECT.parent / "chazhi_st_event_process"
ADAPTATION = PROJECT.parent / "chazhi_st_adaptive_octree/adaptive_kde"
sys.path[:0] = [str(ROUTE), str(ADAPTATION)]

from catalog import load_site
from kernel_adaptation import rescale_frozen, scales_from_history
from results.v3_marked_process.activity import face_distance, fit_binary, standardize, standardizer
from results.v3_marked_process.face import face_6306
from results.v3_marked_process.kernels import KernelSetting, axis_mass
from results.v4_energy_attribution.frozen_v3 import BAND_EDGES_J, FrozenV3, PacketLibrary


SETTING = KernelSetting(sigma_xy=80.0, sigma_z=40.0, tau=2.0, prior_fraction=0.25)
AXIS_WIDTHS = (SETTING.sigma_xy, SETTING.sigma_xy, SETTING.sigma_z)
BACKGROUND_WIDTHS = (100.0, 100.0, 45.0)
ADAPTATION_EXPONENT = 0.5
MARK_RIDGE = 40.0
DEFAULT_STOP = date(2022, 1, 1)
GROUPS = ("AB", "CD", "all")


class EarlyPrior6306:
    """Refit only to the strict catalogue prefix before each target month.

    At and after fit_stop, all fitted parameters stay fixed. For every forecast,
    the nine-day event history and D−2 face coordinate still advance daily.
    """

    def __init__(self, site=None, *, fit_stop=DEFAULT_STOP, face=None):
        self.site = load_site("6306") if site is None else site
        if self.site.name != "6306":
            raise ValueError("The early prior is defined only for 6306")
        self.fit_stop = date.fromisoformat(fit_stop) if isinstance(fit_stop, str) else fit_stop
        self.days = {day: index for index, day in enumerate(self.site.dates)}
        if self.fit_stop not in self.days:
            raise ValueError("The exclusive parameter fitting boundary must be on the catalogue calendar")
        if face is None:
            records = list(face_6306(self.site))
            face = [np.nan if row["face_x_m"] is None else row["face_x_m"] for row in records]
        self.face = np.asarray(face, dtype=float)
        if self.face.shape != (len(self.days),) or np.isinf(self.face).any():
            raise ValueError("Expected one valid D−2 face position or an unknown per date")
        self.event_days = np.floor(self.site.times).astype(int)
        self.high = self.site.energy_j >= 10_000
        self.bands = np.searchsorted(BAND_EDGES_J, self.site.energy_j, side="right")
        self.centers = tuple((edges[:-1] + edges[1:]) / 2 for edges in self.site.edges)
        calendar = np.arange(len(self.days))
        past = np.searchsorted(self.site.times, calendar - 9)
        present = np.searchsorted(self.site.times, calendar)
        prefix_high = np.r_[0, np.cumsum(self.high)]
        self.prior_high = prefix_high[present] - prefix_high[past]
        self.prior_all = present - past
        self.cache = {}

    def _cutoff(self, day):
        if day >= self.fit_stop:
            return self.fit_stop
        return max(day.replace(day=1), self.site.dates[0])

    def _axis_background(self, eligible):
        return tuple(
            0.95 * axis_mass(edges, self.site.xyz[eligible, coordinate], width).mean(axis=0)
            + 0.05 * np.diff(edges) / (edges[-1] - edges[0])
            if eligible.any() else np.diff(edges) / (edges[-1] - edges[0])
            for coordinate, (edges, width) in enumerate(zip(self.site.edges, BACKGROUND_WIDTHS, strict=True))
        )

    def _fit_mark(self, eligible):
        days = self.event_days[eligible]
        labels = self.high[eligible]
        baseline = (float(labels.sum()) + 0.5) / (len(labels) + 1.0)
        x_cells, _, z_cells = self.site.voxels[eligible].T
        distances = face_distance(self.centers[0][x_cells], self.face[days])
        heights = self.centers[2][z_cells]
        valid_distances = np.isfinite(distances)
        x_scale = standardizer(distances[valid_distances])
        z_scale = standardizer(heights)
        local_fraction = (self.prior_high[days] + 20.0 * baseline) / (self.prior_all[days] + 20.0)
        history = np.clip(logit(local_fraction) - logit(baseline), -2.0, 2.0)
        design = np.column_stack((np.ones(len(labels)), standardize(distances, x_scale),
                                  standardize(heights, z_scale), history))
        fitting = min(labels.sum(), len(labels) - labels.sum()) >= 5
        coefficients = (fit_binary(design, labels, MARK_RIDGE, baseline)
                        if fitting else np.array([logit(baseline), 0., 0., 0.]))
        return {"fixed_train_fraction": baseline, "coefficient": coefficients.tolist(),
                "distance_active": bool(valid_distances.any()), "distance_scaler": x_scale, "z_scaler": z_scale,
                "training_events": int(len(labels)), "training_cd": int(labels.sum()), "fitted_slopes": bool(fitting)}

    def _frozen(self, cutoff):
        if cutoff not in self.cache:
            eligible = (self.event_days < self.days[cutoff]) & self.site.strict[self.event_days]
            prior = {"AB": self._axis_background(eligible & ~self.high), "CD": self._axis_background(eligible & self.high),
                     "all": self._axis_background(eligible)}
            mark = self._fit_mark(eligible)
            audit = {"training_end_exclusive": cutoff.isoformat(), "training_events": mark["training_events"],
                     "training_cd": mark["training_cd"], "fitted_mark_slopes": mark["fitted_slopes"],
                     "provided_site": self.site.name}
            self.cache[cutoff] = FrozenV3(self.site, PacketLibrary(self.site, prior),
                                          {group: SETTING for group in GROUPS},
                                          np.ones(4), self.bands, mark, self.face, {"lag_days": 2}, audit)
        return self.cache[cutoff]

    def components(self, target, *, local=True):
        """Return the frozen analytic components and audit for one Beijing issue date."""
        day = date.fromisoformat(target) if isinstance(target, str) else target
        index = self.days[day]
        if index < 9:
            raise ValueError("Require at least nine complete catalogue days before issue")
        cutoff = self._cutoff(day)
        if cutoff > day:
            raise ValueError("A prior fit cutoff followed the forecast issue")
        frozen = self._frozen(cutoff)
        forecast = frozen.day(index, ("raw_dynamic", "unweighted"))
        chosen = forecast["raw_dynamic"]
        base = forecast["unweighted"].base
        ids = base.source_indices[1:]
        if np.any((self.site.times[ids] < index - 9) | (self.site.times[ids] >= index)):
            raise ValueError("The local kernel consumed events beyond the legal history")
        if local:
            scales = scales_from_history(self.site.xyz[ids], base.weight[1:], AXIS_WIDTHS, ADAPTATION_EXPONENT)
            chosen = rescale_frozen(chosen, self.site, AXIS_WIDTHS, scales)
        return chosen, {**frozen.input_audit, "target_date": day.isoformat(), "history_events": len(ids),
                        "use_local_bandwidth": local, "face_known": bool(np.isfinite(self.face[index]))}

    def q(self, target, *, local=True, order="ZYX"):
        """Return normalized cell masses on the full 6306 grid, default [Z,Y,X]."""
        if order not in ("XYZ", "ZYX"):
            raise ValueError("Grid order must be XYZ or ZYX")
        model, _ = self.components(target, local=local)
        field = model.density_field()
        mass = float(field.sum(dtype=np.float64))
        if not np.all(np.isfinite(field) & (field > 0)) or not np.isclose(mass, 1.0, rtol=0, atol=2e-6):
            raise ValueError("The statistic prior is not positive normalized XYZ mass")
        field /= mass
        return field if order == "XYZ" else field.transpose(2, 1, 0)


def verify_future_independence(prior, target):
    start = prior.days[date.fromisoformat(target)]
    future = prior.event_days >= start
    if not future.any():
        raise ValueError("The verification date must leave future events to alter")
    changed_energy = prior.site.energy_j.copy()
    changed_energy[future] = np.where(changed_energy[future] >= 10_000, 100.0, 30_000.0)
    changed_xyz = prior.site.xyz.copy()
    changed_xyz[future, 0] = sum(prior.site.edges[0][[0, -1]]) - changed_xyz[future, 0]
    changed_voxels = prior.site.voxels.copy()
    changed_voxels[future, 0] = prior.site.edges[0].size - 2 - changed_voxels[future, 0]
    changed_face = prior.face.copy()
    changed_face[start + 1:] = 0.0
    altered = replace(prior.site, energy_j=changed_energy, xyz=changed_xyz, voxels=changed_voxels)
    altered_prior = EarlyPrior6306(altered, fit_stop=prior.fit_stop, face=changed_face)
    np.testing.assert_array_equal(prior.q(target), altered_prior.q(target))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("dates", nargs="+")
    parser.add_argument("--fit-stop", default=DEFAULT_STOP.isoformat())
    parser.add_argument("--verify-future-independence", action="store_true")
    args = parser.parse_args()
    prior = EarlyPrior6306(fit_stop=args.fit_stop)
    for target in args.dates:
        _, audit = prior.components(target)
        if args.verify_future_independence:
            verify_future_independence(prior, target)
        field = prior.q(target)
        print(json.dumps({**audit, "shape_zyx": field.shape, "probability_sum": field.sum(dtype=np.float64),
                          "unchanged_after_future_label_perturbation": args.verify_future_independence}))


if __name__ == "__main__":
    main()
