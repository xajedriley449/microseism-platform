"""Native-grid inputs for a 1208 energy head over the locked thesis location field."""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import torch

from predict import ArchivedForecast, Fields, MODELS, normalized_mass


VIEWS = ("XY", "XZ", "YZ")
ARM = "XYZ_MS"
FEATURE_NAMES = ("xyz_ms_minus_narrow_route3", "xy_encoder_rms", "xz_encoder_rms", "yz_encoder_rms")


@dataclass(frozen=True)
class Issue1208:
    """One day's [Z, Y, X] anchor and compact separable neural features."""

    date: str
    split: str
    forecast: Fields
    neural_residual: np.ndarray
    view_rms: dict[str, np.ndarray]
    targets_zyx: np.ndarray
    event_ids: tuple[str, ...]
    energy_j: np.ndarray
    mining: np.ndarray

    def fields(self):
        return self.forecast

    def point_features(self, indices_zyx):
        """Gather FEATURE_NAMES at [N, 3] integer indices in ZYX order."""
        indices = np.asarray(indices_zyx)
        if indices.ndim != 2 or indices.shape[1] != 3 or not np.issubdtype(indices.dtype, np.integer):
            raise ValueError("Point indices must be an integer [N, 3] array in ZYX order")
        if (indices < 0).any() or (indices >= self.neural_residual.shape).any():
            raise ValueError("1208 feature indices fall outside the frozen field")
        z, y, x = indices.T
        return np.column_stack((self.neural_residual[z, y, x], self.view_rms["XY"][y, x],
                                self.view_rms["XZ"][z, x], self.view_rms["YZ"][z, y]))


class Energy1208Features:
    """Replay XYZ_MS and the exact protected 1208 calibration without refitting."""

    name = "1208"
    model_id = MODELS[name]
    threshold_j = 10_000
    feature_names = FEATURE_NAMES

    def __init__(self):
        self.archive = ArchivedForecast(self.name)
        self.engine = self.archive.engine
        self.site = self.archive.site
        self.data = self.engine.data
        self.splits = {split: tuple(days) for split, days in self.data.splits.items()}
        self.edges_xyz = tuple(np.asarray(self.data.edges[axis]) for axis in "XYZ")
        self.shape = tuple(self.data.shape)
        self.strata_z = self.data.geology_z
        self.provenance = dict(self.archive.provenance)
        self.event_index = {event_id: i for i, event_id in enumerate(self.site.event_ids)}
        self.seeds = tuple(seed for seed, _ in self.engine.models[ARM])
        self.view_axes = {"XY": ("Y", "X"), "XZ": ("Z", "X"), "YZ": ("Z", "Y")}

    def _view(self, day):
        inputs = self.engine.inputs
        histories, _, mining, strata = inputs.for_day(ARM, day)
        ensemble = torch.zeros(self.shape, device=self.engine.device, dtype=torch.float32)
        models = self.engine.models[ARM]
        sum_squares = {view: None for view in VIEWS}

        def measure_plane(view):
            def collect(_module, _inputs, output):
                squared = output[0].float().square().mean(dim=0)
                if sum_squares[view] is None:
                    sum_squares[view] = squared
                else:
                    sum_squares[view].add_(squared)
            return collect

        try:
            for _, model in models:
                handles = [model.encoders[view].register_forward_hook(measure_plane(view)) for view in VIEWS]
                try:
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model.log_mass(histories, inputs.geometry, mining=mining, strata=strata)[0].float()
                    ensemble.add_(logits.exp_(), alpha=1.0 / len(models))
                finally:
                    for handle in handles:
                        handle.remove()
        finally:
            # 392 full 5 m input sequences cannot be retained for a streaming energy fit.
            for view in VIEWS:
                inputs.histories.pop((day, view), None)
            inputs.mining.pop(day, None)
            inputs.targets.pop(day, None)
        mass = ensemble.sum(dtype=torch.float64)
        if abs(mass.item() - 1.0) > 4e-6 or ensemble.min().item() <= 0:
            raise ValueError(f"Invalid frozen XYZ_MS field on {day}")
        planes = {view: (values / len(models)).sqrt().cpu().numpy() for view, values in sum_squares.items()}
        return ensemble.log_() - mass.log().float(), planes

    def prepare(self, day):
        """Return one day's frozen field and conditional energy training support.

        The scalar residual is unprotected XYZ_MS log mass minus the narrowed
        Route 3 log mass. Encoder RMS is averaged over channels and seeds before
        broadcasting. Observed targets are included only for fitting and scoring.
        """
        if day not in self.data.days:
            raise ValueError(f"1208 {day} is outside the locked spatial-pilot cohort")
        obs = self.data.days[day]
        position = self.engine.day_index[day]
        issue = date.fromisoformat(day)
        if tuple(date.fromisoformat(value) for value in obs.history_days) != tuple(
            issue - timedelta(days=lag) for lag in range(9, 0, -1)
        ) or any(issue - date.fromisoformat(value) < timedelta(days=2) for value in obs.advance_days):
            raise ValueError(f"1208 input crosses the issue-time boundary on {day}")
        route = self.engine.frozen
        history = route.library.history_indices(position)
        times = route.site.times[history]
        if np.any(times < position - 9) or np.any(times >= position):
            raise ValueError(f"1208 Route 3 input crosses the issue-time boundary on {day}")

        view_log, planes = self._view(day)
        reference_xyz = route.components(position, "raw_dynamic").density_field()
        narrower_xyz = self.archive.protect.narrow(self.engine, position).density_field()
        original_log, narrow_log = [
            self.archive.protect.probabilities(torch.as_tensor(
                np.ascontiguousarray(field.transpose(2, 1, 0)), device=self.engine.device).log_())
            for field in (reference_xyz, narrower_xyz)
        ]
        candidate = self.archive.protect.probabilities(torch.lerp(narrow_log, view_log, self.archive.protect.ALPHA))
        constrained = self.archive.protect.protect(original_log, candidate).double()
        protected = (constrained - torch.logsumexp(constrained.flatten(), dim=0)).exp().cpu().numpy()
        reference = original_log.double().exp().cpu().numpy()

        event_ids = tuple(obs.cd_event_ids)
        ids = np.asarray([self.event_index[event_id] for event_id in event_ids], dtype=np.intp)
        site = self.site
        target_zyx = np.asarray(obs.cd_zyx, dtype=np.intp)
        if len(ids) != obs.n_cd or not np.array_equal(site.voxels[ids, ::-1], target_zyx) or not np.array_equal(
            self.archive.event_sources[ids], obs.cd_source_rows
        ) or not np.array_equal(np.sort(ids), np.flatnonzero((site.times >= position) & (site.times < position + 1) &
                                                            (site.energy_j >= self.threshold_j))):
            raise ValueError(f"1208 target identity does not match the frozen XYZ grid on {day}")

        return Issue1208(
            day, obs.split, Fields(normalized_mass(protected), normalized_mass(reference)),
            (view_log - narrow_log).cpu().numpy(), planes,
            target_zyx, event_ids, site.energy_j[ids], self.data.mining(day),
        )
