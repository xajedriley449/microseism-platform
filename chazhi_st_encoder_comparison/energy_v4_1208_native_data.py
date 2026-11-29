"""Read-only 1208 native-grid supplement to the v4 energy comparison."""

from __future__ import annotations

from collections import Counter

import numpy as np

from energy_v4_data import EnergyProjections
from external_1208_data import coarse_geology, load_external
from replay_v3_data import prior, replay_1208
from triview_joint_field import GridGeometry


def load_1208_native_study():
    """Keep the frozen 1208 cohort and input cutoffs on the original 5 m grid."""
    study = replay_1208()
    data, _, cohort = load_external()
    if cohort != study.dates:
        raise ValueError("The original 1208 cohort differs from the v4 day lists")
    geometry = GridGeometry(*(data.edges[axis] for axis in "XYZ"))
    if geometry.shape != (149, 149, 693):
        raise ValueError(f"Unexpected native 1208 grid {geometry.shape}")

    edges = (geometry.x_edges, geometry.y_edges, geometry.z_edges)
    native = {}
    for day, events in data.catalog_days.items():
        from_coordinates = [np.minimum(np.searchsorted(axis, events.xyz_m[:, i], side="right") - 1, len(axis) - 2)
                            for i, axis in enumerate(edges)]
        cells = np.column_stack(from_coordinates[::-1])
        if not np.array_equal(cells, events.zyx):
            raise ValueError(f"Native event index disagrees with source coordinates on {day}")
        native[day] = cells, events.bands.astype(np.intp)

    historical_days = {split: sorted({source for day in dates for source in prior(day, 9, 1)})
                       for split, dates in study.dates.items()}
    projections = EnergyProjections(native, geometry.shape, historical_days["train"])
    counts_by_history = {split: np.bincount(np.concatenate([native[day][1] for day in days]), minlength=4).tolist()
                         for split, days in historical_days.items()}

    def targets(day):
        cells, bands = native[day]
        selected = cells[bands >= 2]
        if not np.array_equal(selected, data.days[day].cd_zyx):
            raise ValueError(f"Native target cells differ from the original queue on {day}")
        return selected

    study.geo = geometry
    study.geology = coarse_geology(data, geometry)
    study.projection = projections.projection
    study.raw_counts = projections.raw
    study.abcd_events = native.__getitem__
    study.events = lambda day: (native[day][0], (native[day][1] >= 2).astype(np.intp))
    study.targets = targets
    study.batch_size = 1
    study.grid_m = 5
    study.normalization = projections.normalization_audit()
    study.audit.update(grid_m=5, grid_shape_zyx=list(geometry.shape),
                       grid_edges_xyz_m={axis: e.tolist() for axis, e in zip("xyz", edges, strict=True)},
                       grid_volume_m3=float(geometry.volume.sum(dtype=np.float64)),
                       source_history_abcd_events=counts_by_history,
                       score_heldout_days=len(study.dates["evaluation"]), eligible_heldout_origins=len(study.issue_dates),
                       eligible_origins_observed_coverage=dict(Counter(row["history_with_catalog_records"]
                                                                      for row in study.eligibility if row["issued"])),
                       energy_normalization=study.normalization,
                       event_history="D-9 through D-1; native integer ABCD counts projected, grouped before log1p",
                       original_grid_limits="Full 1208 descriptive SOS rectangle; K47 vertical registration not independently verified")
    return study
