"""Assemble the selected training runs, retaining distinct checkpoint provenance."""

from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCES = (
    ("6306/evaluation_events.csv", {"trained_triview_residual": "triview_residual_6306_e5"}),
    ("6306/extended/evaluation_events.csv", {"trained_triview_residual": "triview_residual_6306_e20"}),
    ("1208/evaluation_forecasts.csv", {"route3_learned0.01_scale1.0": "triview_residual_1208"}),
    ("1208/independent_xyz_forecasts.csv", {"raw_xyz_learned0.01_scale1.0": "triview_raw_xyz_1208"}),
)
FIELDS = ["site", "cohort", "method", "date", "event_id", "source_row", "ix", "iy", "iz",
          "voxel_volume_m3", "mass_nll", "hit_1", "hit_2p5"]


def main():
    assembled = []
    for path, mapping in SOURCES:
        frame = pd.read_csv(HERE / path, dtype={"site": str})
        selected = frame[frame.method.isin(mapping)].copy()
        if selected.empty or set(selected.method) != set(mapping):
            raise ValueError(f"No selected forecast in {path}")
        selected["method"] = selected.method.map(mapping)
        assembled.append(selected[FIELDS])
    for site in ("6306", "1208"):
        path = HERE / "independent" / site / "evaluation_events.csv"
        if path.is_file():
            assembled.append(pd.read_csv(path, dtype={"site": str})[FIELDS])
    # The previous validation-locked geometric pool is a separate, frozen diagnostic.
    previous = pd.read_csv(HERE.parent / "optimization/1208/evaluation_forecasts.csv")
    previous = previous[(previous.split == "evaluation") & (previous.method == "geometric_0.25")].copy()
    archive = pd.read_csv(HERE.parent / "results/event_forecasts.csv", dtype={"site": str})
    truth = archive[(archive.site == "1208") & (archive.cohort == "common") & (archive.method == "route3")]
    geometry = ["site", "cohort", "date", "event_id", "source_row", "ix", "iy", "iz", "voxel_volume_m3"]
    old = truth[geometry].merge(previous, on=["date", "event_id"], validate="one_to_one")
    if len(previous) != 105 or len(old) != len(previous):
        raise ValueError("Archived frozen pool times or event identities changed")
    old["method"] = "previous_geometric_1208"
    assembled.append(old[FIELDS])
    pd.concat(assembled, ignore_index=True).to_csv(HERE / "selected_spatial.csv", index=False)


if __name__ == "__main__":
    main()
