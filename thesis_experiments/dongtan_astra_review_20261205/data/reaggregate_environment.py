"""Recompute Chapter 3 engineering summaries from the matched event files."""
from pathlib import Path
import json

import pandas as pd
from shapely.geometry import shape

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ENV = BASE / "dongtan_environment_extension_20261205"
DEEP = BASE / "dongtan_deep_experiments_20261205"

SOURCES = [
    ("strict_environment", ENV / "ablation/results/event_scores.csv", "split", "evaluation", "nll", "hit_1pct", "hit_5pct"),
    ("production_fields", DEEP / "daily/production/event_scores.csv", "split", "evaluation", "nll", "hit_1pct", "hit_5pct"),
    ("static_dynamic_layer", DEEP / "vertical/results/event_scores.csv", "split", "evaluation", "nll_xyz", "hit_xyz_1pct", "hit_xyz_5pct"),
    ("gnss_space", ENV / "gnss/results_convgru/event_scores.csv", "split", "evaluation", "xyz_density_nll", "hit_1pct", "hit_5pct"),
    ("archive_goaf", DEEP / "local_geology/goaf_results/event_scores.csv", "cohort", "archive_later", "xyz_nll", "hit_1pct", "hit_5pct"),
    ("soft_local_roof", DEEP / "local_geology/soft_roof_results/event_scores.csv", "split", "evaluation", "xyz_nll", "hit_1pct", "hit_5pct"),
]


def main():
    summaries = []
    for source, path, cohort_col, cohort, nll, hit1, hit5 in SOURCES:
        cat = pd.read_csv(path)
        cat = cat.loc[cat[cohort_col].eq(cohort)].copy()
        if "group" in cat.columns:
            cat = cat.loc[cat.group.eq("C+D")]
        if "event_id" not in cat:
            cat = cat.rename(columns={"id": "event_id"})
        assert cat[["event_id", "model"]].value_counts().max() == 1
        expected = set(cat.event_id)
        for _, group in cat.groupby("model"):
            assert set(group.event_id) == expected
        subset = cat.groupby("model").agg(
            events=("event_id", "size"), nll=(nll, "mean"), hit_1pct=(hit1, "sum"), hit_5pct=(hit5, "sum")
        ).reset_index()
        subset.insert(0, "source", source)
        summaries.append(subset)
    scores = pd.concat(summaries, ignore_index=True)
    scores.to_csv(HERE / "environment_evidence_reaggregation.csv", index=False)
    print(scores.to_string(index=False))

    archive = json.loads((DEEP / "local_geology/goaf_results/source_geometry.json").read_text(encoding="utf8"))
    polygons = [value for value in archive.values() if isinstance(value, dict) and value.get("type") == "Polygon"]
    if len(polygons) == 2:
        a, b = [shape(value) for value in polygons]
        iou = a.intersection(b).area / a.union(b).area
        assert abs(iou - archive["relative_iou_with_2024_drawn_polygon"]) < 1e-9
        print("Neighboring goaf polygon IoU", iou)


if __name__ == "__main__":
    main()

