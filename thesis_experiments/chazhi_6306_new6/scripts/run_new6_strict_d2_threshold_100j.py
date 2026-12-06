"""Rebuild all D−2 history at the mine's 100 J cut and refit the matched spatial models."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import run_new6_strict_d2_spatial as spatial
from run_new6_kde_matched_ablation import cell_indices
from vertical_projection_baseline import domain_edges


OUT = spatial.ROOT / "results" / "strict_d2_history_100j_v1"
REFERENCE = spatial.OUT
MIN_ENERGY_J = 100.0
VIEW_AXES = {"xy": (1, 2), "xz": (0, 2), "yz": (0, 1)}


def rows_with_indices(rows, edges_zyx):
    for row in rows:
        point = tuple(float(row[field]) for field in ("z_m", "local_y_m", "local_x_m"))
        cell = cell_indices(point, edges_zyx)
        if cell is not None:
            yield row, point, cell


def without_weak_counts(data, weak, dimensions):
    days = {str(day): i for i, day in enumerate(data.days)}
    original = data.counts
    filtered = original.copy()
    for row, _, cell in weak:
        pixel = (days[row["timestamp"][:10]], 0, *(cell[i] for i in dimensions))
        assert filtered[pixel] > 0, (row["event_id"], pixel)
        filtered[pixel] -= 1
    assert (original[:, 1:] == filtered[:, 1:]).all()
    assert int(original[:, 0].sum(dtype=np.int64) - filtered[:, 0].sum(dtype=np.int64)) == len(weak)
    return replace(data, counts=filtered)


def filtered_catalogue(rows, edges_zyx):
    catalogue = defaultdict(list)
    for row, point, _ in rows_with_indices(rows, edges_zyx):
        energy = float(row["energy_j"])
        if energy >= MIN_ENERGY_J:
            band = "AB" if energy < 10000 else "CD"
            assert (int(row["energy_band"]) < 2) == (band == "AB")
            catalogue[np.datetime64(row["timestamp"][:10]), band].append(point)
    assert sum(map(len, catalogue.values())) == 13225
    return catalogue


def paired_cutoff_comparison():
    old = spatial.read_csv(REFERENCE / "event_scores.csv")
    new = spatial.read_csv(OUT / "event_scores.csv")
    def event_index(items):
        return {(r["split"], r["event_id"], r["model"]): r for r in items}

    old_index, new_index = event_index(old), event_index(new)
    assert len(old_index) == len(old) == len(new) == len(new_index)
    assert old_index.keys() == new_index.keys()
    comparisons = []
    for (split, event_id, model), row in sorted(new_index.items()):
        previous = old_index[split, event_id, model]
        assert all(row[field] == previous[field] for field in ("date", "band", "source_row"))
        nll_old, nll_new = (float(r["xyz_density_nll"]) for r in (previous, row))
        comparisons.append({
            "split": split, "date": row["date"], "event_id": event_id, "band": int(row["band"]),
            "model": model, "old_xyz_nll": nll_old, "cut_xyz_nll": nll_new, "delta_xyz_nll": nll_new - nll_old,
            "old_hit_1pct": int(previous["hit_1pct"]), "cut_hit_1pct": int(row["hit_1pct"]),
            "old_hit_5pct": int(previous["hit_5pct"]), "cut_hit_5pct": int(row["hit_5pct"]),
        })
    spatial.atomic_csv(OUT / "paired_cutoff_events.csv", comparisons)
    groups = defaultdict(list)
    for row in comparisons:
        for band in ("C+D", "D" if row["band"] == 3 else "C"):
            groups[row["split"], row["model"], band].append(row)
    summary = []
    for (split, model, band), values in sorted(groups.items()):
        by_month = defaultdict(list)
        for row in values:
            by_month[row["date"][:7]].append(row["delta_xyz_nll"])
        blocks = list(by_month.values())
        sizes = np.asarray([len(block) for block in blocks])
        sums = np.asarray([sum(block) for block in blocks])
        draw = np.random.default_rng(20261204).integers(len(blocks), size=(3000, len(blocks)))
        sampled = sums[draw].sum(1) / sizes[draw].sum(1)
        fields = ["old_hit_1pct", "cut_hit_1pct", "old_hit_5pct", "cut_hit_5pct"]
        summary.append({
            "split": split, "model": model, "energy_group": band, "events": len(values),
            "old_xyz_nll": float(np.mean([r["old_xyz_nll"] for r in values])),
            "cut_xyz_nll": float(np.mean([r["cut_xyz_nll"] for r in values])),
            "delta_xyz_nll": float(sums.sum() / sizes.sum()),
            "q025": float(np.quantile(sampled, 0.025)), "q975": float(np.quantile(sampled, 0.975)),
            **{field: sum(r[field] for r in values) for field in fields},
        })
    spatial.atomic_csv(OUT / "paired_cutoff_summary.csv", summary)


def main():
    catalogue_rows = spatial.read_csv(spatial.EVENTS)
    _, *edges = domain_edges()
    weak = list(rows_with_indices([
        row for row in catalogue_rows if 0 < float(row["energy_j"]) < MIN_ENERGY_J
    ], edges[::-1]))
    assert len(weak) == 107 and len({row["event_id"] for row, _, _ in weak}) == 107
    assert all(int(row["energy_band"]) == 0 for row, _, _ in weak)
    original_xy = spatial.load_history_data
    original_vertical = spatial.load_projection_data
    original_context = spatial.make_context

    def load_xy():
        return without_weak_counts(original_xy(), weak, VIEW_AXES["xy"])

    def load_vertical(view):
        return without_weak_counts(original_vertical(view), weak, VIEW_AXES[view.lower()])

    def context():
        data, metadata = original_context()
        metadata["history_cut"] = {
            "minimum_energy_j_inclusive": MIN_ENERGY_J,
            "removed_in_domain_events": len(weak),
            "removed_event_dates": len({row["timestamp"][:10] for row, _, _ in weak}),
            "targets_unchanged": True,
            "threshold_entry_sha256": spatial.sha(Path(__file__)),
            "unfiltered_reference_protocol_sha256": spatial.sha(REFERENCE / "protocol.json"),
        }
        # Persist the runtime tuple fields in the same representation as the JSON receipt.
        return data, json.loads(json.dumps(metadata, allow_nan=False))

    def kde(axes_zyx):
        return filtered_catalogue(catalogue_rows, axes_zyx)

    with ExitStack() as stack:
        for field, value in {
            "OUT": OUT, "load_history_data": load_xy, "load_projection_data": load_vertical,
            "make_context": context, "catalog_by_date": kde,
        }.items():
            stack.enter_context(patch.object(spatial, field, value))
        spatial.main()
    if (OUT / "event_scores.csv").is_file():
        paired_cutoff_comparison()


if __name__ == "__main__":
    main()
