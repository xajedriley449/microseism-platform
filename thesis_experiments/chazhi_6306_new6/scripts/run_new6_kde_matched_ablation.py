"""Choose a causal 3D historical KDE on validation and compare it with frozen T."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spatial_metric_repair import (  # noqa: E402
    VIEWS,
    domain_axes,
    event_index,
    event_point,
    marginal,
    measures,
    point_to_selected_regions,
    view_edges,
)

TASK = "new6_kde_matched_ablation_v1"
OUT = ROOT / "results" / TASK
NEW4 = ROOT.parent / "chazhi_6306_new4"
DOMAIN = ROOT / "config/domain.json"
EVENTS = ROOT / "data/source/events_local.csv"
FROZEN_MANIFEST = ROOT / "imported_results/triview_joint_field_v1/fields_manifest.csv"
ALIGNED = ROOT / "results/new6_spatial_aligned_final_v1"
CANONICAL = ALIGNED / "canonical_event_keys.csv"
REFERENCE_T = ALIGNED / "evaluation_actual_baselines.csv"
BUDGETS = (0.05, 0.10)
BACKGROUND = 1e-4
LOOKBACK = 9
SEEDS = {42, 43, 44}
EXPECTED = {"validation": (29, 36), "evaluation": (107, 139)}
BOOTSTRAP_SEED = 20261120
RESAMPLES = 2000


@dataclass(frozen=True, order=True)
class Candidate:
    source: str
    sigma_xy_m: int
    sigma_z_m: int

    @property
    def method(self):
        return f"KDE_{self.source}"


CANDIDATES = tuple(
    Candidate(source, xy, z)
    for source in ("AB", "CD")
    for xy in (20, 40, 80, 160)
    for z in (5, 10, 20, 40, 80)
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def cell_indices(coords, axes_zyx):
    indices = []
    for coordinate, edges in zip(coords, axes_zyx, strict=True):
        if not edges[0] <= coordinate <= edges[-1]:
            return None
        index = int(np.searchsorted(edges, coordinate, side="right") - 1)
        indices.append(min(index, len(edges) - 2))
    return tuple(indices)


def catalog_by_date(axes_zyx):
    by_date = defaultdict(list)
    for row in read_csv(EVENTS):
        coords = tuple(float(row[k]) for k in ("z_m", "local_y_m", "local_x_m"))
        indices = cell_indices(coords, axes_zyx)
        if indices is None:
            continue
        source = "AB" if int(row["energy_band"]) < 2 else "CD"
        by_date[(np.datetime64(row["timestamp"][:10]), source)].append(coords)
    return by_date


def target_events(split, axes_zyx):
    events = defaultdict(list)
    keys = set()
    for row in read_csv(CANONICAL):
        if row["split"] != split:
            continue
        key = (row["source_row"], row["event_id"])
        assert key not in keys and int(row["energy_band"]) in (2, 3)
        keys.add(key)
        row["local_x_m"], row["local_y_m"] = row["x_m"], row["y_m"]
        coords = event_point(row, "XYZ")
        assert cell_indices(coords, axes_zyx) == event_index(row, "XYZ")
        events[row["date"]].append(row)
    assert (len(events), len(keys)) == EXPECTED[split]
    return events


def history(day, source, catalog):
    target = np.datetime64(day)
    points = [
        point
        for offset in range(1, LOOKBACK + 1)
        for point in catalog.get((target - np.timedelta64(offset, "D"), source), ())
    ]
    return np.asarray(points, dtype=np.float64).reshape((-1, 3))


def kernel_axes(points, axes, candidate):
    widths = (candidate.sigma_z_m, candidate.sigma_xy_m, candidate.sigma_xy_m)
    axis_masses = []
    for axis, (edges, width) in enumerate(zip(axes, widths, strict=True)):
        scaled = (edges[None, :] - points[:, axis, None]) / width
        lo, hi = scaled[:, :-1], scaled[:, 1:]
        # Use the Gaussian survival function in its right tail to avoid cancellation.
        masses = np.where(lo > 0, ndtr(-lo) - ndtr(-hi), ndtr(hi) - ndtr(lo))
        axis_masses.append(masses)
    return tuple(axis_masses)


def kernel_total(masses):
    return float(np.prod([axis.sum(axis=1) for axis in masses], axis=0).sum())


def cell_mass_at_events(masses, indices, volume):
    volume_total = volume.sum()
    measure = volume[tuple(indices.T)]
    if not len(masses[0]):
        return measure / volume_total
    mass_at_targets = np.prod([axis[:, indices[:, d]] for d, axis in enumerate(masses)], axis=0)
    return (1.0 - BACKGROUND) * mass_at_targets.sum(axis=0) / kernel_total(masses) + BACKGROUND * measure / volume_total


def dense_mass(masses, volume):
    if not len(masses[0]):
        return volume / volume.sum()
    z, y, x = masses
    by_z = np.zeros((len(volume), volume.shape[1] * volume.shape[2]))
    for begin in range(0, len(z), 64):
        chunk = slice(begin, begin + 64)
        xy = (y[chunk, :, None] * x[chunk, None, :]).reshape(len(z[chunk]), -1)
        by_z += z[chunk].T @ xy
    return (1.0 - BACKGROUND) * by_z.reshape(volume.shape) / kernel_total(masses) + BACKGROUND * volume / volume.sum()


def select_candidates(events, catalog, axes, volume):
    event_count = EXPECTED["validation"][1]
    scores = {candidate: 0.0 for candidate in CANDIDATES}
    empty = defaultdict(int)
    for day, targets in sorted(events.items()):
        assert all(row["split"] == "validation" for row in targets)
        indices = np.asarray([event_index(row, "XYZ") for row in targets])
        historical = {source: history(day, source, catalog) for source in ("AB", "CD")}
        for source, points in historical.items():
            empty[source] += int(not len(points))
        for candidate in CANDIDATES:
            masses = kernel_axes(historical[candidate.source], axes, candidate)
            predicted = cell_mass_at_events(masses, indices, volume)
            scores[candidate] -= float(np.log(predicted / volume[tuple(indices.T)]).sum())
    ordered = sorted(CANDIDATES, key=lambda candidate: (scores[candidate], candidate))
    winners = {source: next(c for c in ordered if c.source == source) for source in ("AB", "CD")}
    assert ordered[0] in winners.values() and len(scores) == len(CANDIDATES)
    rows = [
        {
            **asdict(candidate),
            "validation_events": event_count,
            "validation_event_days": len(events),
            "uniform_fallback_days": empty[candidate.source],
            "XYZ_density_nll": scores[candidate] / event_count,
            "selected_for_source": candidate == winners[candidate.source],
            "selected_global": candidate == ordered[0],
        }
        for candidate in ordered
    ]
    assert sum(row["selected_global"] for row in rows) == 1
    assert all(np.isfinite(row["XYZ_density_nll"]) for row in rows)
    write_csv(OUT / "validation_candidates.csv", rows)
    winners_json = {source: asdict(candidate) for source, candidate in winners.items()}
    write_json(OUT / "selection.json", {
        "selection_split": "validation",
        "validation_event_count": event_count,
        "criterion": "Minimum event-weighted XYZ density NLL; ties by source, sigma_xy, sigma_z",
        "selected_by_source": winners_json,
        "selected_global": asdict(ordered[0]),
        "selected_global_method": ordered[0].method,
        "evaluation_scores_used_for_selection": False,
    })
    return winners, ordered[0]


def load_t_manifests():
    groups = defaultdict(list)
    for row in read_csv(FROZEN_MANIFEST):
        if row["arm"] == "T":
            groups[(row["split"], row["date"])].append(row)
    assert len(groups) == sum(days for days, _ in EXPECTED.values())
    assert all(len(rows) == len(SEEDS) and {int(row["seed"]) for row in rows} == SEEDS for rows in groups.values())
    return groups


def frozen_t(rows, shape):
    total = np.zeros(shape, dtype=np.float64)
    # Preserve the source manifest's summation order from the aligned T evaluation.
    for row in rows:
        path = NEW4 / row["path"]
        contents = path.read_bytes()
        assert hashlib.sha256(contents).hexdigest() == row["sha256"], path
        with np.load(io.BytesIO(contents)) as archive:
            field = archive["probability"]
            assert field.shape == shape
            total += field
    total /= len(rows)
    return total / total.sum()


def evaluate_field(field, events, method, axes_xyz, measures_by_view):
    assert np.isfinite(field).all() and float(field.min()) >= 0
    assert abs(float(field.sum()) - 1.0) < 1e-10
    detailed = []
    for view in VIEWS:
        projected = marginal(field, view)
        measure = measures_by_view[view]
        density = projected / measure
        # The single stable sort serves both budgets and uses the same tie break as the frozen evaluation.
        order = np.lexsort((np.arange(density.size), -density.ravel()))
        cumulative = np.cumsum(measure.ravel()[order])
        edges = view_edges(view, *axes_xyz)
        for budget in BUDGETS:
            target_measure = budget * measure.sum()
            selected = np.searchsorted(cumulative, target_measure, side="left") + 1
            assert cumulative[selected - 1] >= target_measure
            assert selected == 1 or cumulative[selected - 2] < target_measure
            mask = np.zeros(density.size, dtype=bool)
            mask[order[:selected]] = True
            mask = mask.reshape(density.shape)
            for row in events:
                index = event_index(row, view)
                hit = bool(mask[index])
                dist = 0.0 if hit else point_to_selected_regions(event_point(row, view), mask, edges)
                assert np.isfinite(dist)
                detailed.append({
                    "split": row["split"], "date": row["date"], "source_row": row["source_row"],
                    "event_id": row["event_id"], "energy_band": int(row["energy_band"]),
                    "method": method, "view": view, "budget": budget,
                    "density_nll": -float(np.log(max(density[index], 1e-300))),
                    "hit": int(hit), "distance_m": dist,
                })
    return detailed


def evaluate_split(split, events, catalog, winners, frozen, axes_xyz, measures_by_view):
    axes_zyx = tuple(reversed(axes_xyz))
    volume = measures_by_view["XYZ"]
    assert {day for group_split, day in frozen if group_split == split} == set(events)
    rows = []
    history_sizes = []
    max_sparse_dense_error = 0.0
    for day_number, (day, targets) in enumerate(sorted(events.items()), start=1):
        field = frozen_t(frozen[(split, day)], volume.shape)
        rows.extend(evaluate_field(field, targets, "T", axes_xyz, measures_by_view))
        indices = np.asarray([event_index(row, "XYZ") for row in targets])
        for source, candidate in winners.items():
            points = history(day, source, catalog)
            masses = kernel_axes(points, axes_zyx, candidate)
            q = dense_mass(masses, volume)
            sparse_cells = cell_mass_at_events(masses, indices, volume)
            error = float(np.max(np.abs(q[tuple(indices.T)] - sparse_cells)))
            assert error < 1e-12
            max_sparse_dense_error = max(max_sparse_dense_error, error)
            rows.extend(evaluate_field(q, targets, candidate.method, axes_xyz, measures_by_view))
            history_sizes.append({
                "split": split, "date": day, "source": source, "history_events": len(points),
                "uniform_fallback": not len(points),
            })
        if day_number == 1 or day_number % 10 == 0 or day_number == len(events):
            print(f"{split}: {day_number}/{len(events)} event days evaluated", flush=True)
    expected_rows = EXPECTED[split][1] * (1 + len(winners)) * len(VIEWS) * len(BUDGETS)
    assert len(rows) == expected_rows
    assert len({(r["source_row"], r["event_id"], r["method"], r["view"], r["budget"]) for r in rows}) == len(rows)
    return rows, history_sizes, max_sparse_dense_error


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        prefix = (row["split"], row["method"], row["view"], row["budget"])
        groups[(*prefix, "CD")].append(row)
        groups[(*prefix, "C" if row["energy_band"] == 2 else "D")].append(row)
    return [
        {
            "split": split, "method": method, "view": view, "budget": budget, "subset": subset,
            "events": len(group), "hits": sum(r["hit"] for r in group),
            "density_nll": float(np.mean([r["density_nll"] for r in group])),
            "coverage": float(np.mean([r["hit"] for r in group])),
            "mean_distance_m": float(np.mean([r["distance_m"] for r in group])),
        }
        for (split, method, view, budget, subset), group in sorted(groups.items())
    ]


def verify_frozen_reference(summary):
    references = {(r["view"], float(r["budget"])): r for r in read_csv(REFERENCE_T) if r["method"] == "T"}
    maximums = {k: 0.0 for k in ("density_nll", "coverage", "mean_distance_m")}
    for row in summary:
        if (row["split"], row["method"], row["subset"]) != ("evaluation", "T", "CD"):
            continue
        expected = references.pop((row["view"], row["budget"]))
        assert int(expected["events"]) == row["events"]
        for metric in maximums:
            reference_key = "mean_region_distance_m" if metric == "mean_distance_m" else metric
            error = abs(row[metric] - float(expected[reference_key]))
            maximums[metric] = max(maximums[metric], error)
    assert not references and max(maximums.values()) < 1e-9
    return maximums


def paired_rows_and_intervals(rows):
    keys = ("split", "date", "source_row", "event_id", "view", "budget")
    t_lookup = {tuple(r[k] for k in keys): r for r in rows if r["method"] == "T"}
    pairs = []
    groups = defaultdict(list)
    for row in rows:
        if row["method"] == "T":
            continue
        key = tuple(row[k] for k in keys)
        t = t_lookup[key]
        assert t["energy_band"] == row["energy_band"]
        pair = {
            **dict(zip(keys, key, strict=True)), "energy_band": row["energy_band"], "baseline": row["method"],
            "T_minus_KDE_density_nll": t["density_nll"] - row["density_nll"],
            "T_minus_KDE_hit": t["hit"] - row["hit"],
            "T_minus_KDE_distance_m": t["distance_m"] - row["distance_m"],
        }
        pairs.append(pair)
        groups[(row["split"], row["method"], row["view"], row["budget"])].append(pair)
    intervals = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = {}
    for split, bounds in {"validation": ("2022-01", "2023-01"), "evaluation": ("2023-01", "2024-02")}.items():
        months = [str(d) for d in np.arange(*map(np.datetime64, bounds), np.timedelta64(1, "M"))]
        draws[split] = months, rng.integers(len(months), size=(RESAMPLES, len(months)))
    for (split, method, view, budget), group in sorted(groups.items()):
        months, sample = draws[split]
        month_index = {month: i for i, month in enumerate(months)}
        labels = np.asarray([month_index[row["date"][:7]] for row in group])
        counts = np.bincount(labels, minlength=len(months))[sample].sum(axis=1)
        valid = counts > 0
        for metric in ("T_minus_KDE_density_nll", "T_minus_KDE_hit", "T_minus_KDE_distance_m"):
            differences = np.asarray([row[metric] for row in group])
            totals = np.bincount(labels, weights=differences, minlength=len(months))
            values = totals[sample].sum(axis=1)[valid] / counts[valid]
            lo, hi = np.quantile(values, [0.025, 0.975])
            intervals.append({
                "split": split, "baseline": method, "view": view, "budget": budget,
                "events": len(group), "metric": metric, "mean_difference": float(differences.mean()),
                "q025": float(lo), "q975": float(hi), "calendar_months": len(months),
                "bootstrap_draws": RESAMPLES, "valid_draws": int(valid.sum()),
            })
    return pairs, intervals


def write_summary(summary, selected, intervals):
    result = {
        (r["method"], r["view"], r["budget"]): r
        for r in summary if r["split"] == "evaluation" and r["subset"] == "CD"
    }
    method = selected.method
    lines = [
        "# 冻结 T 与同口径三维历史 KDE", "",
        f"验证期冻结的主 KDE 为 {selected.source} 历史，XY 带宽 {selected.sigma_xy_m} m，Z 带宽 {selected.sigma_z_m} m。",
        "以下均为连续坐标重建索引后的 139 个评价期 C+D 事件。T 先集成三个种子的概率场再评分。", "",
        "| 视图 | 预算 | 密度 NLL（T / KDE） | 命中数（T / KDE） | 全事件平均距离 m（T / KDE） |",
        "|---|---:|---:|---:|---:|",
    ]
    for view in VIEWS:
        for budget in BUDGETS:
            t, kde = (result[m, view, budget] for m in ("T", method))
            lines.append(
                f"| {view} | {budget:.0%} | {t['density_nll']:.6f} / {kde['density_nll']:.6f} | "
                f"{t['hits']} / {kde['hits']} | {t['mean_distance_m']:.3f} / {kde['mean_distance_m']:.3f} |"
            )
    xyz = next(r for r in intervals if (r["split"], r["baseline"], r["view"], r["budget"], r["metric"]) == (
        "evaluation", method, "XYZ", 0.05, "T_minus_KDE_density_nll",
    ))
    lines.extend([
        "", f"XYZ 密度 NLL 的 T−KDE 平均差为 {xyz['mean_difference']:+.6f}，"
        f"配对月块 95% 区间为 [{xyz['q025']:+.6f}, {xyz['q975']:+.6f}]。",
        "", "KDE 使用目标日前 9 个自然日的目录事件、各轴高斯 CDF 的真实单元积分和统一域内归一。"
        "无同组历史事件时使用均匀体积场。比较适用于已用于研究探索的历史评价期。",
    ])
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    axes_xyz = domain_axes(DOMAIN)
    axes_zyx = tuple(reversed(axes_xyz))
    measures_by_view = measures(*axes_xyz)
    protected = (DOMAIN, EVENTS, CANONICAL, FROZEN_MANIFEST, REFERENCE_T)
    pre_hashes = {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    write_json(OUT / "protocol.json", {
        "task": TASK,
        "validation": {"event_days": 29, "CD_events": 36, "start": "2022-01-01", "end": "2022-12-31"},
        "evaluation": {"event_days": 107, "CD_events": 139, "start": "2023-01-01", "end": "2024-01-18"},
        "coordinates": "source continuous XYZ rebinned on the exact canonical edges; ZYX arrays",
        "grid_shape_zyx": list(measures_by_view["XYZ"].shape),
        "last_z_width_m": float(np.diff(axes_zyx[0])[-1]),
        "causality": "D-9 through D-1 inclusive, complete in-domain catalog, coincident events each count",
        "source_groups": {"AB": "energy_band 0 or 1", "CD": "energy_band 2 or 3"},
        "kernel": "equal-weight anisotropic Gaussian mixture integrated by CDF, normalized jointly on the rectangular study domain",
        "volume_background_weight": BACKGROUND,
        "fallback_if_empty": "uniform physical volume",
        "candidates": [asdict(c) for c in CANDIDATES],
        "selection": "validation event-weighted XYZ density NLL; choose source-specific winners and overall winner before evaluation",
        "frozen_reference": "arithmetic mean of T seed 42/43/44 probability masses, then normalize",
        "views": VIEWS, "budgets": BUDGETS,
        "bootstrap": {"blocks": "all calendar months including empty months", "draws": RESAMPLES, "seed": BOOTSTRAP_SEED},
        "source_sha256": pre_hashes,
        "training_runs": 0,
        "prior_evaluation_use": "historical exploratory evaluation",
    })
    catalog = catalog_by_date(axes_zyx)
    validation = target_events("validation", axes_zyx)
    winners, selected = select_candidates(validation, catalog, axes_zyx, measures_by_view["XYZ"])
    selection_hash = sha256(OUT / "selection.json")
    print(f"Frozen validation selection: {winners}; primary {selected}", flush=True)
    manifests = load_t_manifests()
    evaluation = target_events("evaluation", axes_zyx)
    val_rows, val_sizes, val_error = evaluate_split("validation", validation, catalog, winners, manifests, axes_xyz, measures_by_view)
    eval_rows, eval_sizes, eval_error = evaluate_split("evaluation", evaluation, catalog, winners, manifests, axes_xyz, measures_by_view)
    rows = val_rows + eval_rows
    summary = summarize(rows)
    frozen_check = verify_frozen_reference(summary)
    pairs, intervals = paired_rows_and_intervals(rows)
    assert selection_hash == sha256(OUT / "selection.json")
    assert pre_hashes == {str(p.relative_to(ROOT)): sha256(p) for p in protected}
    write_csv(OUT / "event_metrics.csv", rows)
    write_csv(OUT / "summary_metrics.csv", summary)
    write_csv(OUT / "history_support.csv", val_sizes + eval_sizes)
    write_csv(OUT / "paired_event_differences.csv", pairs)
    write_csv(OUT / "monthly_bootstrap.csv", intervals)
    write_summary(summary, selected, intervals)
    write_json(OUT / "completion.json", {
        "task": TASK,
        "status": "completed_and_verified",
        "training_runs": 0,
        "validation_candidates": len(CANDIDATES),
        "validation_CD_events": len({(r["source_row"], r["event_id"]) for r in val_rows}),
        "evaluation_CD_events": len({(r["source_row"], r["event_id"]) for r in eval_rows}),
        "raw_event_metric_rows": len(rows),
        "paired_event_rows": len(pairs),
        "all_frozen_T_fields_passed_manifest_sha256": True,
        "frozen_T_reference_metric_max_abs_differences": frozen_check,
        "sparse_dense_candidate_max_abs_difference": max(val_error, eval_error),
        "selection_sha256": selection_hash,
        "source_files_unchanged": True,
    })
    checksums = [f"{sha256(p)}  {p.name}\n" for p in sorted(OUT.glob("*")) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (OUT / "SHA256SUMS.txt").write_text("".join(checksums), encoding="utf-8")
    print(f"Complete and verified: {OUT}", flush=True)


if __name__ == "__main__":
    main()
