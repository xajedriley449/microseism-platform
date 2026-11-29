"""Compare recent AB and training-only workface-relative CD probability fields."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import date
from itertools import takewhile
from pathlib import Path
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "chazhi_6306_new6"
OUT = ROOT / "results" / "kde_fusion_v1"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
BUDGETS = (0.01, 0.025, 0.05, 0.10)
RECENT = "KDE_AB"
LONG = "KDE_CD_train_face_Dminus2"
T_LAG = "T_Dminus2_all"
KEYS = ("split", "date", "source_row", "event_id", "budget")


def method_name(weight):
    return {0.0: RECENT, 1.0: LONG}.get(weight, f"KDE_mix_{int(100 * weight):02d}")


def read_reference(kde, path, methods):
    results = {}
    for row in kde.read_csv(path):
        if row["method"] not in methods or row["view"] != "XYZ":
            continue
        for col in ("budget", "realized_budget", "density_nll", "distance_m"):
            row[col] = float(row[col])
        for col in ("energy_band", "hit"):
            row[col] = int(row[col])
        key = (row["method"], *(row[col] for col in KEYS))
        assert key not in results
        results[key] = row
    return results


def events_indices(kde, rows):
    return np.asarray([kde.event_index(row, "XYZ") for row in rows])


def component_inputs(kde, priors, day, catalog, reports, training_points, relative_x):
    short = kde.history(day, "AB", catalog)
    _, report = priors.report_for(date.fromisoformat(day), reports)
    if report is None:
        return short, training_points, None
    chainage = float(report["cumulative_m"])
    shifted = training_points.copy()
    shifted[:, 2] = relative_x + chainage
    return short, shifted, chainage


def choose_weight(kde, priors, validation, catalog, reports, training_points, relative_x, axes, volume, candidates):
    losses = np.zeros(len(WEIGHTS))
    true_count = 0
    for day, rows in sorted(validation.items()):
        inputs = component_inputs(kde, priors, day, catalog, reports, training_points, relative_x)[:2]
        indices = events_indices(kde, rows)
        short, long = [
            kde.cell_mass_at_events(kde.kernel_axes(points, axes, candidate), indices, volume)
            for points, candidate in zip(inputs, candidates, strict=True)
        ]
        density = ((1 - np.asarray(WEIGHTS)[:, None]) * short + np.asarray(WEIGHTS)[:, None] * long)
        losses -= np.log(density / volume[tuple(indices.T)]).sum(axis=1)
        true_count += len(rows)
    assert true_count == 36 and np.isfinite(losses).all()
    return losses / true_count


def score_xyz(field, rows, method, axes, measurements, score_field):
    assert np.isfinite(field).all() and field.min() >= 0 and abs(float(field.sum()) - 1) < 1e-10
    xyz = takewhile(lambda row: row["view"] == "XYZ", score_field(field, rows, method, axes, measurements))
    return [row for row in xyz if row["budget"] in BUDGETS]


def score_period(kde, priors, score_field, targets, catalog, reports, training_points, relative_x, axes,
                 measurements, candidates, weights, reference):
    volume = measurements["XYZ"]
    support = priors.KernelGrid(training_points, axes[::-1], volume, candidates[1])
    output, trace = [], []
    last_chainage = object()
    long_field = None
    max_reference_differences = {col: 0.0 for col in ("realized_budget", "density_nll", "distance_m")}
    repeat_day, repeat_rows = None, 0
    for counter, (day, rows) in enumerate(sorted(targets.items()), start=1):
        split = rows[0]["split"]
        indices = events_indices(kde, rows)
        points1, points2, chainage = component_inputs(kde, priors, day, catalog, reports, training_points, relative_x)
        kernels = kde.kernel_axes(points1, axes[::-1], candidates[0])
        short_field = kde.dense_mass(kernels, volume)
        np.testing.assert_allclose(short_field[tuple(indices.T)], kde.cell_mass_at_events(kernels, indices, volume),
                                   rtol=0, atol=1e-12)
        if chainage != last_chainage:
            long_field = support.field(points2, indices)
            last_chainage = chainage
        trace.append({"split": split, "date": day, "target_events": len(rows), "recent_AB_events": len(points1),
                      "target_Dminus2_chainage_m": chainage, "long_fixed_fallback": chainage is None})
        for weight in weights:
            name = method_name(weight)
            if weight == 0:
                field = short_field
            elif weight == 1:
                field = long_field
            else:
                field = (1 - weight) * short_field + weight * long_field
            scores = score_xyz(field, rows, name, axes, measurements, score_field)
            assert len(scores) == len(rows) * len(BUDGETS)
            if counter == 1:
                fresh_kernels = kde.kernel_axes(points1, axes[::-1], candidates[0])
                fresh_short = kde.dense_mass(fresh_kernels, volume)
                fresh_long = support.field(points2, indices)
                fresh_field = (1 - weight) * fresh_short + weight * fresh_long
                assert np.array_equal(field, fresh_field)
                assert scores == score_xyz(fresh_field, rows, name, axes, measurements, score_field)
                repeat_day, repeat_rows = day, repeat_rows + len(scores)
            for row in scores:
                key = tuple(row[col] for col in KEYS)
                if name in (RECENT, LONG):
                    saved = reference.pop((name, *key))
                    assert row["hit"] == saved["hit"] and row["energy_band"] == saved["energy_band"], key
                    for col in max_reference_differences:
                        error = abs(row[col] - saved[col])
                        assert error < 1e-10, (key, col, error)
                        max_reference_differences[col] = max(error, max_reference_differences[col])
                if name == RECENT:
                    output.append(reference.pop((T_LAG, *key)))
                output.append(row)
        if counter == 1 or counter % 20 == 0 or counter == len(targets):
            print(f"{split}: {counter}/{len(targets)} event days", flush=True)
    return output, trace, max_reference_differences, {"date": repeat_day, "repeated_metric_rows": repeat_rows}


def hit_overlap(kde, rows, selected):
    per_event = defaultdict(dict)
    for row in rows:
        key = tuple(row[col] for col in KEYS)
        assert row["method"] not in per_event[key]
        per_event[key][row["method"]] = row
    comparisons = defaultdict(list)
    for key, values in sorted(per_event.items()):
        for anchor in (RECENT, LONG, T_LAG):
            hit = values[selected]["hit"]
            base_hit = values[anchor]["hit"]
            assert values[selected]["energy_band"] == values[anchor]["energy_band"]
            comparisons[key[0], key[-1], anchor].append({
                **dict(zip(KEYS, key, strict=True)), "reference": anchor,
                "selected_hit": hit, "reference_hit": base_hit,
                "change": ("gained" if hit else "lost") if hit != base_hit else "unchanged",
            })
    detailed, summary = [], []
    for (split, budget, anchor), scored in sorted(comparisons.items()):
        n = kde.EXPECTED[split][1]
        assert len(scored) == n
        both = sum(r["selected_hit"] and r["reference_hit"] for r in scored)
        gained = sum(r["change"] == "gained" for r in scored)
        lost = sum(r["change"] == "lost" for r in scored)
        summary.append({"split": split, "budget": budget, "method": selected, "reference": anchor,
                        "events": n, "both_hit": both, "gained": gained, "lost": lost,
                        "both_missed": n - both - gained - lost, "net_hits": gained - lost})
        detailed.extend(scored)
    return summary, detailed


def report(summary, intervals, overlaps, selection):
    methods = list(dict.fromkeys((RECENT, LONG, selection["selected_method"], T_LAG)))
    selected = selection["selected_method"]
    by_key = {(row["split"], row["method"], row["budget"]): row for row in summary if row["subset"] == "CD"}
    labels = {RECENT: "近期 AB KDE", LONG: "长期相对坐标 CD KDE", T_LAG: "冻结 T 前两日报版"}
    labels.setdefault(selected, "验证期选择的混合 KDE")
    lines = [
        "# 东滩 6306 近期与长期空间概率场融合",
        "",
        "近期场使用目标日前九日 A+B 事件，长期场使用训练期有有效前两日报位置的 513 条 C+D 事件。"
        "两场共享冻结带宽 XY 40 m、Z 80 m，各自在真实体素上积分并归一。将两场按权重相加得到同域概率质量。",
        "",
        f"在 36 条验证事件上以 XYZ 密度 NLL 冻结长期权重 **{selection['selected_weight_long']:.2f}**。"
        "历史评价仅计算所选权重及两端点。T 对照使用已存冻结前两日报结果。",
        "",
        "| 长期场权重 | 验证密度 NLL ↓ |",
        "|---:|---:|",
        *[f"| {w:.2f} | {nll:.6f} |" for w, nll in zip(WEIGHTS, selection["validation_nll"], strict=True)],
        "",
    ]
    for split, name in (("validation", "验证期"), ("evaluation", "历史评价期")):
        lines.extend([f"## {name}", "",
                      "| 方法 | XYZ 密度 NLL ↓ | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for method in methods:
            metrics = [by_key[split, method, b] for b in BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in metrics)
            lines.append(f"| {labels[method]} | {metrics[0]['density_nll']:.6f} | {hits} | {metrics[2]['mean_distance_m']:.3f} m |")
        lines.extend(["", "| 所选方案对照 | 密度 NLL 差与月块 95% 区间 | 1% 净命中变化 | 5% 命中增/减 |",
                      "|---|---:|---:|---:|"])
        for anchor in (RECENT, LONG, T_LAG):
            d = next(r for r in intervals if r["split"] == split and r["reference"] == anchor
                     and r["budget"] == 0.05 and r["metric"] == "density_nll")
            a = [next(r for r in overlaps if r["split"] == split and r["reference"] == anchor and r["budget"] == b)
                 for b in (0.01, 0.05)]
            lines.append(f"| {labels[anchor]} | {d['mean_difference']:+.6f} [{d['q025']:+.6f}, {d['q975']:+.6f}] "
                         f"| {a[0]['net_hits']:+d} | {a[1]['gained']}/{a[1]['lost']} |")
        lines.append("")
    lines += ["日报历史发布时间待核实。评价沿用曾用于研究探索的日期。"
              "逐事件命中交集、双向差异及各预算月块区间随结果保存。"]
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(kde, common, priors, score_field):
    archive = priors.OUT / "event_metrics.csv"
    old_protocol = priors.OUT / "protocol.json"
    paths = (kde.DOMAIN, kde.EVENTS, kde.CANONICAL, common.PRODUCTION, common.SELECTION, old_protocol,
             archive, priors.STORED,
             *(OLD / "scripts" / name for name in ("run_new6_kde_matched_ablation.py", "run_new6_face_relative_kde.py",
                                                   "run_new6_long_term_kde_priors.py", "plot_aligned_budget_coverage.py")),
             OLD / "src" / "spatial_metric_repair.py")
    hashes = {path.relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in paths}
    parent = json.loads(old_protocol.read_text(encoding="utf-8"))
    raw_selection = json.loads(common.SELECTION.read_text(encoding="utf-8"))
    assert raw_selection["selection_split"] == "validation" and not raw_selection["evaluation_scores_used_for_selection"]
    recent = kde.Candidate(**raw_selection["selected_global"])
    long = kde.Candidate("CD", **parent["candidate"])
    assert recent == kde.Candidate("AB", 40, 80) and long == kde.Candidate("CD", 40, 80)
    axes = kde.domain_axes(kde.DOMAIN)
    measurements = kde.measures(*axes)
    volume = measurements["XYZ"]
    reports = common.valid_reports()
    training_points, chainages, support = priors.training_pool(
        axes, reports, *map(date.fromisoformat, parent["prior_event_window"]))
    assert len(support) == 516 and len(training_points) == 513
    relative_x = training_points[:, 2] - chainages
    catalog = kde.catalog_by_date(axes[::-1])
    validation = kde.target_events("validation", axes[::-1])
    kde.write_json(OUT / "protocol.json", {"candidate_weights_long": WEIGHTS, "selection_split": "validation",
                   "selection_metric": "event-weighted XYZ density NLL, ties select the smaller long weight",
                   "test_methods": "selected, independently recomputed endpoints and saved T_Dminus2_all",
                   "recent": raw_selection["selected_global"], "long": parent["candidate"],
                   "mixing": "convex mixture of normalized per-voxel probabilities, inclusive of parent background",
                   "volume_fractions": BUDGETS, "training_runs": 0, "neural_forward_passes": 0,
                   "bootstrap_monthly_draws": kde.RESAMPLES, "bootstrap_seed": kde.BOOTSTRAP_SEED,
                   "source_sha256": hashes})
    val_losses = choose_weight(kde, priors, validation, catalog, reports, training_points, relative_x,
                               axes[::-1], volume, (recent, long))
    weight = WEIGHTS[int(val_losses.argmin())]
    selection = {"selected_weight_long": weight, "selected_method": method_name(weight), "weights_long": WEIGHTS,
                 "validation_nll": val_losses.tolist(), "validation_events": 36, "evaluation_scores_used": False}
    kde.write_json(OUT / "selection.json", selection)
    print(f"Frozen long weight {weight:g}; validation density NLL {val_losses.tolist()}", flush=True)

    reference = read_reference(kde, archive, {RECENT, LONG, T_LAG})
    replay = read_reference(kde, priors.STORED, {T_LAG})
    assert replay == {key: row for key, row in reference.items() if key[0] == T_LAG}
    rows, trace, comparisons, repeats = [], [], {}, {}
    for split, targets, weights in (
        ("validation", validation, WEIGHTS),
        ("evaluation", kde.target_events("evaluation", axes[::-1]), tuple(sorted({0.0, weight, 1.0}))),
    ):
        scores, days, comparisons[split], repeats[split] = score_period(
            kde, priors, score_field, targets, catalog, reports, training_points, relative_x, axes, measurements,
            (recent, long), weights, reference)
        rows.extend(scores)
        trace.extend(days)
    assert not reference and len(trace) == 136
    summary = kde.summarize(rows)
    validation_scores = {r["method"]: r["density_nll"] for r in summary if r["split"] == "validation"
                         and r["subset"] == "CD" and r["budget"] == 0.05}
    np.testing.assert_allclose([validation_scores[method_name(w)] for w in WEIGHTS], val_losses, rtol=0, atol=1e-10)
    selected = selection["selected_method"]
    intervals = common.paired_intervals(rows, tuple((selected, anchor) for anchor in (RECENT, LONG, T_LAG)))
    overlaps, overlap_details = hit_overlap(kde, rows, selected)
    assert hashes == {path.relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in paths}
    kde.write_csv(OUT / "event_metrics.csv", rows)
    kde.write_csv(OUT / "summary_metrics.csv", summary)
    kde.write_csv(OUT / "monthly_bootstrap.csv", intervals)
    kde.write_csv(OUT / "hit_overlap.csv", overlaps)
    kde.write_csv(OUT / "event_hit_changes.csv", overlap_details)
    kde.write_csv(OUT / "target_support.csv", trace)
    report(summary, intervals, overlaps, selection)
    kde.write_json(OUT / "completion.json", {"status": "completed_and_verified", "paired_score_rows": len(rows),
                   "component_endpoint_max_absolute_error": comparisons, "repeat_scores_bitwise_equal": repeats,
                   "validation_sparse_and_dense_equal": True, "lagged_T_reference_matches_replay": True,
                   "source_hashes_unchanged": True, "training_runs": 0, "neural_forward_passes": 0})
    print(OUT, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute the read-only-source comparison")
    if not parser.parse_args().run:
        parser.print_help()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(OLD / "scripts"))
    with TemporaryDirectory(prefix="matplotlib_", dir=OUT) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import run_new6_kde_matched_ablation as kde
        import run_new6_face_relative_kde as common
        import run_new6_long_term_kde_priors as priors
        from plot_aligned_budget_coverage import score_field

        run(kde, common, priors, score_field)


if __name__ == "__main__":
    main()
