"""Verify 6306 baseline archives and isolate the effect of aligning the long KDE."""

from __future__ import annotations

import argparse
from datetime import date
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import run_kde_fusion as fusion
import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/kde_spatial_baselines_v2"
FUSION = ROOT / "results/kde_fusion_v1"
DUAL = ROOT / "results/dual_clock_kde_v1"
ABSOLUTE = "KDE_CD_train_fixed"
FIXED_MIX = "KDE_mix_25_fixed_long"
RELATIVE_MIX = "KDE_mix_25"
KEYS = fusion.KEYS
LABELS = {
    fusion.RECENT: "近期等权 AB KDE",
    ABSOLUTE: "长期固定坐标 CD KDE",
    fusion.LONG: "长期工作面相对 CD KDE",
    FIXED_MIX: "75% 近期＋25% 长期固定坐标",
    RELATIVE_MIX: "75% 近期＋25% 长期工作面相对",
    "KDE_AB_calendar": "近期日历时间衰减",
    "KDE_AB_advance": "近期累计进尺衰减",
    "KDE_AB_dual": "近期双时钟相乘",
    fusion.T_LAG: "冻结 T 前两日报版",
}
CONTRASTS = (
    (RELATIVE_MIX, FIXED_MIX),
    (FIXED_MIX, fusion.RECENT),
    (RELATIVE_MIX, fusion.RECENT),
    (fusion.LONG, ABSOLUTE),
)


def reference_scores(kde, fixed_archive):
    merged = {}
    for path, methods in (
        (FUSION / "event_metrics.csv", {fusion.RECENT, fusion.LONG, RELATIVE_MIX, fusion.T_LAG}),
        (DUAL / "event_metrics.csv", set(LABELS) - {ABSOLUTE, FIXED_MIX, fusion.LONG, RELATIVE_MIX}),
        (fixed_archive, {ABSOLUTE, fusion.LONG, fusion.RECENT, fusion.T_LAG}),
    ):
        for key, row in fusion.read_reference(kde, path, methods).items():
            if key in merged:
                saved = merged[key]
                for col in ("hit", "energy_band"):
                    assert row[col] == saved[col], (path, key, col)
                for col in ("realized_budget", "density_nll", "distance_m"):
                    assert abs(row[col] - saved[col]) < 1e-10, (path, key, col)
            else:
                merged[key] = row
    return merged


def validate_scores(rows, targets, volume):
    canonical = {
        (split, day, int(event["source_row"]), event["event_id"]): int(event["energy_band"])
        for split, days in targets.items()
        for day, events in days.items()
        for event in events
    }
    cell_fraction = volume.max() / volume.sum()
    expected = {
        (method, *key, budget) for key in canonical for budget in fusion.BUDGETS for method in LABELS
    }
    by_key = {}
    for row in rows:
        identity = (row["split"], row["date"], int(row["source_row"]), row["event_id"])
        budget = row["budget"]
        key = (row["method"], *identity, budget)
        assert key not in by_key and row["view"] == "XYZ", key
        assert canonical[identity] == row["energy_band"], key
        assert budget <= row["realized_budget"] <= budget + cell_fraction + 1e-12, key
        assert np.isfinite(row["density_nll"]) and np.isfinite(row["distance_m"]), key
        assert row["hit"] in (0, 1) and row["distance_m"] >= 0, key
        assert not row["hit"] or row["distance_m"] == 0, key
        by_key[key] = row
    assert by_key.keys() == expected
    for key in canonical:
        for method in LABELS:
            metrics = [by_key[method, *key, fraction] for fraction in fusion.BUDGETS]
            assert len({row["density_nll"] for row in metrics}) == 1, (method, key)
            for smaller, larger in zip(metrics, metrics[1:]):
                assert smaller["hit"] <= larger["hit"] and smaller["distance_m"] >= larger["distance_m"], (method, key)


def write_report(summary, intervals, fallback, training_events, catalog_events, physical_volume):
    lookup = {(r["split"], r["method"], r["budget"]): r for r in summary if r["subset"] == "CD"}
    interval_lookup = {
        (r["split"], r["method"], r["reference"]): r
        for r in intervals if r["budget"] == 0.05 and r["metric"] == "density_nll"
    }
    lines = [
        "# 东滩 6306 空间基线对照与长期坐标消融",
        "",
        "在北京时间目标日 00:00 发出预测，评价当日发生的域内 C+D 矿震（能量至少 10,000 J）的条件空间分布。"
        "2022 年验证期有 29 个目标事件日、36 个事件，2023-01-01 至 2024-01-18 历史评价期有 107 个目标事件日、139 个事件。"
        f"所有方法在同一连续坐标事件键上配对。计算域体积为 {physical_volume:,.0f} m³。"
        "按密度排序逐体素累计真实物理体积，达到名义份额后停止，并保留末体素。"
        "实际体积最多超出一个体素。",
        "距离为连续震源到选中体素集合的最短距离，均值含命中事件。",
        "",
        "新增对照将同一个九日近期等权场分别和固定坐标或工作面相对坐标的长期场按 75/25 融合。"
        f"两个长期场共用 2020-02-14 至 2021-12-31 的 {training_events}/{catalog_events} 个有 D−2 日报锚点的域内 C+D 事件，"
        "共用 XY 40 m、Z 80 m 带宽、体素积分和全域归一化。相对场按各事件和目标日的 D−2 累计进尺平移 X。"
        f"目标日报缺失时相对场回退至长期固定场，本次命中该规则 {fallback['days']} 个目标日、{fallback['events']} 个事件。"
        "沿用已冻结的 25% 长期权重。双时钟组采用 4 日、8 米半衰尺度，T 使用已存前两日报版评分。",
        "",
        "日报历史到达时间待核实。6306 历史评价日期此前已用于探索，本表属于历史回放。"
        "配对区间为日历月块重采样的百分位区间，包含零事件月份。验证事件只分布在 3 个月。",
    ]
    for split, title in (("validation", "验证期"), ("evaluation", "历史评价期")):
        lines.extend([
            "", f"## {title}", "",
            "| 方法 | XYZ 密度 NLL ↓ | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method, label in LABELS.items():
            scores = [lookup[split, method, budget] for budget in fusion.BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in scores)
            lines.append(f"| {label} | {scores[0]['density_nll']:.4f} | {hits} | {scores[2]['mean_distance_m']:.2f} m |")
        lines.extend([
            "", "| 配对差（前者减后者） | NLL 差 | 月块 95% 区间 |",
            "|---|---:|---:|",
        ])
        for left, right in CONTRASTS:
            delta = interval_lookup[split, left, right]
            lines.append(
                f"| {LABELS[left]} − {LABELS[right]} | {delta['mean_difference']:+.4f} | "
                f"[{delta['q025']:+.4f}, {delta['q975']:+.4f}] |"
            )
    lines.extend([
        "", "## 复现", "",
        "从项目目录运行以下命令。逐事件评分、配对差以及输入文件哈希和冻结口径随表保存。",
        "",
        "~~~powershell",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_kde_spatial_baselines.py --run",
        "~~~",
    ])
    (OUT / "空间基线对照表.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(kde, common, priors, fast_score, cache):
    paths = (
        kde.DOMAIN, kde.EVENTS, kde.CANONICAL, common.PRODUCTION, priors.OUT / "protocol.json",
        priors.OUT / "event_metrics.csv", FUSION / "event_metrics.csv", FUSION / "selection.json",
        FUSION / "target_support.csv", DUAL / "event_metrics.csv", DUAL / "protocol.json",
        *map(Path, (kde.__file__, common.__file__, priors.__file__, fusion.__file__, fast_score.__file__, __file__)),
    )

    def input_hashes():
        return {path.resolve().relative_to(ROOT.parent).as_posix(): kde.sha256(path) for path in paths}

    hashes = input_hashes()
    parent = json.loads((priors.OUT / "protocol.json").read_text(encoding="utf-8"))
    selection = json.loads((FUSION / "selection.json").read_text(encoding="utf-8"))
    weight = selection["selected_weight_long"]
    assert weight == 0.25 and selection["selected_method"] == RELATIVE_MIX
    assert selection["evaluation_scores_used"] is False and parent["candidate"] == {"sigma_xy_m": 40, "sigma_z_m": 80}
    kde.write_json(OUT / "protocol.json", {
        "experiment": "hold the recent field and long weight fixed; vary only long-prior X alignment",
        "primary_contrast": CONTRASTS[0],
        "other_contrasts": CONTRASTS[1:],
        "history": "in-domain AB on D−9 through D−1 in fixed coordinates",
        "long_training_dates_inclusive": parent["prior_event_window"],
        "long_support": "same in-domain, lag-anchored training CD for both coordinates",
        "long_weight": weight,
        "kernel": parent["candidate"],
        "lag_days": 2,
        "report_availability_verified": False,
        "historical_evaluation_period_previously_examined": True,
        "target_missing_report_fallback": ABSOLUTE,
        "nominal_true_volume_fractions": fusion.BUDGETS,
        "bootstrap": {"calendar_months_including_empty": True, "draws": kde.RESAMPLES, "seed": kde.BOOTSTRAP_SEED},
        "source_sha256": hashes,
    })
    axes = kde.domain_axes(kde.DOMAIN)
    axes_zyx = axes[::-1]
    volume = kde.measures(*axes)["XYZ"]
    targets = {split: kde.target_events(split, axes_zyx) for split in kde.EXPECTED}
    catalog = kde.catalog_by_date(axes_zyx)
    reports = common.valid_reports()
    points, _, training_trace = priors.training_pool(
        axes, reports, *map(date.fromisoformat, parent["prior_event_window"])
    )
    assert len(points) == 513 and len(training_trace) == 516
    target_indices = fusion.events_indices(
        kde, [event for days in targets.values() for events in days.values() for event in events]
    )
    long_candidate = kde.Candidate("CD", **parent["candidate"])
    recent_candidate = kde.Candidate("AB", **parent["candidate"])
    grid = priors.KernelGrid(points, axes_zyx, volume, long_candidate)
    fixed = grid.field(points, target_indices)
    del grid
    by_key = reference_scores(kde, priors.OUT / "event_metrics.csv")
    max_errors = {col: 0.0 for col in ("realized_budget", "density_nll", "distance_m")}
    new_scores = {}
    for split, days in targets.items():
        for count, (day, events) in enumerate(sorted(days.items()), 1):
            kernels = kde.kernel_axes(kde.history(day, "AB", catalog), axes_zyx, recent_candidate)
            recent = kde.dense_mass(kernels, volume)
            fixed_mix = (1 - weight) * recent + weight * fixed
            assert abs(float(fixed_mix.sum()) - 1) < 1e-10 and fixed_mix.min() >= 0
            new_rows = list(fast_score.score_xyz(fixed_mix, events, FIXED_MIX, axes_zyx, volume))
            for row in new_rows:
                key = tuple(row[col] for col in KEYS)
                density = sum(
                    w * np.exp(-by_key[method, *key]["density_nll"])
                    for w, method in ((1 - weight, fusion.RECENT), (weight, ABSOLUTE))
                )
                assert abs(row["density_nll"] + np.log(density)) < 1e-10, key
                assert key not in new_scores, key
                new_scores[key] = row
            if count == 1:
                for method, field in ((fusion.RECENT, recent), (ABSOLUTE, fixed)):
                    for row in fast_score.score_xyz(field, events, method, axes_zyx, volume):
                        key = tuple(row[col] for col in KEYS)
                        saved = by_key[method, *key]
                        assert row["hit"] == saved["hit"], (method, key)
                        for col in max_errors:
                            error = abs(row[col] - saved[col])
                            assert error < 1e-10, (method, key, col, error)
                            max_errors[col] = max(max_errors[col], error)
            if count == 1 or count % 20 == 0 or count == len(days):
                print(f"{split}: {count}/{len(days)} event days", flush=True)

    rows = [*by_key.values(), *new_scores.values()]
    validate_scores(rows, targets, volume)
    order = {name: i for i, name in enumerate(LABELS)}
    rows.sort(key=lambda r: (r["date"], int(r["source_row"]), r["budget"], order[r["method"]]))
    summary = kde.summarize(rows)
    intervals = common.paired_intervals(rows, CONTRASTS)
    support = kde.read_csv(FUSION / "target_support.csv")
    fallback_rows = [row for row in support if row["long_fixed_fallback"] == "True"]
    fallback = {"days": len(fallback_rows), "events": sum(int(row["target_events"]) for row in fallback_rows)}
    for row in fallback_rows:
        for event in targets[row["split"]][row["date"]]:
            for budget in fusion.BUDGETS:
                key = row["split"], row["date"], event["source_row"], event["event_id"], budget
                fixed_score = new_scores[key]
                relative_score = by_key[RELATIVE_MIX, *key]
                for col in ("realized_budget", "density_nll", "hit", "distance_m"):
                    assert abs(fixed_score[col] - relative_score[col]) < 1e-10, (key, col)
    assert hashes == input_hashes()
    kde.write_csv(OUT / "event_metrics.csv", rows)
    kde.write_csv(OUT / "summary_metrics.csv", summary)
    kde.write_csv(OUT / "paired_monthly.csv", intervals)
    write_report(summary, intervals, fallback, len(points), len(training_trace), float(volume.sum()))
    outputs = ("event_metrics.csv", "summary_metrics.csv", "paired_monthly.csv", "空间基线对照表.md", "protocol.json")
    kde.write_json(cache / "completion.json", {
        "status": "completed_and_verified",
        "methods": len(LABELS),
        "canonical_events": {split: sum(map(len, days.values())) for split, days in targets.items()},
        "score_rows": len(rows),
        "replayed_fixed_mix_rows": len(rows) - len(by_key),
        "replayed_component_first_day_max_absolute_error": max_errors,
        "mix_density_matches_archived_components_at_every_event": True,
        "verified_true_volume_and_nested_hits": True,
        "relative_fallback": fallback,
        "input_hashes_unchanged": True,
        "output_sha256": {file: kde.sha256(OUT / file) for file in outputs},
    })
    (cache / "completion.json").replace(OUT / "completion.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    if not parser.parse_args().run:
        parser.print_help()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(fusion.OLD / "scripts"))
    with TemporaryDirectory(prefix="run_", dir=OUT) as directory:
        cache = Path(directory)
        os.environ["MPLCONFIGDIR"] = directory
        import run_new6_kde_matched_ablation as kde
        import run_new6_face_relative_kde as common
        import run_new6_long_term_kde_priors as priors
        import run_dual_clock_kde as fast_score

        run(kde, common, priors, fast_score, cache)


if __name__ == "__main__":
    main()
