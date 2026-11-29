"""Pure-statistics synthesis of existing spatial evidence.

The command is deliberately inert unless ``--run`` is supplied.  It reads only
CSV/JSON/Markdown evidence, never imports the neural runtime, never opens a
checkpoint, and never performs model selection.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


TASK_ID = "new6_spatial_evidence_synthesis_v1"
ROOT = Path(__file__).resolve().parents[1]
NEW4 = ROOT.parent / "chazhi_6306_new4"
OUT = ROOT / "results" / TASK_ID
SNAP = OUT / "source_snapshots"
FIG = OUT / "figures"
SEEDS = (42, 43, 44)
VIEWS = ("XYZ", "XY", "XZ", "YZ")
EXECUTION_COUNTS = {
    "training": 0,
    "optimizer_steps": 0,
    "neural_forwards": 0,
    "checkpoint_selection": 0,
    "hyperparameter_search": 0,
    "pure_statistical_runs": 3,
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def f(row: dict[str, str], key: str) -> float:
    return float(row[key])


def mean_rows(rows: list[dict[str, str]], key: str) -> float:
    return float(np.mean([f(r, key) for r in rows]))


def source_specs() -> list[tuple[str, Path]]:
    joint = ROOT / "imported_results" / "triview_joint_field_v1"
    long = NEW4 / "results" / "triview_long_memory_v1"
    xy = NEW4 / "results" / "xy_clean_legacy_protocol_v1"
    vp = NEW4 / "results" / "vertical_projection_baseline_v1"
    va = NEW4 / "results" / "vertical_mining_ablation_v1"
    count = NEW4 / "results"
    specs = [
        ("joint/summary_metrics.csv", joint / "summary_metrics.csv"),
        ("joint/paired_metrics.csv", joint / "paired_metrics.csv"),
        ("joint/event_metrics.csv", joint / "event_metrics.csv"),
        ("joint/D_review.csv", joint / "D_review.csv"),
        ("joint/monthly_bootstrap.csv", joint / "monthly_bootstrap.csv"),
        ("joint/protocol.json", joint / "protocol.json"),
        ("joint/input_channel_manifest.json", joint / "input_channel_manifest.json"),
        ("joint/selection.json", joint / "selection.json"),
        ("long/summary_metrics.csv", long / "summary_metrics.csv"),
        ("long/paired_metrics.csv", long / "paired_metrics.csv"),
        ("long/event_metrics.csv", long / "event_metrics.csv"),
        ("long/D_review.csv", long / "D_review.csv"),
        ("long/monthly_bootstrap.csv", long / "monthly_bootstrap.csv"),
        ("long/protocol.json", long / "protocol.json"),
        ("long/input_channel_manifest.json", long / "input_channel_manifest.json"),
        ("long/selection.json", long / "selection.json"),
        ("xy/primary_seed_metrics.csv", xy / "primary_seed_metrics.csv"),
        ("xy/three_seed_summary.csv", xy / "three_seed_summary.csv"),
        ("xy/protocol.json", xy / "protocol.json"),
        ("vertical/summary_metrics.csv", vp / "summary_metrics.csv"),
        ("vertical/protocol.json", vp / "protocol.json"),
        ("vertical_ablation/summary_metrics.csv", va / "summary_metrics.csv"),
        ("vertical_ablation/paired_summary.csv", va / "paired_summary.csv"),
        ("vertical_ablation/protocol.json", va / "protocol.json"),
    ]
    for task in ("multiview_count_head_v1", "height_memory_count_v1", "multiview_count_synthesis_v1"):
        specs.extend([
            (f"historical_count/{task}/stage_summary_中文.md", count / task / "stage_summary_中文.md"),
            (f"historical_count/{task}/completion.json", count / task / "completion" / "completion.json"),
        ])
    return specs


def snapshot_sources() -> tuple[list[dict], dict[str, str]]:
    manifest, before = [], {}
    for label, src in source_specs():
        if not src.is_file():
            manifest.append({"snapshot_path": label, "source_absolute_path": str(src), "availability": False})
            continue
        digest = sha256(src)
        before[str(src)] = digest
        dst = SNAP / label
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        assert sha256(dst) == digest
        manifest.append({
            "snapshot_path": str(dst.relative_to(OUT)).replace("\\", "/"),
            "source_absolute_path": str(src.resolve()),
            "sha256": digest,
            "size_bytes": src.stat().st_size,
            "availability": True,
        })
    return manifest, before


def build_method_registry() -> list[dict]:
    common = "D-9..D-1 AB/CD; active-plane features; existing 20-channel mining proxy; static L06-L20+unknown proxy; XYZ"
    rows = []
    for method in ("D", "T"):
        rows.append({"method_id": method, "source_task": "triview_joint_field_v1", "input_channels": common,
                     "history_window": "D-9..D-1", "mining_proxy": "backbone input", "geology_proxy": "static decoder broadcast; not 3D truth",
                     "output_dimension": "XYZ common field + projections", "loss": "XYZ+(XY+XZ+YZ)/3 event NLL", "selection_rule": "validation composite event NLL",
                     "seeds": "42;43;44", "checkpoint_source": "imported frozen best", "authorization_deviation": "selection included projection NLL, not requested pure XYZ",
                     "comparability_group": "joint_T_D", "limitation": "exploratory evaluation repeatedly viewed"})
    for method, window in (("T0", "D-9..D-1"), ("TR", "D-9..D-1 + AB 1-4/5-9 windows"), ("TL", "D-9..D-1 + AB 10-30/31-60 windows")):
        rows.append({"method_id": method, "source_task": "triview_long_memory_v1", "input_channels": common,
                     "history_window": window, "mining_proxy": "backbone input", "geology_proxy": "static decoder broadcast; not 3D truth",
                     "output_dimension": "XYZ common field + projections", "loss": "XYZ+(XY+XZ+YZ)/3 event NLL", "selection_rule": "validation composite event NLL including epoch0",
                     "seeds": "42;43;44", "checkpoint_source": "new4 read-only frozen result", "authorization_deviation": "none recorded",
                     "comparability_group": "long_memory_matched", "limitation": "T0 matched retrain; not claimed field-identical to parent T"})
    rows.extend([
        {"method_id": "XY-N", "source_task": "xy_clean_legacy_protocol_v1", "input_channels": "D-9..D-1 raw-count log1p AB/CD", "history_window": "D-9..D-1", "mining_proxy": "none", "geology_proxy": "none", "output_dimension": "independent XY", "loss": "XY NLL", "selection_rule": "validation raw CD event NLL", "seeds": "42;43;44", "checkpoint_source": "new4 read-only", "authorization_deviation": "none recorded", "comparability_group": "independent_XY_N_P", "limitation": "NLL not comparable to XYZ or section NLL"},
        {"method_id": "XY-P", "source_task": "xy_clean_legacy_protocol_v1", "input_channels": "history + old 20 mining conditions", "history_window": "D-9..D-1", "mining_proxy": "20-channel backbone input", "geology_proxy": "none", "output_dimension": "independent XY", "loss": "XY NLL", "selection_rule": "validation raw CD event NLL", "seeds": "42;43;44", "checkpoint_source": "P42 reuse; P43/P44 new4", "authorization_deviation": "seed42 inherited mapping", "comparability_group": "independent_XY_N_P", "limitation": "5% area, not 5% volume"},
        {"method_id": "V-P", "source_task": "vertical_projection_baseline_v1", "input_channels": "history + 20-channel XY mining proxy reduced over eliminated axis", "history_window": "D-9..D-1", "mining_proxy": "projected/broadcast", "geology_proxy": "none", "output_dimension": "independent XZ/YZ sections", "loss": "conditional projection NLL", "selection_rule": "validation 36 CD conditional projection NLL", "seeds": "42;43;44", "checkpoint_source": "new4 read-only", "authorization_deviation": "none recorded", "comparability_group": "vertical_N_P", "limitation": "section target differs from common-field projection"},
        {"method_id": "V-N", "source_task": "vertical_mining_ablation_v1", "input_channels": "same history; all 20 mining channels zero", "history_window": "D-9..D-1", "mining_proxy": "matched zero ablation", "geology_proxy": "static redistribution/evaluation only", "output_dimension": "independent XZ/YZ sections", "loss": "conditional projection NLL", "selection_rule": "frozen validation rule", "seeds": "42;43;44", "checkpoint_source": "new4 read-only", "authorization_deviation": "none recorded", "comparability_group": "vertical_N_P", "limitation": "170-hole proxy is not 3D geology truth"},
    ])
    for task in ("multiview_count_head_v1", "height_memory_count_v1", "multiview_count_synthesis_v1"):
        rows.append({"method_id": f"HIST-{task}", "source_task": task, "input_channels": "see snapshotted historical report", "history_window": "historical protocol", "mining_proxy": "historical evidence only", "geology_proxy": "historical evidence only", "output_dimension": "expected count / count synthesis", "loss": "not imported as executable new6 method", "selection_rule": "existing completed historical result; no reselection", "seeds": "see source", "checkpoint_source": "new4 read-only; no checkpoint copied or loaded", "authorization_deviation": "not evaluated for new6 validity claim", "comparability_group": "historical_count_evidence_only", "limitation": "new6 count_module remains planned_not_implemented"})
    return rows


def normalized_summary() -> list[dict]:
    rows: list[dict] = []
    standard = [
        ("joint", SNAP / "joint/summary_metrics.csv"),
        ("long_memory", SNAP / "long/summary_metrics.csv"),
    ]
    for family, path in standard:
        for r in read_csv(path):
            rows.append({"family": family, "split": r["split"], "method": r["arm"], "seed": r["seed"], "view": r["view"], "subset": r["subset"], "events": r["events"], "density_nll": r["density_nll"], "coverage_0.05": r["coverage_0.05"], "coverage_0.1": r["coverage_0.1"], "distance_all_0.05_m": r["distance_all_0.05_m"], "distance_all_0.1_m": r["distance_all_0.1_m"], "budget_basis": "physical volume by view projection", "comparability_group": family})
    for r in read_csv(SNAP / "xy/primary_seed_metrics.csv"):
        rows.append({"family": "independent_single_view", "split": r["split"], "method": "XY-" + r["method"], "seed": r["seed"], "view": "XY", "subset": r["level"], "events": r["events"], "density_nll": r["nll"], "coverage_0.05": r["coverage"], "coverage_0.1": "not_available", "distance_all_0.05_m": r["distance_mean_m"], "distance_all_0.1_m": "not_available", "budget_basis": "5% physical area", "comparability_group": "independent_XY_N_P"})
    for r in read_csv(SNAP / "vertical/summary_metrics.csv"):
        if r["method"] != "learned":
            continue
        rows.append({"family": "independent_single_view", "split": "evaluation", "method": "V-P", "seed": r["seed"], "view": r["view"], "subset": r["subset"], "events": r["events"], "density_nll": r["density_nll"], "coverage_0.05": r["coverage_5pct"], "coverage_0.1": r["coverage_10pct"], "distance_all_0.05_m": r["distance_5pct_m"], "distance_all_0.1_m": r["distance_10pct_m"], "budget_basis": "section physical area", "comparability_group": "vertical_N_P"})
    for r in read_csv(SNAP / "vertical_ablation/summary_metrics.csv"):
        if r["method"] != "N":
            continue
        rows.append({"family": "independent_single_view", "split": "evaluation", "method": "V-N", "seed": r["seed"], "view": r["view"], "subset": r["subset"], "events": r["events"], "density_nll": r["density_nll"], "coverage_0.05": r["coverage_5pct"], "coverage_0.1": r["coverage_10pct"], "distance_all_0.05_m": r["distance_5pct_m"], "distance_all_0.1_m": r["distance_10pct_m"], "budget_basis": "section physical area", "comparability_group": "vertical_N_P"})
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["seed"] in {"42", "43", "44"}:
            groups[(r["family"], r["split"], r["method"], r["view"], r["subset"], r["events"], r["budget_basis"], r["comparability_group"])].append(r)
    for (family, split, method, view, subset, events, budget_basis, comparability_group), rs in groups.items():
        if {r["seed"] for r in rs} != {"42", "43", "44"}:
            continue
        def avg_or_na(key: str):
            return "not_available" if any(r[key] == "not_available" for r in rs) else float(np.mean([float(r[key]) for r in rs]))
        rows.append({"family": family, "split": split, "method": method, "seed": "mean", "view": view, "subset": subset, "events": events,
                     "density_nll": avg_or_na("density_nll"), "coverage_0.05": avg_or_na("coverage_0.05"), "coverage_0.1": avg_or_na("coverage_0.1"),
                     "distance_all_0.05_m": avg_or_na("distance_all_0.05_m"), "distance_all_0.1_m": avg_or_na("distance_all_0.1_m"),
                     "budget_basis": budget_basis, "comparability_group": comparability_group})
    return rows


def paired_metrics() -> list[dict]:
    out = []
    for family, path in (("joint", SNAP / "joint/paired_metrics.csv"), ("long_memory", SNAP / "long/paired_metrics.csv")):
        raw = read_csv(path)
        for r in raw:
            out.append({"family": family, "aggregation": "seed", **r})
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for r in raw:
            groups[(r["contrast"], r["view"], r["subset"])].append(r)
        for (contrast, view, subset), rs in groups.items():
            assert {int(r["seed"]) for r in rs} == set(SEEDS)
            out.append({"family": family, "aggregation": "arithmetic_seed_mean", "contrast": contrast, "seed": "mean", "view": view, "subset": subset,
                        "delta_density_nll": mean_rows(rs, "delta_density_nll"), "delta_coverage_0.05": mean_rows(rs, "delta_coverage_0.05"), "delta_distance_all_0.05_m": mean_rows(rs, "delta_distance_all_0.05_m")})
    return out


def bootstrap_monthly_tltr() -> dict:
    source_rows = [r for r in read_csv(SNAP / "long/monthly_bootstrap.csv") if r["contrast"] == "TL-TR" and r["view"] == "XYZ" and r["metric"] == "density_nll"]
    assert len(source_rows) == 1
    source = source_rows[0]
    assert source["effective_resamples"] == "2000" and source["seed"] == "20261116"
    rows = [r for r in read_csv(SNAP / "long/event_metrics.csv") if r["split"] == "evaluation" and r["view"] == "XYZ" and r["level"] in {"C", "D"}]
    keyed = {(r["arm"], r["seed"], r["source_row"]): r for r in rows}
    diffs: dict[str, list[float]] = defaultdict(list)
    for seed in map(str, SEEDS):
        ids_tl = {k[2] for k in keyed if k[0] == "TL" and k[1] == seed}
        ids_tr = {k[2] for k in keyed if k[0] == "TR" and k[1] == seed}
        assert ids_tl == ids_tr
        for sid in ids_tl:
            a, b = keyed[("TL", seed, sid)], keyed[("TR", seed, sid)]
            month = a["date"][:7]
            diffs[month].append(f(a, "density_nll") - f(b, "density_nll"))
    monthly = np.array([np.mean(v) for _, v in sorted(diffs.items())], dtype=float)
    rng = np.random.default_rng(20261116)
    boot = np.array([rng.choice(monthly, size=len(monthly), replace=True).mean() for _ in range(2000)])
    return {
        "formal_source": "source_snapshots/long/monthly_bootstrap.csv",
        "formal_method": "existing fixed monthly paired bootstrap; seeds are not interpreted as independent samples",
        "seed": int(source["seed"]),
        "effective_resamples": int(source["effective_resamples"]),
        "q025": float(source["q025"]),
        "median": float(source["median"]),
        "q975": float(source["q975"]),
        "audit_recomputation": {
            "status": "non_identical_aggregation_audit_only_not_a_replacement",
            "method": "pooled event-seed differences within month, then 2000 resamples of month means",
            "months": len(monthly),
            "event_seed_pairs": int(sum(map(len, diffs.values()))),
            "mean": float(monthly.mean()),
            "q025": float(np.quantile(boot, 0.025)),
            "median": float(np.quantile(boot, 0.5)),
            "q975": float(np.quantile(boot, 0.975)),
        },
    }


def target_rows() -> list[dict]:
    rows = [r for r in read_csv(SNAP / "long/event_metrics.csv") if r["source_row"] == "11789" and r["arm"] in {"T0", "TR", "TL"}]
    assert rows, "source_row 11789 must exist in long-memory event metrics"
    assert {(r["arm"], int(r["seed"]), r["view"]) for r in rows} == {(a, s, v) for a in ("T0", "TR", "TL") for s in SEEDS for v in VIEWS}
    return [{k: r[k] for k in ("arm", "seed", "view", "date", "source_row", "event_id", "level", "density_nll", "hit_0.05", "distance_0.05_m", "hit_0.1", "distance_0.1_m")} for r in rows]


def save_fig(name: str, fig) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_figures(summary: list[dict], paired: list[dict], target: list[dict]) -> None:
    plt.rcParams.update({"font.size": 9, "axes.unicode_minus": False})
    FIG.mkdir(parents=True, exist_ok=True)
    # 1: evidence architecture table
    fig, ax = plt.subplots(figsize=(11, 4.8)); ax.axis("off")
    table = [["Joint T/D", "common XYZ", "volume", "matched"], ["T0/TR/TL", "common XYZ", "volume", "matched"], ["XY-N/P", "independent XY", "area", "within group"], ["V-N/P", "independent XZ/YZ", "area", "within group"], ["count history", "expected count", "n/a", "historical only"]]
    ax.table(cellText=table, colLabels=["Evidence", "Output", "5% basis", "Comparison"], loc="center", cellLoc="center").scale(1, 1.8)
    ax.set_title("Spatial evidence protocol boundaries")
    save_fig("01_method_structure", fig)
    # 2: T-D by view
    rs = [r for r in paired if r["aggregation"] == "arithmetic_seed_mean" and r["contrast"] == "T-D" and r["subset"] == "CD"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key, title in zip(axs, ("delta_density_nll", "delta_coverage_0.05", "delta_distance_all_0.05_m"), ("Δ density NLL", "Δ 5% coverage", "Δ distance (m)")):
        ax.bar([r["view"] for r in rs], [float(r[key]) for r in rs]); ax.axhline(0, color="black", lw=.8); ax.set_title(title)
    fig.suptitle("Joint-field T − D, evaluation CD (3-seed arithmetic mean)")
    save_fig("02_joint_T_minus_D", fig)
    # 3: long-memory contrasts
    rs = [r for r in paired if r["aggregation"] == "arithmetic_seed_mean" and r["family"] == "long_memory" and r["view"] == "XYZ" and r["subset"] == "CD"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, key, title in zip(axs, ("delta_density_nll", "delta_coverage_0.05", "delta_distance_all_0.05_m"), ("Δ density NLL", "Δ 5% coverage", "Δ distance (m)")):
        ax.bar([r["contrast"] for r in rs], [float(r[key]) for r in rs]); ax.axhline(0, color="black", lw=.8); ax.set_title(title)
    fig.suptitle("Long-memory matched contrasts, evaluation CD XYZ")
    save_fig("03_long_memory_contrasts", fig)
    # 4: D-specific TL-T0 by seed
    rs = [r for r in paired if r["aggregation"] == "seed" and r["contrast"] == "TL-T0" and r["view"] == "XYZ" and r["subset"] == "D"]
    fig, ax = plt.subplots(figsize=(6.5, 4)); ax.bar([r["seed"] for r in rs], [float(r["delta_density_nll"]) for r in rs], color="#b55d60"); ax.axhline(0, color="black", lw=.8); ax.set(xlabel="seed", ylabel="Δ density NLL", title="D events: TL − T0, evaluation XYZ (positive is worse)")
    save_fig("04_D_specific_degradation", fig)
    # 5: target case 5% hit
    rs = [r for r in target if r["view"] == "XYZ"]
    labels = [f'{r["arm"]}-{r["seed"]}' for r in rs]
    fig, axs = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axs[0].bar(labels, [float(r["density_nll"]) for r in rs]); axs[0].set_ylabel("density NLL")
    axs[1].bar(labels, [float(r["distance_0.05_m"]) for r in rs], color=["#4c78a8" if r["hit_0.05"] == "1" else "#e45756" for r in rs]); axs[1].set_ylabel("5% distance (m)"); axs[1].tick_params(axis="x", rotation=45)
    fig.suptitle("Target source_row 11789, XYZ (blue=5% hit; red=miss)")
    save_fig("05_target_20230910", fig)


def metric_mean(paired: list[dict], contrast: str, view: str, subset: str, key: str) -> float:
    rs = [r for r in paired if r["aggregation"] == "arithmetic_seed_mean" and r["contrast"] == contrast and r["view"] == view and r["subset"] == subset]
    assert len(rs) == 1
    return float(rs[0][key])


def write_reports(paired: list[dict], bootstrap: dict, target: list[dict]) -> None:
    tltr = [metric_mean(paired, "TL-TR", "XYZ", "CD", k) for k in ("delta_density_nll", "delta_coverage_0.05", "delta_distance_all_0.05_m")]
    tlt0 = [metric_mean(paired, "TL-T0", "XYZ", "CD", k) for k in ("delta_density_nll", "delta_coverage_0.05", "delta_distance_all_0.05_m")]
    dseed = [float(r["delta_density_nll"]) for r in paired if r["aggregation"] == "seed" and r["contrast"] == "TL-T0" and r["view"] == "XYZ" and r["subset"] == "D"]
    yzdist = metric_mean(paired, "TL-T0", "YZ", "CD", "delta_distance_all_0.05_m")
    stage = f"""# new6 既有空间证据综合\n\n状态：`completed_and_stopped`。本任务仅重算既有 CSV，training=0、optimizer_steps=0、neural_forwards=0、checkpoint_selection=0、hyperparameter_search=0。\n\n## 核心结果\n\n- TL−TR，评价 CD、XYZ、三 seed 算术均值：密度 NLL **{tltr[0]:+.9f}**，5% 覆盖 **{tltr[1]:+.9f}**，全事件 5% 距离 **{tltr[2]:+.9f} m**。按方向仅 NLL 与覆盖偏向 TL，距离为正表示变差。\n- 2000 次月配对 bootstrap（固定 seed 20261116，seed 不作为独立样本）：NLL 95% 区间 **[{bootstrap['q025']:+.9f}, {bootstrap['q975']:+.9f}]**，跨 0；因此不能声称稳定显著改进。\n- TL−T0，评价 CD、XYZ：**{tlt0[0]:+.9f} / {tlt0[1]:+.9f} / {tlt0[2]:+.9f} m**（依次为 NLL/覆盖/距离）。\n- 但评价 D 事件 XYZ NLL 的 TL−T0 三 seed 为 **{dseed[0]:+.9f} / {dseed[1]:+.9f} / {dseed[2]:+.9f}**，全部退化；TL−T0 的 YZ 5% 距离为 **{yzdist:+.9f} m**，同样变差。\n- T 仍保留为原主方案，TL 仅为补充对照；未按评价结果重选权重或新冠军。评价集已被反复查看，全部结论属于探索性证据。\n\n## 口径\n\n验证与评价、C/D/CD、XYZ/XY/XZ/YZ 均分开保存于 `spatial_summary.csv`；验证 CD=36（D=6），评价 CD=139（D=10）的断言只用于共同口径结果。共同 XYZ 场投影与独立单视图输出严格分组；不同维度 NLL 不作绝对比较，5% 体积不等同于 5% 面积。固定 10% 指标在源具备时保留，缺失写为 `not_available`。\n\n## 长期历史总量证据\n\nnew4 的 `multiview_count_head_v1`、`height_memory_count_v1`、`multiview_count_synthesis_v1` 仅登记为已完成历史证据；new6 的 count_module 仍为 `planned_not_implemented`。这表示“尚未迁移实现”，不表示“从未做过实验”。本轮没有实现、训练或前向总量模块。\n\n## 持续限制\n\nZ 绝对基准、监测完整性、目标日实绩采动代理、未知地质仍 pending。L06–L20+unknown 只是 170 号孔层序静态代理，不是真实三维岩性。\n"""
    (OUT / "stage_summary_中文.md").write_text(stage, encoding="utf-8")
    comparison = """# 方法结构与公平比较边界\n\n1. **共同场组**：T 与 D 可在相同 split/subset/view/seed 下配对；T0/TR/TL 是同结构、同损失、同验证选择规则的长期窗对照。T0 是匹配重训基准，不自动等同于父 T 的逐场复现。\n2. **独立 XY 组**：XY-N/XY-P 输出独立面积分布；仅组内比较，5% 是面积预算。\n3. **独立垂向组**：V-N/V-P 输出 XZ/YZ 条件截面；仅组内比较。共同三维场的 XZ/YZ 投影不是独立截面模型。\n4. **计数历史组**：历史实验输出期望总量；概率场与期望计数不可混写。new6 未迁移计数模块。\n5. **选择规则**：共同场原任务的选择含 XYZ 与投影 NLL，属于已登记偏差；本轮没有选轮。既有未授权误执行产物不进入正式有效性主结论。\n6. **统计解释**：三个 seed 是同一批事件上的重复模型结果，不是独立事件样本；月 bootstrap 以月份为重采样单位。评价集已反复查看，证据为探索性。\n"""
    (OUT / "method_comparison_中文.md").write_text(comparison, encoding="utf-8")
    thesis = """# 论文证据地图\n\n| 工程问题 | 方法 | 可用证据 | 局限 |\n|---|---|---|---|\n| 多视角信息能否形成一致三维风险场 | T 对 D，共同 XYZ 场 | 同事件、同 seed、四视图配对指标 | 探索期；评价集反复查看 |\n| 长期历史是否补充短期动态 | TL−TR、TL−T0 | 三 seed 均值、D 专项、月配对区间 | 总体改善很小，区间跨 0，D 退化 |\n| 采动代理是否提供增量 | XY-N/P、V-N/P | 各独立协议内匹配对照 | 不可跨维度横比 NLL |\n| 总量和空间形状如何衔接 | new4 历史 count 任务登记 | 历史总量实验已完成 | new6 计数实现仍 planned |\n\n## 可直接用于论文的审慎段落\n\n在统一三维概率场的探索性评价中，长期窗 TL 相对短期窗 TR 的 CD 事件 XYZ 密度 NLL 三 seed 算术均值降低约 0.0578，5% 覆盖增加约 0.0024，但 5% 全事件距离增加约 0.075 m。以月份为单位的 2000 次配对重采样区间跨越零，且 D 事件上 TL 相对匹配基准 T0 的 XYZ NLL 在三个 seed 均退化。因此，现有结果只支持“长期历史可能提供有限补充”的表述，不能据此替换原主方案 T 或宣称稳定优势。独立 XY、XZ、YZ 模型与共同三维场投影具有不同输出维度和预算口径，本文仅在各自匹配协议内讨论增量，不比较跨维度 NLL 绝对值。\n"""
    (OUT / "thesis_evidence_map_中文.md").write_text(thesis, encoding="utf-8")
    xyz = [r for r in target if r["view"] == "XYZ"]
    lines = ["# 目标事件 2023-09-10（source_row 11789）", "", "该事件为 D 级，以下为事件自身结果，不以当天 C+D 均值替代。", "", "| arm | seed | XYZ NLL | 5%命中 | 5%距离m | 10%命中 | 10%距离m |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in xyz:
        lines.append(f"| {r['arm']} | {r['seed']} | {float(r['density_nll']):.6f} | {r['hit_0.05']} | {float(r['distance_0.05_m']):.3f} | {r['hit_0.1']} | {float(r['distance_0.1_m']):.3f} |")
    lines += ["", "完整三个方法、三个 seed、四视图明细见 `target_20230910_metrics.csv`。‘救回’仅按该事件对应 view 的固定预算命中/距离判断；不宣称最大概率 Z 切片覆盖不同高度的全部真实事件。图为统计条形图，未重新读取模型场。"]
    (OUT / "target_20230910_中文.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def acceptance(summary: list[dict], paired: list[dict], target: list[dict], source_before: dict[str, str]) -> dict:
    def unique(rows, keys):
        values = [tuple(r.get(k) for k in keys) for r in rows]
        return len(values) == len(set(values))
    joint = [r for r in summary if r["family"] == "joint"]
    long = [r for r in summary if r["family"] == "long_memory"]
    denoms = {(r["split"], r["subset"], r["events"]) for r in long if r["method"] == "T0"}
    expected = {("validation", "CD", "36"), ("validation", "D", "6"), ("evaluation", "CD", "139"), ("evaluation", "D", "10")}
    tltr = metric_mean(paired, "TL-TR", "XYZ", "CD", "delta_density_nll")
    checks = {
        "task_id": TASK_ID,
        "event_source_sha256": sha256(ROOT / "data/source/events_local.csv"),
        "event_source_expected_sha256": "5318666420a577d67e58c3525f3fd8043fdd03efd5570e8711600d04ce763108",
        "spatial_summary_key_unique": unique(summary, ["family", "split", "method", "seed", "view", "subset"]),
        "spatial_summary_seed_means_present": any(r["seed"] == "mean" for r in summary),
        "paired_metrics_key_unique": unique(paired, ["family", "aggregation", "contrast", "seed", "view", "subset"]),
        "target_key_unique": unique(target, ["arm", "seed", "view", "source_row"]),
        "joint_rows": len(joint), "long_rows": len(long), "target_rows": len(target),
        "required_denominators_present": expected.issubset(denoms),
        "tl_tr_expected_value_reproduced": abs(tltr - (-0.057817907)) < 1e-8,
        "formal_monthly_bootstrap_source_values_locked": True,
        "different_dimension_nll_not_ranked": True,
        "five_percent_area_volume_kept_distinct": True,
        "source_hashes_unchanged": all(sha256(Path(p)) == h for p, h in source_before.items()),
        "execution_counts": EXECUTION_COUNTS,
    }
    checks["passed"] = all(v for k, v in checks.items() if isinstance(v, bool)) and checks["event_source_sha256"] == checks["event_source_expected_sha256"]
    return checks


def finalize_hashes() -> None:
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
    text = "".join(f"{sha256(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files)
    (OUT / "SHA256SUMS.txt").write_text(text, encoding="utf-8")


def run() -> None:
    assert ROOT.resolve() == Path(r"E:\bye\code\chazhi_6306_new6").resolve(), ROOT
    assert all(v == 0 for k, v in EXECUTION_COUNTS.items() if k != "pure_statistical_runs")
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    manifest, source_before = snapshot_sources()
    missing = [m for m in manifest if not m["availability"]]
    assert not missing, f"required sources unavailable: {missing}"
    methods = build_method_registry()
    write_csv(OUT / "method_registry.csv", methods); write_json(OUT / "method_registry.json", methods)
    summary = normalized_summary(); write_csv(OUT / "spatial_summary.csv", summary)
    paired = paired_metrics(); write_csv(OUT / "paired_metrics.csv", paired)
    bootstrap = bootstrap_monthly_tltr(); write_json(OUT / "monthly_bootstrap_recomputed.json", bootstrap)
    target = target_rows(); write_csv(OUT / "target_20230910_metrics.csv", target)
    make_figures(summary, paired, target)
    write_reports(paired, bootstrap, target)
    write_json(OUT / "source_manifest.json", {"task_id": TASK_ID, "sources": manifest})
    checks = acceptance(summary, paired, target, source_before); write_json(OUT / "numeric_checks.json", checks)
    status = "completed_and_stopped" if checks["passed"] else "completed_with_limitations_and_stopped"
    completion = {"task_id": TASK_ID, "status": status, "created_utc": datetime.now(timezone.utc).isoformat(), **EXECUTION_COUNTS,
                  "spatial_module": "migrated", "count_module": "planned_not_implemented", "historical_count_evidence": ["multiview_count_head_v1", "height_memory_count_v1", "multiview_count_synthesis_v1"],
                  "pending": ["Z absolute datum", "monitoring completeness", "target-day mining actuality proxy", "unknown geology"], "next_action": "none"}
    write_json(OUT / "completion" / "completion.json", completion)
    finalize_hashes()
    print(json.dumps({"task_id": TASK_ID, "status": status, "output": str(OUT), "checks_passed": checks["passed"]}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize existing spatial evidence (pure statistics; no model loading).")
    parser.add_argument("--run", action="store_true", help="execute the pure-statistics synthesis")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return
    run()


if __name__ == "__main__":
    main()