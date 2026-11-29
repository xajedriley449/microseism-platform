"""Audit the CPU five-arm replay and produce the two-site coordinate ablation."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from math import floor, prod
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/kde_coordinate_ablation_v3"
EAST = ROOT.parent / "chazhi_6306_new6"
WEST = ROOT.parent / "chazhi_1208_new6"
EAST_ARCHIVE = ROOT / "results/kde_spatial_baselines_v2"
WEST_ARCHIVE = ROOT / "results/kde_external_1208_v1"
LONG_PRIORS = EAST / "results/new6_long_term_kde_priors_v1"
EAST_KEYS = EAST / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
WEST_COHORT = WEST / "results/new6_spatial_pilot_v1/cohort.csv"
SELECTION_EAST = EAST / "results/new6_kde_matched_ablation_v1/selection.json"
SELECTION_WEST = WEST / "results/new6_kde_matched_ablation_v1/selection.json"
FUSION = ROOT / "results/kde_fusion_v1"
SPATIAL_MODULE = EAST / "src/spatial_metric_repair.py"
sys.path.insert(0, str(SPATIAL_MODULE.parent))
from spatial_metric_repair import domain_axes


BUDGETS = (0.01, 0.025, 0.05, 0.10)
KEY = ("split", "date", "source_row", "event_id")
SPLITS = {
    "6306": {"validation": ("2022-01-01", "2022-12-31", 36), "evaluation": ("2023-01-01", "2024-01-18", 139)},
    "1208": {"validation": ("2023-03-01", "2023-03-31", 56), "evaluation": ("2023-04-01", "2023-07-31", 105)},
}
METHODS = {
    "recent": "近期等权 KDE",
    "fixed_long": "长期固定坐标 KDE",
    "face_long": "长期工作面相对 KDE",
    "fixed_mix": "75% 近期＋25% 长期固定",
    "face_mix": "75% 近期＋25% 长期相对",
}
ARCHIVE_NAMES = {
    "6306": dict(zip(
        ("KDE_AB", "KDE_CD_train_fixed", "KDE_CD_train_face_Dminus2", "KDE_mix_25_fixed_long", "KDE_mix_25"),
        METHODS, strict=True,
    )),
    "1208": dict(zip(
        ("recent_40_5_local", "long_fixed_40_5", "long_face_40_5", "mix_fixed_25_40_5", "mix_face_25_40_5"),
        METHODS, strict=True,
    )),
}
CONTRASTS = (
    ("face_mix", "fixed_mix"),
    ("face_long", "fixed_long"),
    ("face_mix", "recent"),
    ("fixed_mix", "recent"),
)
N_DRAWS = 10_000
SEED = 20261121


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def write_csv(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event_key(row):
    return tuple(row[col] for col in KEY)


def indexed(rows, key):
    result = {}
    for row in rows:
        item = key(row)
        assert item not in result, item
        result[item] = row
    return result


def match_selection():
    east = load_json(SELECTION_EAST)
    west = load_json(SELECTION_WEST)
    fusion = load_json(FUSION / "selection.json")
    assert east["selection_split"] == west["split"] == "validation"
    assert east["evaluation_scores_used_for_selection"] is west["evaluation_used_for_selection"] is False
    assert east["validation_event_count"] == 36 and west["events"] == 56
    assert east["selected_global"] == {"source": "AB", "sigma_xy_m": 40, "sigma_z_m": 80}
    assert west["selected"] == {"group": "AB", "sigma_xy_m": 40, "sigma_z_m": 5}
    assert fusion["selected_weight_long"] == 0.25 and fusion["evaluation_scores_used"] is False
    assert load_json(LONG_PRIORS / "protocol.json")["candidate"] == {"sigma_xy_m": 40, "sigma_z_m": 80}
    west_prior = load_json(WEST_ARCHIVE / "protocol.json")
    assert west_prior["local_selected_bandwidth_xy_z_m"] == [40, 5]
    assert west_prior["alpha_local_sensitivity"] == 0.25


def grid_indices(xyz, edges):
    assert all(axis[0] <= point <= axis[-1] for axis, point in zip(edges, xyz, strict=True))
    return tuple(
        min(len(axis) - 2, int(np.searchsorted(axis, point, side="right") - 1))
        for axis, point in zip(edges, xyz, strict=True)
    )


def audit_geometry(site, scores):
    if site == "6306":
        edges = domain_axes(EAST / "config/domain.json")
        canonical = indexed(csv_rows(EAST_KEYS), event_key)
        raw = indexed(csv_rows(EAST / "data/source/events_local.csv"), lambda row: (row["source_row"], row["event_id"]))
        assert {event_key(row) for row in scores} == canonical.keys()
    else:
        pilot = load_json(WEST / "config/spatial_pilot.json")
        step = pilot["grid"]["cell_m"]
        edges = tuple(np.arange(lo, hi + step / 2, step) for lo, hi in pilot["grid"]["bounds_xyz_m"])
        canonical = indexed(
            (r for r in scores if r["method"] == "recent_40_5_local" and float(r["budget"]) == BUDGETS[0]), event_key,
        )
        raw = indexed(csv_rows(WEST / "data/source/events_local.csv"), lambda row: (row["source_row"], row["event_id"]))
        expected_days = {
            (row["split"], row["date"]): int(row["n_cd"]) for row in csv_rows(WEST_COHORT)
            if row["split"] in SPLITS[site] and int(row["n_cd"]) > 0
        }
        assert expected_days == Counter(key[:2] for key in canonical)

    coordinates = {}
    for key, event in canonical.items():
        split, day, source_row, event_id = key
        first, last, _ = SPLITS[site][split]
        source = raw[source_row, event_id]
        xyz = tuple(float(event[col]) for col in ("x_m", "y_m", "z_m"))
        assert first <= day <= last and source["timestamp"][:10] == day
        assert xyz == tuple(float(source[col]) for col in ("local_x_m", "local_y_m", "z_m")), key
        assert grid_indices(xyz, edges) == tuple(int(event[col]) for col in ("ix", "iy", "iz")), key
        assert event["energy_band"] == source["energy_band"] and int(event["energy_band"]) in (2, 3), key
        coordinates[key] = xyz
    days = Counter(key[:2] for key in canonical)
    if site == "6306":
        reports = csv_rows(FUSION / "target_support.csv")
        assert days == {(row["split"], row["date"]): int(row["target_events"]) for row in reports}
        assert all(row["long_fixed_fallback"] == "False" for row in reports)
    else:
        reports = csv_rows(WEST_ARCHIVE / "daily_trace.csv")
        assert days == {(row["split"], row["date"]): int(row["n_cd"]) for row in reports if int(row["n_cd"])}
        assert all(row["cumulative_m"] and row["report_source"] for row in reports if int(row["n_cd"]))
    return canonical, coordinates, edges


def verify_archives(east, west):
    assert sha(EAST_ARCHIVE / "event_metrics.csv") == load_json(EAST_ARCHIVE / "completion.json")["output_sha256"]["event_metrics.csv"]
    west_audit = load_json(OUT / "1208_input_audit.json")
    assert west_audit["device"] == "CPU NumPy float64"
    assert west_audit["output_sha256"] == sha(OUT / "1208_event_metrics.csv")
    assert west_audit["training_events"] == 83 and west_audit["relative_target_fallback_days"] == 0
    for name, expected in west_audit["source_sha256"].items():
        assert sha(ROOT.parent / name) == expected, name
    retained = {"recent_40_5_local", "long_face_40_5", "mix_face_25_40_5"}
    original_west = [row for row in csv_rows(WEST_ARCHIVE / "event_metrics.csv") if row["method"] in retained]
    by_score = lambda row: (*event_key(row), row["method"], float(row["budget"]))
    old = indexed(original_west, by_score)
    new = indexed((row for row in west if row["method"] in retained), by_score)
    assert old.keys() == new.keys()
    for key, archived in old.items():
        score = new[key]
        for col in ("x_m", "y_m", "z_m", "density_nll", "realized_budget", "selected_m3", "distance_m", "hit"):
            assert float(score[col]) == float(archived[col]), (key, col)
        for col in ("ix", "iy", "iz", "energy_band"):
            assert int(score[col]) == int(archived[col]), (key, col)
    assert len(old) == 1932 and len(east) == 3500


def audit_scores(site, scores):
    canonical, coordinates, edges = audit_geometry(site, scores)
    volume = prod(float(axis[-1] - axis[0]) for axis in edges)
    max_cell = prod(float(np.diff(axis).max()) for axis in edges)
    n_cells = prod(len(axis) - 1 for axis in edges)
    paired = defaultdict(dict)
    table = []
    for row in scores:
        key = event_key(row)
        method, budget = ARCHIVE_NAMES[site][row["method"]], float(row["budget"])
        realized, nll, distance = map(float, (row["realized_budget"], row["density_nll"], row["distance_m"]))
        hit = int(row["hit"])
        assert budget in BUDGETS and (method, budget) not in paired[key], key
        assert row["view"] == "XYZ" and row["energy_band"] == canonical[key]["energy_band"], key
        assert np.isfinite((nll, distance)).all() and distance >= 0 and hit in (0, 1), key
        assert not hit or distance < 1e-10, key
        point = coordinates[key]
        if site == "6306":
            assert 0 <= realized - budget <= max_cell / volume + 1e-12, key
        else:
            cells = floor(n_cells * budget)
            assert realized == cells / n_cells and float(row["selected_m3"]) == cells * max_cell, key
            assert point == tuple(float(row[col]) for col in ("x_m", "y_m", "z_m")), key
            assert grid_indices(point, edges) == tuple(int(row[col]) for col in ("ix", "iy", "iz")), key
        paired[key][method, budget] = (nll, hit, distance)
        table.append(dict(
            site=site, **dict(zip(KEY, key, strict=True)), x_m=point[0], y_m=point[1], z_m=point[2],
            energy_band=int(row["energy_band"]), method=method, budget=budget, realized_budget=realized,
            density_nll=nll, hit=hit, distance_m=distance,
        ))
    assert paired.keys() == canonical.keys()
    max_mix_error = 0.0
    expected_scores = {(method, budget) for method in METHODS for budget in BUDGETS}
    for key, metrics in paired.items():
        assert metrics.keys() == expected_scores, key
        for method in METHODS:
            nll, hit, distance = np.asarray([metrics[method, budget] for budget in BUDGETS]).T
            assert np.ptp(nll) < 1e-12 and np.all(np.diff(hit) >= 0) and np.all(np.diff(distance) <= 1e-10), (key, method)
        recent = metrics["recent", BUDGETS[0]][0]
        for mixture, long in (("face_mix", "face_long"), ("fixed_mix", "fixed_long")):
            long_nll = metrics[long, BUDGETS[0]][0]
            expected = -np.logaddexp(np.log(0.75) - recent, np.log(0.25) - long_nll)
            max_mix_error = max(max_mix_error, abs(metrics[mixture, BUDGETS[0]][0] - expected))
    assert max_mix_error < 1e-9, (site, max_mix_error)
    audit = {
        "volume_m3": volume, "grid_cells": n_cells, "event_keys": len(paired), "score_rows": len(table),
        "missing_target_report_days": 0, "max_nll_error_in_linear_mixtures": max_mix_error,
    }
    table.sort(key=lambda row: (
        row["date"], int(row["source_row"]), row["event_id"], tuple(METHODS).index(row["method"]), row["budget"],
    ))
    return paired, table, audit


def summarize(site, pairs):
    rng = np.random.default_rng(SEED)
    summary, density_pairs, budget_pairs = [], [], []
    for split, (start, end, n_expected) in SPLITS[site].items():
        events = [key for key in sorted(pairs) if key[0] == split]
        assert len(events) == n_expected
        num_days = len({key[1] for key in events})
        months = np.arange(np.datetime64(start[:7]), np.datetime64(end[:7]) + 1)
        month_index = {str(month): i for i, month in enumerate(months)}
        ids = [month_index[key[1][:7]] for key in events]
        counts = np.bincount(ids, minlength=len(months))
        active_months = counts > 0
        draws = rng.integers(len(months), size=(N_DRAWS, len(months)))
        denominators = counts[draws].sum(axis=1)
        valid = denominators > 0
        cohort = dict(site=site, split=split, events=n_expected, event_days=num_days,
                      calendar_days=(date.fromisoformat(end) - date.fromisoformat(start)).days + 1,
                      event_months=int(active_months.sum()), calendar_months=len(months))
        for method in METHODS:
            for budget in BUDGETS:
                nll, hit, distance = np.asarray([pairs[key][method, budget] for key in events]).T
                summary.append(dict(**cohort, method=method, budget=budget, density_nll=float(nll.mean()),
                                    hits=int(hit.sum()), hit_rate=float(hit.mean()), mean_distance_m=float(distance.mean())))
        for left, right in CONTRASTS:
            contrast = dict(**cohort, method=left, reference=right)
            diffs = np.asarray([pairs[key][left, BUDGETS[0]][0] - pairs[key][right, BUDGETS[0]][0] for key in events])
            sums = np.bincount(ids, weights=diffs, minlength=len(months))
            lo, hi, loo_min, loo_max = None, None, None, None
            if active_months.sum() >= 2:
                sampled_means = sums[draws[valid]].sum(axis=1) / denominators[valid]
                lo, hi = map(float, np.quantile(sampled_means, (0.025, 0.975)))
                loo = (diffs.sum() - sums[active_months]) / (n_expected - counts[active_months])
                loo_min, loo_max = float(loo.min()), float(loo.max())
            density_pairs.append(dict(**contrast, delta_density_nll=float(diffs.mean()), q025=lo, q975=hi,
                                      leave_one_month_min=loo_min, leave_one_month_max=loo_max,
                                      valid_draws=int(valid.sum()) if lo is not None else 0))
            for budget in BUDGETS:
                hit = np.array([pairs[key][left, budget][1] - pairs[key][right, budget][1] for key in events])
                budget_pairs.append(dict(**contrast, budget=budget, net_hits=int(hit.sum()),
                                         gained=int((hit > 0).sum()), lost=int((hit < 0).sum())))
    return summary, density_pairs, budget_pairs


def write_report(summary, density_pairs, budget_pairs):
    by_method = {
        (r["site"], r["method"], r["budget"]): r for r in summary if r["split"] == "evaluation"
    }
    by_pair = {
        (r["site"], r["method"], r["reference"]): r for r in density_pairs if r["split"] == "evaluation"
    }
    lines = [
        "# 两工作面长期 KDE 坐标表示消融",
        "",
        "两工作面均沿用各自验证期锁定的历史 A+B KDE 带宽。近期等权场取前九个自然日，"
        "长期固定场和相对场共用该矿的训练期 C+D 事件。相对场沿 X 按目标日和历史事件日"
        "各自前两日报的累计进尺差平移核中心。两个融合场均使用 75% 近期与 25% 长期的概率质量。"
        "6306 的 25% 权重来自既有验证选择，在 1208 直接沿用。评分在各自 XYZ 域内按同一日期、"
        "源行、事件 ID 和连续 XYZ 配对。",
        "",
        "6306 使用 513 个训练事件，2022 年验证 36 个事件，2023-01-01 至 2024-01-18 历史评价 139 个事件"
        "（107 个事件日、9 个有事件月）。1208 使用 83 个经过既有试点队列核验的本地训练事件，"
        "2023 年 3 月验证 56 个事件，2023 年 4–7 月历史评价 105 个事件"
        "（120 个合格日中 65 个事件日、4 个有事件月，105 条均为 C 级）。"
        "两矿目标事件的 D−2 锚点齐备，实际历史发布时间待核实。",
        "",
        "## 历史评价短表",
        "",
        "命中列依次为 1%、2.5%、5%、10% 真体积预算。各矿方法共用稳定排序和当地的整格规则。"
        "6306 选到首次达到预算的整格，1208 选择不超过预算的整格，实际体积距名义预算至多一个体素。",
        "",
        "| 方法 | 6306 NLL，40/80 m | 6306 命中（/139） | 1208 NLL，40/5 m | 1208 命中（/105） |",
        "|---|---:|---|---:|---|",
    ]
    for method, label in METHODS.items():
        fields = []
        for site in SPLITS:
            budgets = [by_method[site, method, budget] for budget in BUDGETS]
            hits = " / ".join(str(row["hits"]) for row in budgets)
            fields.extend((f"{budgets[0]['density_nll']:.4f}", hits))
        lines.append(f"| {label} | " + " | ".join(fields) + " |")

    lines.extend([
        "", "下表给出同事件平均 NLL 差及月块 95% 区间。10,000 次整月重抽包含零事件月，"
        "按事件数加权，舍弃空样本。1208 的区间描述四个历史评价月的变化。", "",
        "| 比较（前者减后者） | 6306 | 1208 |", "|---|---:|---:|",
    ])
    for left, right in CONTRASTS:
        estimates = []
        for site in SPLITS:
            row = by_pair[site, left, right]
            estimates.append(f"{row['delta_density_nll']:+.4f} [{row['q025']:+.4f}, {row['q975']:+.4f}]")
        lines.append(f"| {METHODS[left]} − {METHODS[right]} | " + " | ".join(estimates) + " |")

    for site in SPLITS:
        main = by_pair[site, "face_mix", "fixed_mix"]
        hits = [r for r in budget_pairs if r["site"] == site and r["split"] == "evaluation"
                and (r["method"], r["reference"]) == CONTRASTS[0]]
        changes = "、".join(f"{r['gained']}/{r['lost']}" for r in hits)
        lines.append(
            f"\n{site} 逐一删有事件月的主差范围为 [{main['leave_one_month_min']:+.4f}, "
            f"{main['leave_one_month_max']:+.4f}]。相对固定坐标融合，四档预算的新增/丢失命中依次为 {changes}。"
        )

    east, west = (by_pair[site, "face_mix", "fixed_mix"] for site in SPLITS)
    east_recent, west_recent = (by_pair[site, "face_mix", "recent"] for site in SPLITS)
    replay_statement = (
        "6306 和 1208 两段历史回放中，相对融合减固定融合的配对密度 NLL 差分别为 "
        f"{east['delta_density_nll']:+.4f} 和 {west['delta_density_nll']:+.4f}。"
    )
    if east["leave_one_month_max"] < 0 and west["leave_one_month_max"] < 0:
        replay_statement += "两段回放在逐一删月后均保持同一改善方向。"
    lines.extend([
        "",
        "## 主论文可用表述",
        "",
        "> 在各工作面验证期锁定的历史 KDE 带宽下，固定近期场、长期训练样本、带宽及 75/25 融合权重，"
        "仅将长期核中心由矿区固定坐标改为工作面相对坐标。"
        f"{replay_statement}相对融合比各矿近期等权的 NLL 差分别为 "
        f"{east_recent['delta_density_nll']:+.4f} 和 {west_recent['delta_density_nll']:+.4f}。",
        "",
        "在《实验与软件修订稿》第 4.3.3 节“与同一事件目录历史热点的逐项比较”末、"
        "表 B.2 的验证限制之后，加入 6306 五臂对照及主差。1208 对照放在第 5.5.1 节"
        "“本地模型的空间定位对照”表 5.5 之后，注明本轮为近期／长期 KDE 融合。"
        "引用第 4.6 节表 4.4 的冻结 T 前两日报替代组作为另一项空间对照。"
        "表中 T 沿用三个曾使用目标日推进实绩训练的冻结权重，回答输入可用性问题。"
        "逐一删月范围可沿用第 4.7.3 节的表述。",
        "",
        "两矿评价日期均曾查阅，结论限于各自既有事件队列的条件空间历史回放。各矿绝对 NLL 分别解释。"
        "1208 使用描述性矩形域，SOS 垂向联测待核，直接日报累计进尺有回跳。"
        "上述结果的适用范围为同样本反事实坐标对照。独立样本泛化、现场报警命中保证、"
        "75/25 普遍优于近期 KDE 或冻结 T，以及 D−2 日报的实况可用性均超出本实验的证据范围。",
        "",
        "## CPU 复现",
        "",
        "从本路线专用目录依次执行。输入审计保存两阶段的文件哈希，"
        "逐事件 CSV、五臂汇总、NLL 配对和预算配对保留两期结果。",
        "",
        "~~~powershell",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_kde_coordinate_1208.py",
        "& D:/ProgramData/miniconda3/envs/env2/python.exe -B run_kde_coordinate_ablation.py",
        "~~~",
    ])
    name = "主论文短表.md"
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return name


def main():
    inputs = (
        Path(__file__), OUT / "实验方案.md", ROOT / "run_kde_coordinate_1208.py", OUT / "1208_input_audit.json",
        OUT / "1208_event_metrics.csv", EAST_ARCHIVE / "event_metrics.csv", EAST_ARCHIVE / "completion.json",
        WEST_ARCHIVE / "event_metrics.csv", WEST_ARCHIVE / "protocol.json", WEST_ARCHIVE / "daily_trace.csv",
        WEST_ARCHIVE / "training_events.csv", EAST_KEYS, WEST_COHORT, SELECTION_EAST, SELECTION_WEST,
        FUSION / "selection.json", FUSION / "target_support.csv", LONG_PRIORS / "protocol.json",
        EAST / "config/domain.json", WEST / "config/spatial_pilot.json", SPATIAL_MODULE,
        EAST / "data/source/events_local.csv", WEST / "data/source/events_local.csv",
    )
    input_hashes = {path.relative_to(ROOT.parent).as_posix(): sha(path) for path in inputs}
    match_selection()
    east = [row for row in csv_rows(EAST_ARCHIVE / "event_metrics.csv") if row["method"] in ARCHIVE_NAMES["6306"]]
    west = csv_rows(OUT / "1208_event_metrics.csv")
    assert {row["method"] for row in west} == ARCHIVE_NAMES["1208"].keys()
    verify_archives(east, west)

    scoring, all_summaries, all_density, all_budgets, audit_by_site = [], [], [], [], {}
    for site, data in (("6306", east), ("1208", west)):
        paired, scores, checks = audit_scores(site, data)
        summary, density_pairs, budget_pairs = summarize(site, paired)
        scoring.extend(scores)
        all_summaries.extend(summary)
        all_density.extend(density_pairs)
        all_budgets.extend(budget_pairs)
        audit_by_site[site] = checks

    assert input_hashes == {path.relative_to(ROOT.parent).as_posix(): sha(path) for path in inputs}
    outputs = {
        "event_metrics.csv": scoring,
        "site_metrics.csv": all_summaries,
        "paired_nll.csv": all_density,
        "paired_budget.csv": all_budgets,
    }
    for file, table in outputs.items():
        write_csv(file, table)
    report = write_report(all_summaries, all_density, all_budgets)
    audit = {
        "status": "completed_and_verified",
        "device": "cpu",
        "source_sha256": input_hashes,
        "output_sha256": {file: sha(OUT / file) for file in (*outputs, report)},
        "scoring_checks": audit_by_site,
        "bootstrap": {"draws": N_DRAWS, "seed": SEED, "rng_order_per_site": list(SPLITS["6306"])},
        "retained_1208_archive_rows_exactly_matched": 1932,
        "historical_evaluation": True,
    }
    (OUT / "input_audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for row in all_density:
        if row["split"] == "evaluation" and (row["method"], row["reference"]) == CONTRASTS[0]:
            print(f"{row['site']}: {row['delta_density_nll']:+.6f} "
                  f"[{row['q025']:+.6f}, {row['q975']:+.6f}] "
                  f"leave-one-month [{row['leave_one_month_min']:+.6f}, {row['leave_one_month_max']:+.6f}]")


if __name__ == "__main__":
    main()
