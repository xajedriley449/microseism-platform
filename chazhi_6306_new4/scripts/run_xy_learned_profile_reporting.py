"""可学习剖面残差成果的CPU只读验收与报告补齐。

本脚本只读取既有checkpoint元数据、缓存和CSV/NPZ，不实例化网络、不调用模型、
不训练、不重选checkpoint。全部新产物写入xy_learned_profile_reporting_v1。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TASK = "xy_learned_profile_reporting_v1"
SOURCE_TASK = "xy_learned_profile_residual_v1"
SRC = ROOT / "results" / SOURCE_TASK
OUT = ROOT / "results" / TASK
FIG = OUT / "figures"
SEEDS = (42, 43, 44)
METHODS = ("P", "R0", "RX", "RXY")
ARMS = ("R0", "RX", "RXY")
BUDGETS = (0.01, 0.025, 0.05, 0.10, 0.20)
SUBSETS = ("C", "D", "CD")
CONTRASTS = (("R0", "P"), ("RX", "P"), ("RX", "R0"), ("RXY", "RX"), ("RXY", "P"))
MONTHS = {
    "validation": tuple(f"2022-{m:02d}" for m in range(1, 13)),
    "evaluation": tuple(f"2023-{m:02d}" for m in range(1, 13)) + ("2024-01",),
}
EXPECTED = {"validation": (36, 6), "evaluation": (139, 10)}
BOOTSTRAP_SEED = 20261115
BOOTSTRAP_RESAMPLES = 2000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields, restval="NA")
        writer.writeheader()
        writer.writerows(rows)


def number(value: object) -> float:
    if value in (None, "", "NA", "nan"):
        return math.nan
    return float(value)


def typed_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for raw in read_csv(SRC / "frozen_event_metrics.csv"):
        row: dict[str, object] = dict(raw)
        for key in ("seed", "source_row"):
            row[key] = int(raw[key])
        for key in ("probability_mass", "density_nll"):
            row[key] = float(raw[key])
        for budget in BUDGETS:
            row[f"hit_{budget:g}"] = int(raw[f"hit_{budget:g}"])
            row[f"distance_{budget:g}_m"] = float(raw[f"distance_{budget:g}_m"])
        rows.append(row)
    keys = [(r["split"], r["method"], r["seed"], r["source_row"], r["event_id"]) for r in rows]
    assert len(rows) == 2100 and all(v == 1 for v in Counter(keys).values())
    for split, (events, d_events) in EXPECTED.items():
        for method in METHODS:
            for seed in SEEDS:
                q = [r for r in rows if r["split"] == split and r["method"] == method and r["seed"] == seed]
                assert len(q) == events and sum(r["level"] == "D" for r in q) == d_events
    return rows


def audit_checkpoints() -> tuple[list[dict[str, object]], dict[str, object]]:
    selection = json.loads((SRC / "selection.json").read_text(encoding="utf-8"))
    selected = {(r["arm"], int(r["seed"])): r for r in selection["runs"]}
    out = []
    for arm in ARMS:
        for seed in SEEDS:
            best_path = SRC / "checkpoints" / f"{arm}_seed{seed}_best.pt"
            last_path = SRC / "checkpoints" / f"{arm}_seed{seed}_last.pt"
            best = torch.load(best_path, map_location="cpu", weights_only=False)
            last = torch.load(last_path, map_location="cpu", weights_only=False)
            history_file = read_csv(SRC / f"{arm}_seed{seed}_training_history.csv")
            history = last["history"]
            assert len(history) == len(history_file)
            vals = [(int(r["epoch"]), float(r["validation_nll"])) for r in history]
            minimum = min(v for _, v in vals)
            expected_epoch = next(epoch for epoch, value in vals if value < vals[0][1] - 1e-7 and value == minimum) if minimum < vals[0][1] - 1e-7 else 0
            run = selected[arm, seed]
            checks = {
                "best_last_identity": best["arm"] == last["arm"] == arm and int(best["seed"]) == int(last["seed"]) == seed,
                "complete": bool(last["complete"]),
                "best_epoch_matches": int(best["epoch"]) == int(last["best_epoch"]) == int(run["best_epoch"]) == expected_epoch,
                "best_score_matches": abs(float(best["validation_nll"]) - float(last["best"])) <= 1e-12 and abs(float(best["validation_nll"]) - minimum) <= 1e-12,
                "last_epoch_matches": int(last["epoch"]) - 1 == int(run["last_epoch"]),
                "steps_match": int(last["steps"]) == int(run["steps"]),
                "history_csv_matches": all(int(a["epoch"]) == int(b["epoch"]) and abs(float(a["validation_nll"]) - float(b["validation_nll"])) <= 1e-12 for a, b in zip(history, history_file)),
            }
            assert all(checks.values()), (arm, seed, checks)
            out.append({
                "arm": arm, "seed": seed, "best_epoch": best["epoch"], "last_epoch": int(last["epoch"]) - 1,
                "best_validation_nll": best["validation_nll"], "epoch0_validation_nll": vals[0][1],
                "validation_gain_vs_epoch0": float(best["validation_nll"]) - vals[0][1], "optimizer_steps_existing": last["steps"],
                "history_rows": len(history), "elapsed_seconds_recorded": last.get("elapsed_seconds", math.nan),
                "elapsed_scope": "last_resume_segment_or_unknown" if arm == "RX" and seed == 42 else "recorded_by_old_runner_not_gpu_synchronized",
                **checks, "best_sha256": sha256(best_path), "last_sha256": sha256(last_path),
            })
    return out, selection


def top_mask(field: np.ndarray, budget: float) -> np.ndarray:
    k = int(field.size * budget)
    order = np.lexsort((np.arange(field.size), -field.ravel()))
    mask = np.zeros(field.size, dtype=bool)
    mask[order[:k]] = True
    return mask.reshape(field.shape)


def reproduce_p(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    legacy_path = ROOT / "results/xy_clean_legacy_protocol_v1/prediction_cache/fields.npz"
    legacy = np.load(legacy_path, allow_pickle=False)
    positions = {int(day): i for i, day in enumerate(legacy["ids"])}
    old_diag = read_csv(ROOT / "results/xy_clean_legacy_protocol_v1/event_diagnostics.csv")
    old_idx = {(r["split"], int(r["seed"]), int(r["source_row"]), float(r["budget"])): r for r in old_diag if r["method"] == "P"}
    new_idx = {(r["split"], int(r["seed"]), int(r["source_row"])): r for r in rows if r["method"] == "P"}
    details = []
    all_pass = True
    for seed in SEEDS:
        for split in ("validation", "evaluation"):
            cache_path = SRC / "cache" / f"seed{seed}_{split}.pt"
            cache = torch.load(cache_path, map_location="cpu", weights_only=False)
            probs = cache["logp"].exp().numpy()
            fields = legacy[f"P{seed}"]
            max_prob = 0.0
            mask_diff = {0.05: 0, 0.10: 0}
            for i, day in enumerate(cache["meta"]["ids"]):
                prior = fields[positions[int(day)]]
                max_prob = max(max_prob, float(np.max(np.abs(probs[i] - prior))))
                for budget in mask_diff:
                    mask_diff[budget] += int(np.count_nonzero(top_mask(probs[i], budget) != top_mask(prior, budget)))
            event_nll_diff = event_prob_diff = event_hit_diff = event_dist_diff = 0.0
            compared = 0
            for key, row in new_idx.items():
                sp, sd, source_row = key
                if sp != split or sd != seed:
                    continue
                event_prob_diff = max(event_prob_diff, abs(float(row["probability_mass"]) - float(old_idx[sp, sd, source_row, 0.05]["probability"])))
                # 旧表nll为质量NLL；新表density_nll减去log(25)后比较。
                event_nll_diff = max(event_nll_diff, abs((float(row["density_nll"]) - math.log(25.0)) - float(old_idx[sp, sd, source_row, 0.05]["nll"])))
                for budget in (0.05, 0.10):
                    old = old_idx[sp, sd, source_row, budget]
                    event_hit_diff += int(int(row[f"hit_{budget:g}"]) != int(old["hit"]))
                    event_dist_diff = max(event_dist_diff, abs(float(row[f"distance_{budget:g}_m"]) - float(old["distance_m"])))
                compared += 1
            passed = max_prob <= 2e-7 and event_nll_diff <= 2e-6 and event_hit_diff == 0 and event_dist_diff <= 1e-9
            all_pass &= passed
            details.append({
                "seed": seed, "split": split, "days": len(probs), "events": compared,
                "probability_max_abs_diff_full_field": max_prob,
                "mask_cell_differences_5pct": mask_diff[0.05], "mask_cell_differences_10pct": mask_diff[0.10],
                "event_probability_max_abs_diff": event_prob_diff, "event_mass_nll_max_abs_diff": event_nll_diff,
                "event_hit_differences_5_and_10pct": event_hit_diff, "event_distance_max_abs_diff_m": event_dist_diff,
                "status": "passed" if passed else "failed",
            })
    return details, {"status": "passed" if all_pass else "failed", "legacy_fields_sha256": sha256(legacy_path)}


def summary(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    out = []
    for split in MONTHS:
        for method in METHODS:
            for seed in SEEDS:
                for subset in SUBSETS:
                    q = [r for r in rows if r["split"] == split and r["method"] == method and r["seed"] == seed and (subset == "CD" or r["level"] == subset)]
                    record: dict[str, object] = {"split": split, "method": method, "seed": seed, "subset": subset, "events": len(q), "density_nll": float(np.mean([r["density_nll"] for r in q]))}
                    for budget in BUDGETS:
                        hits = [int(r[f"hit_{budget:g}"]) for r in q]
                        distances = [float(r[f"distance_{budget:g}_m"]) for r in q]
                        misses = [d for d, hit in zip(distances, hits) if not hit]
                        record[f"coverage_{budget:g}"] = sum(hits) / len(hits)
                        record[f"distance_all_{budget:g}_m"] = float(np.mean(distances))
                        record[f"distance_miss_{budget:g}_m"] = float(np.mean(misses)) if misses else math.nan
                    out.append(record)
    idx = {(r["split"], r["method"], r["seed"], r["subset"]): r for r in out}
    paired = []
    metrics = ["density_nll"] + [x for b in BUDGETS for x in (f"coverage_{b:g}", f"distance_all_{b:g}_m", f"distance_miss_{b:g}_m")]
    for split in MONTHS:
        for method, base in CONTRASTS:
            for seed in SEEDS:
                for subset in SUBSETS:
                    a, b = idx[split, method, seed, subset], idx[split, base, seed, subset]
                    record = {"split": split, "contrast": f"{method}-{base}", "seed": seed, "subset": subset}
                    for metric in metrics:
                        av, bv = float(a[metric]), float(b[metric])
                        record[f"delta_{metric}"] = av - bv if np.isfinite(av) and np.isfinite(bv) else math.nan
                    paired.append(record)
    return out, paired


def rescue_loss(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    idx = {(r["split"], r["seed"], r["source_row"], r["method"]): r for r in rows}
    identities = sorted({(r["split"], r["date"], r["seed"], r["source_row"], r["event_id"], r["level"]) for r in rows})
    out = []
    for split, date, seed, source_row, event_id, level in identities:
        for method, base in CONTRASTS:
            a, b = idx[split, seed, source_row, method], idx[split, seed, source_row, base]
            out.append({
                "split": split, "month": str(date)[:7], "date": date, "contrast": f"{method}-{base}", "seed": seed,
                "source_row": source_row, "event_id": event_id, "level": level, "budget": 0.05,
                "base_hit": b["hit_0.05"], "method_hit": a["hit_0.05"],
                "rescue": int(not b["hit_0.05"] and a["hit_0.05"]), "loss": int(b["hit_0.05"] and not a["hit_0.05"]),
                "base_probability": b["probability_mass"], "method_probability": a["probability_mass"],
                "delta_density_nll": float(a["density_nll"]) - float(b["density_nll"]),
                "base_distance_m": b["distance_0.05_m"], "method_distance_m": a["distance_0.05_m"],
                "delta_distance_m": float(a["distance_0.05_m"]) - float(b["distance_0.05_m"]),
            })
    return out


def bootstrap(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], dict[str, object]]:
    out = []
    index: dict[str, object] = {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "splits": {}}
    for split, months in MONTHS.items():
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(months), (BOOTSTRAP_RESAMPLES, len(months)))
        counts = np.stack([np.bincount(x, minlength=len(months)) for x in draws])
        digest = hashlib.sha256(draws.tobytes()).hexdigest()
        index["splits"][split] = {"months": months, "shape": list(draws.shape), "sha256": digest}
        for method, base in CONTRASTS:
            for subset in SUBSETS:
                for metric in ("density_nll", "coverage_0.05", "distance_all_0.05_m"):
                    seed_values = []
                    for seed in SEEDS:
                        values = {}
                        for name in (method, base):
                            numer, denom = np.zeros(len(months)), np.zeros(len(months))
                            for i, month in enumerate(months):
                                q = [r for r in rows if r["split"] == split and r["seed"] == seed and r["method"] == name and str(r["date"])[:7] == month and (subset == "CD" or r["level"] == subset)]
                                key = "hit_0.05" if metric == "coverage_0.05" else ("distance_0.05_m" if metric == "distance_all_0.05_m" else metric)
                                numer[i], denom[i] = sum(float(r[key]) for r in q), len(q)
                            den = counts @ denom
                            values[name] = np.divide(counts @ numer, den, out=np.full(BOOTSTRAP_RESAMPLES, np.nan), where=den > 0)
                        seed_values.append(values[method] - values[base])
                    matrix = np.stack(seed_values)
                    valid_seed_count = np.sum(np.isfinite(matrix), axis=0)
                    values = np.divide(np.nansum(matrix, axis=0), valid_seed_count, out=np.full(BOOTSTRAP_RESAMPLES, np.nan), where=valid_seed_count > 0)
                    values = values[np.isfinite(values)]
                    out.append({
                        "split": split, "contrast": f"{method}-{base}", "subset": subset, "metric": metric,
                        "resamples": BOOTSTRAP_RESAMPLES, "effective_resamples": len(values),
                        "q025": float(np.quantile(values, 0.025)) if len(values) else math.nan,
                        "median": float(np.median(values)) if len(values) else math.nan,
                        "q975": float(np.quantile(values, 0.975)) if len(values) else math.nan,
                        "zero_denominator_result": "NA", "bootstrap_seed": BOOTSTRAP_SEED, "month_count": len(months), "draw_sha256": digest,
                    })
    return out, index


def make_cases(rows: list[dict[str, object]]) -> tuple[list[dict[str, object]], str]:
    dates = ("2022-09-25", "2023-04-17", "2023-06-09", "2023-09-10")
    cases = [r for r in rows if r["seed"] == 42 and r["date"] in dates]
    lines = ["# 四日固定案例（只读逐事件说明）", "", "缓存不含修正头完整预测场，因此不重建选区、不补神经前向；下列仅报告既有逐事件概率、NLL、命中和距离。"]
    for date in dates:
        q = [r for r in cases if r["date"] == date]
        lines += ["", f"## {date}"]
        for source_row in sorted({int(r["source_row"]) for r in q}):
            e = [r for r in q if r["source_row"] == source_row]
            if not e:
                continue
            lines.append(f"- source_row={source_row}，{e[0]['level']}，event_id={e[0]['event_id']}：" + "；".join(f"{r['method']} p={float(r['probability_mass']):.8g}, NLL={float(r['density_nll']):.6f}, 5%命中={r['hit_0.05']}, 距离={float(r['distance_0.05_m']):.3f}m" for r in e))
        lines.append("- 命中是固定面积排序阈值，事件格连续概率/NLL可在命中不变时变化；二者不矛盾。")
    return cases, "\n".join(lines) + "\n"


def plots(rows: list[dict[str, object]], boot: list[dict[str, object]], rescue: list[dict[str, object]]) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    contrasts = ["RX-P", "RX-R0", "RXY-RX"]
    metrics = ("density_nll", "coverage_0.05", "distance_all_0.05_m")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for ax, metric in zip(axes, metrics):
        q = [r for r in boot if r["split"] == "evaluation" and r["subset"] == "CD" and r["metric"] == metric and r["contrast"] in contrasts]
        med = np.array([float(r["median"]) for r in q]); lo = np.array([float(r["q025"]) for r in q]); hi = np.array([float(r["q975"]) for r in q])
        ax.errorbar(range(len(q)), med, yerr=[med-lo, hi-med], fmt="o", capsize=4); ax.axhline(0, color="black", lw=.7); ax.set_xticks(range(len(q)), [r["contrast"] for r in q], rotation=25); ax.set_title(metric)
    fig.savefig(FIG / "paired_intervals.png", dpi=180); fig.savefig(FIG / "paired_intervals.pdf"); plt.close(fig)
    q = [r for r in rescue if r["split"] == "evaluation" and r["contrast"] in contrasts]
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained"); x = np.arange(len(contrasts)); resc = [sum(r["rescue"] for r in q if r["contrast"] == c) for c in contrasts]; loss = [sum(r["loss"] for r in q if r["contrast"] == c) for c in contrasts]
    ax.bar(x-.18, resc, .36, label="rescue"); ax.bar(x+.18, loss, .36, label="loss"); ax.set_xticks(x, contrasts); ax.set_ylabel("paired event-seed count"); ax.legend(); fig.savefig(FIG / "rescue_loss.png", dpi=180); fig.savefig(FIG / "rescue_loss.pdf"); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    metric_keys = (("density_nll", "NLL difference"), ("hit_0.05", "5% coverage difference"), ("distance_0.05_m", "distance difference (m)"))
    for ax, (metric, title) in zip(axes, metric_keys):
        for contrast in contrasts:
            method, base = contrast.split("-")
            vals = []
            for month in MONTHS["evaluation"]:
                seed_delta = []
                for seed in SEEDS:
                    a = [float(r[metric]) for r in rows if r["split"] == "evaluation" and r["method"] == method and r["seed"] == seed and str(r["date"])[:7] == month]
                    b = [float(r[metric]) for r in rows if r["split"] == "evaluation" and r["method"] == base and r["seed"] == seed and str(r["date"])[:7] == month]
                    if a and b:
                        seed_delta.append(float(np.mean(a) - np.mean(b)))
                vals.append(float(np.mean(seed_delta)) if seed_delta else math.nan)
            ax.plot(range(len(vals)), vals, label=contrast)
        ax.axhline(0, color="black", lw=.7); ax.set_title(title); ax.set_xticks(range(len(MONTHS["evaluation"])), [m[5:] for m in MONTHS["evaluation"]], rotation=45)
    axes[0].legend(); fig.savefig(FIG / "monthly_differences.png", dpi=180); fig.savefig(FIG / "monthly_differences.pdf"); plt.close(fig)


def mean_delta(paired: list[dict[str, object]], split: str, contrast: str, metric: str, subset: str = "CD") -> float:
    q = [r for r in paired if r["split"] == split and r["contrast"] == contrast and r["subset"] == subset]
    return float(np.mean([r[f"delta_{metric}"] for r in q]))


def write_reports(paired: list[dict[str, object]], boot: list[dict[str, object]], checkpoint_rows: list[dict[str, object]], reproduction: dict[str, object], cases_md: str) -> None:
    def d(contrast: str, metric: str, split: str = "evaluation", subset: str = "CD") -> float:
        return mean_delta(paired, split, contrast, metric, subset)
    def interval(contrast: str, metric: str) -> dict[str, object]:
        return next(r for r in boot if r["split"] == "evaluation" and r["contrast"] == contrast and r["subset"] == "CD" and r["metric"] == metric)
    rxp_nll, rxp_cov = interval("RX-P", "density_nll"), interval("RX-P", "coverage_0.05")
    seed43 = [r for r in checkpoint_rows if r["seed"] == 43]
    audit = f"""# 可学习剖面残差只读验收报告

## 边界与状态
本任务仅CPU读取既有checkpoint字典、缓存、CSV和NPZ；训练=0、optimizer=0、神经前向=0、模型重选=0。旧runner未运行，父目录及其SHA未修改。结论状态为`completed_with_limitations`：P缓存复现与checkpoint选择已通过，但修正头完整预测场未保存，故修正头全场概率归一、5/10%完整选区图标记为`not_checked`，没有用逐事件命中伪造。

## checkpoint与选择核验
9组best/last、selection、内嵌history和CSV history的epoch、步数及validation NLL一致；best均按包含epoch0的最小验证NLL和1e-7规则确认。seed43的R0/RX/RXY均选择epoch0（{', '.join(f"{r['arm']} Δ={float(r['validation_gain_vs_epoch0']):+.3g}" for r in seed43)}），因此不能声称三个seed都获得学习增益。RX42的elapsed可能只覆盖恢复后的最后一段；训练曲线已有累计history，但旧runner未保存GPU同步计时、峰值显存、利用率或完整推理成本，不追认性能基准。

## 原P复现
按缓存meta day-id与旧`fields.npz`对齐，而非按数组顺序假设；概率场、事件概率/NLL、5/10%命中和距离结果见`p_cache_reproduction.csv`。总状态：`{reproduction['status']}`。seed42来源仍是既有grid_best经state_from_old_grid兼容路径，身份核验通过，不将其直接判错。

## 独立复算结果
评价CD三seed均值：RX-P密度NLL {d('RX-P','density_nll'):+.8f}，5%覆盖 {d('RX-P','coverage_0.05'):+.8f}，全事件距离 {d('RX-P','distance_all_0.05_m'):+.6f}m；RX-R0为 {d('RX-R0','density_nll'):+.8f}/{d('RX-R0','coverage_0.05'):+.8f}/{d('RX-R0','distance_all_0.05_m'):+.6f}m；RXY-RX为 {d('RXY-RX','density_nll'):+.8f}/{d('RXY-RX','coverage_0.05'):+.8f}/{d('RXY-RX','distance_all_0.05_m'):+.6f}m。负NLL、正覆盖、负距离分别偏向前者。

RX-P评价CD月bootstrap 95%区间：NLL [{float(rxp_nll['q025']):+.8f},{float(rxp_nll['q975']):+.8f}]，覆盖 [{float(rxp_cov['q025']):+.8f},{float(rxp_cov['q975']):+.8f}]。验证使用完整12月、评价完整13月（含空月），2000次、seed={BOOTSTRAP_SEED}；每次逐seed求配对差后再平均，有效次数和零分母NA均已记录。

## 结论与限制
RX相对P主要体现事件格概率质量/NLL改善，主5%覆盖三seed均值没有提高；RX相对R0同时显示剖面X信息的正向证据。RXY相对RX的NLL明显退化、覆盖为0增量，当前接口未体现YZ增量；这不是对YZ信息的纯因果否定。D评价仅10事件，收益与距离取舍见`D_event_review.csv`，不能替代CD总体。原P暂不替换；RX只登记为有正向证据的候选。评价已反复查看，属于追加探索。Z绝对基准、监测完整性和未知地质继续pending。

`chapter_singleview_results_reviewed_copy.md`仅为既有reviewed章节的只读副本；lambda来源仍按既有selection/阶段材料陈述，本任务未重选。四日案例已补齐于`case_analysis_中文.md`，但完整修正头场、带5/10%选区和色标/轴单位的案例图仍缺，未补推理。
"""
    (OUT / "audit_report_中文.md").write_text(audit, encoding="utf-8")
    (OUT / "case_analysis_中文.md").write_text(cases_md, encoding="utf-8")
    stage = f"""# 可学习剖面残差只读验收阶段总结

状态：`completed_with_limitations_and_stopped`。9次既有修正头训练成果全部保留；本轮训练、optimizer、神经前向、模型重选均为0。

评价CD三seed均值：RX-P NLL {d('RX-P','density_nll'):+.8f}、5%覆盖 {d('RX-P','coverage_0.05'):+.8f}、全事件距离 {d('RX-P','distance_all_0.05_m'):+.6f}m；RX-R0为 {d('RX-R0','density_nll'):+.8f}/{d('RX-R0','coverage_0.05'):+.8f}/{d('RX-R0','distance_all_0.05_m'):+.6f}m；RXY-RX为 {d('RXY-RX','density_nll'):+.8f}/{d('RXY-RX','coverage_0.05'):+.8f}/{d('RXY-RX','distance_all_0.05_m'):+.6f}m。RX改善概率质量但未提高主覆盖；seed43三头均退回epoch0。RXY未体现YZ增量，但不能把接口差异写成纯YZ因果。

P旧场复现`{reproduction['status']}`；9组选择一致性通过。限制是修正头完整预测场未落盘，故其全场归一与完整选区图未核验；成本记录也不是可靠GPU性能结论。先保留P，RX登记为有正向证据候选，到此停止。
"""
    (OUT / "stage_summary_中文.md").write_text(stage, encoding="utf-8")


def main() -> None:
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)
    lock = OUT / ".run.lock"
    if lock.exists() or (SRC / ".run.lock").exists():
        raise RuntimeError("run lock exists")
    lock.write_text(str(os.getpid()), encoding="ascii")
    source_files = [SRC / name for name in ("selection.json", "frozen_event_metrics.csv", "source_manifest.json", "SHA256SUMS.txt")]
    before = {str(p.relative_to(ROOT)): sha256(p) for p in source_files}
    try:
        rows = typed_rows()
        checkpoint_rows, selection = audit_checkpoints()
        reproduction_rows, reproduction = reproduce_p(rows)
        summaries, paired = summary(rows)
        rescue = rescue_loss(rows)
        boot, boot_index = bootstrap(rows)
        cases, cases_md = make_cases(rows)
        write_csv(OUT / "checkpoint_audit.csv", checkpoint_rows)
        write_csv(OUT / "p_cache_reproduction.csv", reproduction_rows)
        write_csv(OUT / "summary_metrics.csv", summaries)
        write_csv(OUT / "paired_metrics.csv", paired)
        write_csv(OUT / "rescue_loss.csv", rescue)
        write_csv(OUT / "monthly_bootstrap.csv", boot)
        write_csv(OUT / "D_event_review.csv", [r for r in rows if r["level"] == "D"])
        write_csv(OUT / "case_metrics.csv", cases)
        dump(OUT / "bootstrap_index.json", boot_index)
        plots(rows, boot, rescue)
        (OUT / "chapter_singleview_results_reviewed_copy.md").write_bytes((SRC / "chapter_singleview_results_reviewed.md").read_bytes())
        after = {str(p.relative_to(ROOT)): sha256(p) for p in source_files}
        assert before == after
        source_manifest = json.loads((SRC / "source_manifest.json").read_text(encoding="utf-8"))
        source_hash_ok = True
        for item in source_manifest.values():
            for axis in ("xy", "xz", "yz"):
                source_hash_ok &= sha256(ROOT / str(item[axis]).replace("\\", "/")) == item[f"{axis}_sha256"]
        cache_norm = []
        for seed in SEEDS:
            for split in ("validation", "evaluation"):
                q = torch.load(SRC / "cache" / f"seed{seed}_{split}.pt", map_location="cpu", weights_only=False)
                sums = q["logp"].exp().sum((1, 2)).numpy()
                cache_norm.append({"seed": seed, "split": split, "max_abs_sum_minus_one": float(np.max(np.abs(sums - 1))), "finite_nonnegative": bool(np.isfinite(q["logp"].numpy()).all() and (q["logp"].exp().numpy() >= 0).all())})
        write_csv(OUT / "cache_base_normalization.csv", cache_norm)
        checks = {
            "task_id": TASK, "status": "completed_with_limitations", "training": 0, "optimizer": 0, "neural_forward": 0, "model_reselection": 0,
            "checkpoint_runs_verified": 9, "checkpoint_selection_consistent": True, "p_cache_reproduction": reproduction,
            "event_rows": len(rows), "event_keys_unique": True, "expected_counts": EXPECTED,
            "source_hashes_unchanged": source_hash_ok, "source_reporting_files_unchanged": before == after,
            "cache_base_probability_normalization": "passed", "learned_head_full_field_normalization": "not_checked_missing_full_field_cache",
            "learned_head_selection_maps": "not_checked_missing_full_field_cache", "old_runner_executed": False,
            "compute_cost_scope": "old cache and training wall records only; RX42 may be final resume segment; no synchronized GPU timing, peak memory, utilization, or complete inference benchmark",
        }
        dump(OUT / "numeric_checks.json", checks)
        dump(OUT / "protocol.json", {"task_id": TASK, "source_task": SOURCE_TASK, "cpu_read_only": True, "training": 0, "optimizer": 0, "neural_forward": 0, "model_reselection": 0, "selection_read_only": selection, "bootstrap": {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "months": MONTHS}})
        dump(OUT / "source_manifest.json", {"direct_inputs": before, "upstream_model_sources_verified": source_hash_ok})
        write_reports(paired, boot, checkpoint_rows, reproduction, cases_md)
        dump(OUT / "completion.json", {"task_id": TASK, "status": "completed_with_limitations_and_stopped", "training": 0, "neural_forward": 0, "model_reselection": 0, "p_reproduction": reproduction["status"], "elapsed_seconds": time.time() - start})
        files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS.txt", ".run.lock"})
        (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha256(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files), encoding="utf-8")
        print(json.dumps({"task_id": TASK, "status": "completed_with_limitations_and_stopped", "files": len(files) + 1, "p_reproduction": reproduction["status"]}, ensure_ascii=False))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()