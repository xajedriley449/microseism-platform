"""冻结grid缓存与固定H_AB等面积配对检验；训练和神经前向均为0。"""
from __future__ import annotations

import calendar
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from domain_data import build_data
from xy_grid_ab_reference import (
    ab_reference, conditional_region_metrics, fixed_area_selection,
    month_bootstrap, rank_area, rectangle_distance, region_geometry, sha256,
)

TITLE = "逐格纯XY是否超过AB历史活动：冻结缓存等面积配对检验"
OUT = ROOT / "results/xy_grid_ab_reference_v1"
FIG = OUT / "figures"
PARENT = ROOT / "results/xy_hotspot_decoder_v1"
CACHE = PARENT / "prediction_cache/new_fields.npz"
CHECKPOINT = PARENT / "checkpoints/grid_best.pt"
SOURCE = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
PLAN = ROOT / ".ai-bridge/current-plan.md"
DIRECT = ROOT / "results/cd_xy_direct_ranker_v1/event_diagnostics.csv"
FACE = ROOT / "data/reference/mining_positions_calibrated.csv"
BUDGETS = (.01, .025, .05, .10, .20)
FIXED_DATES = ("2022-09-25", "2023-04-17", "2023-06-09", "2023-09-10")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = Path(str(path) + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def dump(path, value):
    temporary = Path(str(path) + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def months_between(start, end):
    result = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        result.append(f"{year:04d}-{month:02d}")
        month += 1
        year += (month - 1) // 12
        month = (month - 1) % 12 + 1
    return result


def protected_paths():
    paths = [SOURCE, DOMAIN, PLAN, CHECKPOINT, CACHE, PARENT / "cache_manifest.json", DIRECT]
    paths.extend(path for path in PARENT.rglob("*") if path.is_file())
    return sorted(set(paths))


def aggregate(rows, split, level, method, budget):
    selected = [r for r in rows if r["split"] == split and r["method"] == method
                and (level == "CD" or r["level"] == level)]
    tag = str(budget).replace(".", "p")
    distances = np.array([float(r[f"distance_{tag}"]) for r in selected])
    misses = np.array([not int(r[f"hit_{tag}"]) for r in selected])
    return {
        "split": split, "level": level, "method": method, "budget": budget,
        "aggregation_scope": "event_weighted", "events": len(selected),
        "xy_nll": float(np.mean([float(r["xy_nll"]) for r in selected])),
        "coverage": float(np.mean([int(r[f"hit_{tag}"]) for r in selected])),
        "coverage_lower": float(np.mean([int(r[f"hit_lower_{tag}"]) for r in selected])),
        "coverage_upper": float(np.mean([int(r[f"hit_upper_{tag}"]) for r in selected])),
        "distance_mean_m": float(distances.mean()), "distance_median_m": float(np.median(distances)),
        "distance_p90_m": float(np.percentile(distances, 90)),
        "miss_distance_mean_m": float(distances[misses].mean()) if misses.any() else "NA",
        "actual_area_m2": int(selected[0][f"actual_area_{tag}"]),
    }


def main():
    started = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(exist_ok=True)
    before = {str(p.relative_to(ROOT)): sha256(p) for p in protected_paths()}
    plan_hash = sha256(PLAN)
    protocol = {
        "title": TITLE, "plan_hash": plan_hash, "result_directory": str(OUT.relative_to(ROOT)),
        "model": "目标日计划逐格模型", "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "cache": str(CACHE.relative_to(ROOT)), "methods": ["grid", "H_AB"],
        "budgets": list(BUDGETS), "primary_budget": .05,
        "H_AB": "D-9..D-1 raw AB, float64 gaussian sigma16 cells, truncate4, constant0; 99% kernel + 1% area background",
        "training_runs": 0, "optimizer_steps": 0, "backward_calls": 0, "neural_forward_samples": 0,
    }
    dump(OUT / "protocol.json", protocol)
    dump(OUT / "source_cache_manifest.json", {"plan_hash": plan_hash, "protected_before": before})

    data = build_data()
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    if checkpoint.get("epoch") != 18:
        raise RuntimeError(f"grid checkpoint epoch不是18: {checkpoint.get('epoch')}")
    cache = np.load(CACHE)
    cache_ids = [int(v) for v in cache["ids"]]
    if len(cache_ids) != len(set(cache_ids)) or cache["grid"].shape != (len(cache_ids), *data.areas.shape):
        raise RuntimeError("grid缓存索引或形状不合法")
    cache_map = {idx: cache["grid"][j].astype(np.float64) for j, idx in enumerate(cache_ids)}
    required = sorted({int(i) for split in ("validation", "evaluation") for i in data.splits[split]
                       if data.counts[i, 2:4].sum() > 0} | {int(np.where(data.days == day)[0][0]) for day in FIXED_DATES})
    missing = sorted(set(required) - set(cache_ids))
    if missing:
        raise RuntimeError(f"冻结grid缓存缺少日期索引: {missing}")

    direct = {(r["split"], r["source_row"]): float(r["probability"])
              for r in read_csv(DIRECT) if r["method"] == "H_AB"}
    fields, selections, raw_history = {}, {}, {}
    direct_max_error = 0.0
    for idx in required:
        grid = cache_map[idx]
        if not np.isfinite(grid).all() or abs(grid.sum() - 1) > 2e-5:
            raise RuntimeError(f"grid缓存数值非法: {data.days[idx]}")
        hab, nonempty, raw = ab_reference(data.counts, idx, data.areas)
        fields[idx] = {"grid": grid / grid.sum(), "H_AB": hab}
        raw_history[idx] = {"nonempty": nonempty, "raw": raw}
        selections[idx] = {method: {budget: fixed_area_selection(prob, budget)
                                    for budget in BUDGETS} for method, prob in fields[idx].items()}

    rows = []
    geometry = []
    daily = []
    conditional_rows = []
    for split in ("validation", "evaluation"):
        for idx in [int(i) for i in data.splits[split] if data.counts[i, 2:4].sum() > 0]:
            region = selections[idx]["H_AB"][.20][0]
            grid5, ab5 = selections[idx]["grid"][.05][0], selections[idx]["H_AB"][.05][0]
            daily.append({
                "split": split, "date": data.days[idx], "ab_history_nonempty": int(raw_history[idx]["nonempty"]),
                "tv_grid_ab": float(.5 * np.abs(fields[idx]["grid"] - fields[idx]["H_AB"]).sum()),
                "overlap_5pct_m2": int((grid5 & ab5).sum() * 25),
                "union_5pct_m2": int((grid5 | ab5).sum() * 25),
            })
            for method, probability in fields[idx].items():
                geometry.append({"split": split, "date": data.days[idx], "method": method,
                                 **region_geometry(selections[idx][method][.05][0], probability)})
            for event in data.events[idx]:
                group, _, y, x, _, source_row, continuous_x, continuous_y, *_ = event
                if group < 2:
                    continue
                source_row = str(source_row)
                for method, probability in fields[idx].items():
                    row = {
                        "split": split, "month": str(data.days[idx])[:7], "date": data.days[idx],
                        "source_row": source_row, "level": "ABCD"[group], "method": method,
                        "probability": float(probability[y, x]),
                        "xy_nll": float(-np.log(max(probability[y, x], 1e-300))),
                        **rank_area(probability, y, x),
                    }
                    for budget in BUDGETS:
                        selected, lower, upper, _ = selections[idx][method][budget]
                        tag = str(budget).replace(".", "p")
                        row.update({
                            f"hit_{tag}": int(selected[y, x]), f"hit_lower_{tag}": int(lower[y, x]),
                            f"hit_upper_{tag}": int(upper[y, x]), f"actual_area_{tag}": int(selected.sum() * 25),
                            f"distance_{tag}": rectangle_distance(continuous_x, continuous_y, selected, data.x_edges, data.y_edges),
                        })
                    rows.append(row)
                    conditional = conditional_region_metrics(probability, region, y, x)
                    if raw_history[idx]["nonempty"]:
                        conditional_rows.append({
                            "split": split, "date": data.days[idx], "source_row": source_row,
                            "level": "ABCD"[group], "method": method, "in_H_AB_top20": int(region[y, x]),
                            "conditional_probability": conditional["conditional_probability"] if conditional else "NA",
                            "conditional_nll": conditional["conditional_nll"] if conditional else "NA",
                            "internal_rank_fraction": conditional["internal_rank_fraction"] if conditional else "NA",
                            "region_mass": conditional["region_mass"] if conditional else float(probability[region].sum()),
                        })
                    if method == "H_AB" and (split, source_row) in direct:
                        direct_max_error = max(direct_max_error, abs(float(probability[y, x]) - direct[(split, source_row)]))

    if len(rows) != 350 or len({(r["source_row"], r["method"]) for r in rows}) != 350:
        raise RuntimeError("逐事件配对不完整")
    write_csv(OUT / "event_diagnostics.csv", rows)
    write_csv(OUT / "region_geometry.csv", geometry)
    write_csv(OUT / "daily_similarity.csv", daily)
    write_csv(OUT / "conditional_region_events.csv", conditional_rows)

    metrics = [aggregate(rows, split, level, method, budget)
               for split in ("validation", "evaluation") for level in ("CD", "C", "D")
               for method in ("grid", "H_AB") for budget in BUDGETS]
    write_csv(OUT / "metrics_by_budget_level.csv", metrics)
    monthly = []
    for split in ("validation", "evaluation"):
        months = months_between(date(2022, 1, 1), date(2022, 12, 31)) if split == "validation" else months_between(date(2023, 1, 1), date(2024, 1, 18))
        for month in months:
            for method in ("grid", "H_AB"):
                subset = [r for r in rows if r["split"] == split and r["month"] == month and r["method"] == method]
                monthly.append({"split": split, "month": month, "method": method, "aggregation_scope": "event_weighted",
                                "events": len(subset), "xy_nll": float(np.mean([r["xy_nll"] for r in subset])) if subset else "NA",
                                "coverage_5pct": float(np.mean([r["hit_0p05"] for r in subset])) if subset else "NA",
                                "distance_mean_5pct_m": float(np.mean([r["distance_0p05"] for r in subset])) if subset else "NA"})
    write_csv(OUT / "metrics_by_month.csv", monthly)

    changes = []
    for source_row in sorted({r["source_row"] for r in rows}, key=int):
        grid = next(r for r in rows if r["source_row"] == source_row and r["method"] == "grid")
        ref = next(r for r in rows if r["source_row"] == source_row and r["method"] == "H_AB")
        pattern = ("both" if grid["hit_0p05"] and ref["hit_0p05"] else "grid_only" if grid["hit_0p05"]
                   else "AB_only" if ref["hit_0p05"] else "neither")
        changes.append({"split": grid["split"], "date": grid["date"], "source_row": source_row,
                        "level": grid["level"], "pattern_5pct": pattern,
                        "grid_probability_minus_AB": float(grid["probability"]) - float(ref["probability"]),
                        "grid_nll_minus_AB": float(grid["xy_nll"]) - float(ref["xy_nll"]),
                        "grid_distance_minus_AB_m": float(grid["distance_0p05"]) - float(ref["distance_0p05"]),
                        "grid_hit_10pct": grid["hit_0p1"], "AB_hit_10pct": ref["hit_0p1"]})
    write_csv(OUT / "paired_changes.csv", changes)

    conditional_summary = []
    for split in ("validation", "evaluation"):
        for method in ("grid", "H_AB"):
            subset = [r for r in conditional_rows if r["split"] == split and r["method"] == method]
            inside = [r for r in subset if r["in_H_AB_top20"]]
            conditional_summary.append({
                "split": split, "method": method, "nonempty_AB_history_events": len(subset),
                "events_in_H_AB_top20": len(inside), "region_coverage": len(inside) / len(subset) if subset else "NA",
                "conditional_nll": float(np.mean([float(r["conditional_nll"]) for r in inside])) if inside else "NA",
                "internal_rank_fraction_mean": float(np.mean([float(r["internal_rank_fraction"]) for r in inside])) if inside else "NA",
                "note": "仅历史AB定义R内条件诊断；R外事件保留在全域主评价",
            })
    write_csv(OUT / "conditional_region_summary.csv", conditional_summary)

    intervals, month_manifest, sample_hashes = [], [], []
    ranges = {"validation": (date(2022, 1, 1), date(2022, 12, 31)),
              "evaluation": (date(2023, 1, 1), date(2024, 1, 18))}
    for split, (start, end) in ranges.items():
        months = months_between(start, end)
        split_rows = [r for r in rows if r["split"] == split]
        for month in months:
            month_manifest.append({"split": split, "month": month,
                                   "calendar_start": max(start, date.fromisoformat(month + "-01")),
                                   "calendar_end": min(end, date(int(month[:4]), int(month[5:]), calendar.monthrange(int(month[:4]), int(month[5:]))[1])),
                                   "events": len({r["source_row"] for r in split_rows if r["month"] == month})})
        result, digest = month_bootstrap(split_rows, months,
                                         ["xy_nll", "hit_0p05", "distance_0p05", "distance_p90_source_0p05"], 1000, 42)
        intervals.extend({"split": split, **row} for row in result)
        sample_hashes.append(f"{split}:{digest}")
    write_csv(OUT / "month_manifest.csv", month_manifest)
    write_csv(OUT / "paired_intervals.csv", intervals)

    faces = {r["source_day"]: r for r in read_csv(FACE)}
    figure_index = []
    for day in FIXED_DATES:
        idx = int(np.where(data.days == day)[0][0])
        history_ab = np.argwhere(data.counts[idx - 9:idx, 0:2].sum((0, 1)) > 0)
        history_cd = np.argwhere(data.counts[idx - 9:idx, 2:4].sum((0, 1)) > 0)
        all_history = np.vstack([history_ab, history_cd]) if len(history_ab) and len(history_cd) else history_ab if len(history_ab) else history_cd
        y0, y1, x0, x1 = 0, data.areas.shape[0] - 1, 0, data.areas.shape[1] - 1
        if len(all_history):
            y0, y1 = max(0, all_history[:, 0].min() - 16), min(data.areas.shape[0] - 1, all_history[:, 0].max() + 16)
            x0, x1 = max(0, all_history[:, 1].min() - 16), min(data.areas.shape[1] - 1, all_history[:, 1].max() + 16)
        vmax = max(fields[idx][method].max() for method in ("grid", "H_AB"))
        fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
        future = [event for event in data.events[idx] if event[0] >= 2]
        for column, method in enumerate(("grid", "H_AB")):
            probability = fields[idx][method]
            for row, (xa, xb, ya, yb, scope) in enumerate(((0, probability.shape[1] - 1, 0, probability.shape[0] - 1, "全域"), (x0, x1, y0, y1, "历史定义局部"))):
                axis = axes[row, column]
                axis.imshow(probability, origin="lower", extent=[data.x_edges[0], data.x_edges[-1], data.y_edges[0], data.y_edges[-1]],
                            interpolation="nearest", aspect="equal", vmin=0, vmax=vmax)
                if len(history_ab):
                    axis.scatter((data.x_edges[history_ab[:, 1]] + data.x_edges[history_ab[:, 1] + 1]) / 2,
                                 (data.y_edges[history_ab[:, 0]] + data.y_edges[history_ab[:, 0] + 1]) / 2,
                                 c="gray", s=5, alpha=.35, label="历史AB")
                if len(history_cd):
                    axis.scatter((data.x_edges[history_cd[:, 1]] + data.x_edges[history_cd[:, 1] + 1]) / 2,
                                 (data.y_edges[history_cd[:, 0]] + data.y_edges[history_cd[:, 0] + 1]) / 2,
                                 facecolors="none", edgecolors="black", s=12, alpha=.5, label="历史CD")
                for group, _, _, _, _, _, x, y, *_ in future:
                    axis.scatter(x, y, c="cyan" if group == 2 else "lime", marker="x", s=35, label="未来C" if group == 2 else "未来D")
                face = faces.get(day)
                if face and face.get("chainage_status") == "reported_valid":
                    axis.plot([float(face["face_u_m"])] * 2, [float(face["v_min_m"]), float(face["v_max_m"])], c="magenta", lw=1.4, label="目标日实际采动代理")
                for budget, color in ((.01, "white"), (.05, "orange"), (.10, "red")):
                    axis.contour(selections[idx][method][budget][0].astype(float), levels=[.5], colors=color, linewidths=.6,
                                 origin="lower", extent=[data.x_edges[0], data.x_edges[-1], data.y_edges[0], data.y_edges[-1]])
                axis.set_xlim(data.x_edges[xa], data.x_edges[xb + 1]); axis.set_ylim(data.y_edges[ya], data.y_edges[yb + 1])
                event_rows = [r for r in rows if r["date"] == day and r["method"] == method]
                hits = sum(int(r["hit_0p05"]) for r in event_rows)
                nll = np.mean([r["xy_nll"] for r in event_rows]) if event_rows else np.nan
                axis.set_title(f"{method} {scope} | 5% {hits}/{len(event_rows)}, NLL={nll:.3f}, A={selections[idx][method][.05][0].sum()*25:.0f}m²")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        unique = dict(zip(labels, handles)); fig.legend(unique.values(), unique.keys(), loc="lower center", ncol=5)
        fig.suptitle(day + "；ROI仅由D-9..D-1历史定义；洋红线为目标日实际采动代理")
        png, pdf = FIG / f"spatial_{day}.png", FIG / f"spatial_{day}.pdf"
        fig.savefig(png, dpi=170); fig.savefig(pdf); plt.close(fig)
        figure_index.append({"kind": "fixed_spatial", "date": day, "png": str(png.relative_to(OUT)), "pdf": str(pdf.relative_to(OUT))})

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    patterns = ("both", "grid_only", "AB_only", "neither")
    for split, offset in (("validation", -.18), ("evaluation", .18)):
        counts = [sum(r["split"] == split and r["pattern_5pct"] == pattern for r in changes) for pattern in patterns]
        axes[0].bar(np.arange(4) + offset, counts, width=.35, label=split)
    axes[0].set_xticks(range(4), patterns); axes[0].set_title("5%逐事件四模式"); axes[0].legend()
    for split, style in (("validation", "-"), ("evaluation", "--")):
        for method in ("grid", "H_AB"):
            values = [next(r for r in metrics if r["split"] == split and r["level"] == "CD" and r["method"] == method and r["budget"] == budget)["coverage"] for budget in BUDGETS]
            axes[1].plot(np.array(BUDGETS) * 100, values, style, marker="o", label=f"{split} {method}")
    axes[1].set_title("分期覆盖曲线"); axes[1].set_xlabel("完整域面积预算(%)"); axes[1].legend(fontsize=7)
    for method in ("grid", "H_AB"):
        values = np.sort([float(r["distance_0p05"]) for r in rows if r["method"] == method])
        axes[2].plot(values, np.arange(1, len(values) + 1) / len(values), label=method)
    axes[2].set_title("5%选区距离CDF"); axes[2].set_xlabel("m"); axes[2].legend()
    summary_png, summary_pdf = FIG / "summary.png", FIG / "summary.pdf"
    fig.savefig(summary_png, dpi=170); fig.savefig(summary_pdf); plt.close(fig)
    figure_index.append({"kind": "summary", "date": "all", "png": str(summary_png.relative_to(OUT)), "pdf": str(summary_pdf.relative_to(OUT))})
    write_csv(OUT / "figure_index.csv", figure_index)

    after = {str(p.relative_to(ROOT)): sha256(p) for p in protected_paths()}
    parent_sha_lines = (PARENT / "SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines()
    parent_mismatches = []
    for line in parent_sha_lines:
        expected, relative = line.split("  ", 1)
        if sha256(PARENT / relative) != expected:
            parent_mismatches.append(relative)
    pattern_counts = {split: {pattern: sum(r["split"] == split and r["pattern_5pct"] == pattern for r in changes) for pattern in patterns} for split in ("validation", "evaluation")}
    checks = {
        "status": "completed_and_stopped", "title": TITLE, "plan_hash": plan_hash,
        "training_runs": 0, "optimizer_steps": 0, "backward_calls": 0, "neural_forward_samples": 0,
        "checkpoint_epoch": checkpoint["epoch"], "checkpoint_sha256": sha256(CHECKPOINT), "cache_sha256": sha256(CACHE),
        "cache_ids": len(cache_ids), "required_ids": len(required), "events": 175, "event_rows": len(rows),
        "source_rows_unique": len({r["source_row"] for r in rows}), "H_AB_prior_probability_max_abs_error": direct_max_error,
        "old_files_unchanged": before == after, "known_parent_sha_mismatches": parent_mismatches,
        "pattern_counts_5pct": pattern_counts, "month_counts": {"validation": 12, "evaluation": 13},
        "bootstrap_sample_index_hash": sample_hashes, "promotion_default": False,
    }
    dump(OUT / "numeric_checks.json", checks)
    dump(OUT / "runtime.json", {"seconds": time.perf_counter() - started, "device": "CPU", "cuda_initialized": False})
    dump(OUT / "completion.json", checks)
    metric_lookup = {(r["split"], r["method"], r["budget"]): r for r in metrics if r["level"] == "CD"}
    readme = [f"# {TITLE}", "", "状态：`completed_and_stopped`。本任务只读使用冻结grid缓存；训练、optimizer、backward、神经前向均为0。", ""]
    for split in ("validation", "evaluation"):
        for method in ("grid", "H_AB"):
            row = metric_lookup[(split, method, .05)]
            readme.append(f"- {split} {method}：NLL={row['xy_nll']:.6f}，5%覆盖={row['coverage']:.6f}，均距={row['distance_mean_m']:.3f}m，P90={row['distance_p90_m']:.3f}m。")
        readme.append(f"- {split} 5%四模式：{pattern_counts[split]}。")
    readme += ["", "H_AB只是固定D-9..D-1近期AB活动参照，不是纯AB神经消融。grid还使用CD历史和采动条件，因此任何差异都不能单归因于高能前兆或采动。后期为反复查看的历史评价，不是独立盲测；B0较高覆盖事实未被否认。无自动推广或后续实验授权。", "", f"计划哈希：`{plan_hash}`。旧热点目录已知图件清单失配仅记录，未刷新或覆盖旧SHA。"]
    (OUT / "README_中文.md").write_text("\n".join(readme) + "\n", encoding="utf8")
    files = [path for path in OUT.rglob("*") if path.is_file() and path.name != "SHA256SUMS.txt"]
    (OUT / "SHA256SUMS.txt").write_text("\n".join(f"{sha256(path)}  {path.relative_to(OUT).as_posix()}" for path in sorted(files)) + "\n", encoding="utf8")
    print(json.dumps(checks, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()