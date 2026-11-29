"""冻结融合报告统计纠偏。

只读 frozen_xy_profile_fusion_v1 的 CSV/JSON；不加载预测 NPZ，不训练、不推理、
不重选 alpha。所有产物写入独立目录 fusion_reporting_correction_v1。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASK = "fusion_reporting_correction_v1"
SOURCE_TASK = "frozen_xy_profile_fusion_v1"
SRC = ROOT / "results" / SOURCE_TASK
OUT = ROOT / "results" / TASK
SEEDS = (42, 43, 44)
METHODS = ("P", "A", "B")
BUDGETS = (0.01, 0.025, 0.05, 0.10, 0.20)
SUBSETS = ("C", "D", "CD")
CONTRASTS = (("A", "P"), ("B", "P"), ("B", "A"))
CASE_DATES = ("2022-09-25", "2023-04-17", "2023-06-09", "2023-09-10")
MONTHS = {
    "validation": tuple(f"2022-{m:02d}" for m in range(1, 13)),
    "evaluation": tuple(f"2023-{m:02d}" for m in range(1, 13)) + ("2024-01",),
}
EXPECTED_EVENTS = {"validation": 36, "evaluation": 139}
EXPECTED_D = {"validation": 6, "evaluation": 10}
BOOTSTRAP_SEED = 20261115
BOOTSTRAP_RESAMPLES = 2000


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def as_float(value: object) -> float:
    if value in (None, "", "NA", "nan"):
        return math.nan
    return float(value)


def as_int(value: object) -> int:
    return int(float(value))


def typed_event(row: dict[str, str]) -> dict[str, object]:
    out: dict[str, object] = dict(row)
    for key in ("seed", "source_row", "hits", "events", "selected_cells"):
        out[key] = as_int(row[key])
    for key in (
        "alpha", "budget", "probability_mass", "probability_density", "mass_nll",
        "density_nll", "distance_m", "selected_area_m2",
    ):
        out[key] = as_float(row[key])
    return out


def selected_alphas() -> tuple[dict[str, float], dict[str, object]]:
    selection = json.loads((SRC / "selection.json").read_text(encoding="utf-8"))
    selected = {"P": 0.0, **{k: float(v) for k, v in selection["selected_alpha"].items()}}
    assert selection["frozen_before_evaluation"] is True
    assert selected == {"P": 0.0, "A": 0.0, "B": 0.5}, selected
    return selected, selection


def freeze_rows(rows: list[dict[str, object]], selected: dict[str, float]) -> list[dict[str, object]]:
    frozen = [r for r in rows if math.isclose(float(r["alpha"]), selected[str(r["method"])], abs_tol=1e-12)]
    keys = [
        (r["split"], r["date"], r["method"], r["seed"], r["budget"], r["source_row"], r["event_id"])
        for r in frozen
    ]
    duplicates = [key for key, count in Counter(keys).items() if count != 1]
    assert not duplicates, f"frozen event keys are not unique: {duplicates[:3]}"
    for split in MONTHS:
        for method in METHODS:
            for seed in SEEDS:
                for budget in BUDGETS:
                    q = [r for r in frozen if r["split"] == split and r["method"] == method and r["seed"] == seed and math.isclose(float(r["budget"]), budget)]
                    assert len(q) == EXPECTED_EVENTS[split], (split, method, seed, budget, len(q))
                    assert sum(r["level"] == "D" for r in q) == EXPECTED_D[split]
    return sorted(frozen, key=lambda r: (str(r["split"]), str(r["date"]), int(r["seed"]), str(r["method"]), float(r["budget"]), int(r["source_row"]), str(r["event_id"])))


def subset_rows(rows: list[dict[str, object]], subset: str) -> list[dict[str, object]]:
    return rows if subset == "CD" else [r for r in rows if r["level"] == subset]


def aggregate(rows: list[dict[str, object]], split: str, method: str, seed: int, subset: str, budget: float, alpha: float) -> dict[str, object]:
    q = subset_rows([
        r for r in rows
        if r["split"] == split and r["method"] == method and r["seed"] == seed
        and math.isclose(float(r["budget"]), budget)
    ], subset)
    n = len(q)
    misses = [r for r in q if not int(r["hits"])]
    assert n
    return {
        "split": split, "method": method, "seed": seed, "alpha": alpha,
        "subset": subset, "budget": budget, "events": n,
        "mass_nll": float(np.mean([float(r["mass_nll"]) for r in q])),
        "density_nll": float(np.mean([float(r["density_nll"]) for r in q])),
        "hits": sum(int(r["hits"]) for r in q),
        "coverage": sum(int(r["hits"]) for r in q) / n,
        "distance_all_m": float(np.mean([float(r["distance_m"]) for r in q])),
        "distance_miss_m": float(np.mean([float(r["distance_m"]) for r in misses])) if misses else math.nan,
    }


def make_summary(rows: list[dict[str, object]], selected: dict[str, float]) -> list[dict[str, object]]:
    return [
        aggregate(rows, split, method, seed, subset, budget, selected[method])
        for split in MONTHS for method in METHODS for seed in SEEDS
        for subset in SUBSETS for budget in BUDGETS
    ]


def make_paired(summary: list[dict[str, object]]) -> list[dict[str, object]]:
    index = {(r["split"], r["method"], r["seed"], r["subset"], r["budget"]): r for r in summary}
    out = []
    for split in MONTHS:
        for method, base in CONTRASTS:
            for seed in SEEDS:
                for subset in SUBSETS:
                    for budget in BUDGETS:
                        m = index[split, method, seed, subset, budget]
                        b = index[split, base, seed, subset, budget]
                        out.append({
                            "split": split, "contrast": f"{method}-{base}", "seed": seed,
                            "subset": subset, "budget": budget,
                            **{f"delta_{key}": float(m[key]) - float(b[key]) for key in ("mass_nll", "density_nll", "coverage", "distance_all_m")},
                        })
    return out


def make_daily(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    keys = sorted({(r["split"], r["date"], r["seed"], r["method"], r["alpha"], r["budget"]) for r in rows})
    out = []
    for split, date, seed, method, alpha, budget in keys:
        q = [r for r in rows if (r["split"], r["date"], r["seed"], r["method"], r["alpha"], r["budget"]) == (split, date, seed, method, alpha, budget)]
        out.append({
            "split": split, "month": str(date)[:7], "date": date, "seed": seed,
            "method": method, "alpha": alpha, "budget": budget, "events": len(q),
            "density_nll": float(np.mean([float(r["density_nll"]) for r in q])),
            "mass_nll": float(np.mean([float(r["mass_nll"]) for r in q])),
            "hits": sum(int(r["hits"]) for r in q),
            "coverage": sum(int(r["hits"]) for r in q) / len(q),
            "distance_all_m": float(np.mean([float(r["distance_m"]) for r in q])),
        })
    return out


def event_index(rows: list[dict[str, object]], budget: float = 0.05) -> dict[tuple[object, ...], dict[str, object]]:
    return {
        (r["split"], r["date"], r["seed"], r["method"], r["source_row"], r["event_id"]): r
        for r in rows if math.isclose(float(r["budget"]), budget)
    }


def make_rescue(rows: list[dict[str, object]], selected: dict[str, float]) -> list[dict[str, object]]:
    idx = event_index(rows)
    identities = sorted({(r["split"], r["date"], r["seed"], r["source_row"], r["event_id"]) for r in rows if math.isclose(float(r["budget"]), 0.05)})
    out = []
    for split, date, seed, source_row, event_id in identities:
        for method, base in CONTRASTS:
            m = idx[split, date, seed, method, source_row, event_id]
            b = idx[split, date, seed, base, source_row, event_id]
            out.append({
                "split": split, "month": str(date)[:7], "date": date,
                "contrast": f"{method}-{base}", "method_alpha": selected[method],
                "base_alpha": selected[base], "seed": seed, "source_row": source_row,
                "event_id": event_id, "level": m["level"], "budget": 0.05,
                "base_hit": b["hits"], "method_hit": m["hits"],
                "rescue": int(not int(b["hits"]) and int(m["hits"])),
                "loss": int(int(b["hits"]) and not int(m["hits"])),
                "base_probability_mass": b["probability_mass"],
                "method_probability_mass": m["probability_mass"],
                "delta_probability_mass": float(m["probability_mass"]) - float(b["probability_mass"]),
                "base_density_nll": b["density_nll"], "method_density_nll": m["density_nll"],
                "delta_density_nll": float(m["density_nll"]) - float(b["density_nll"]),
                "base_distance_m": b["distance_m"], "method_distance_m": m["distance_m"],
                "delta_distance_m": float(m["distance_m"]) - float(b["distance_m"]),
            })
    return out


def draw_matrix() -> np.ndarray:
    # 测试用确定性公共随机数；正式bootstrap按split维度直接生成整数索引。
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return rng.integers(0, 13, size=(BOOTSTRAP_RESAMPLES, 13))


def bootstrap_value(q: list[dict[str, object]], metric: str) -> float:
    if not q:
        return math.nan
    if metric == "coverage":
        den = sum(int(r["events"]) for r in q)
        return sum(int(r["hits"]) for r in q) / den if den else math.nan
    if metric == "distance_all_m":
        return float(np.mean([float(r["distance_m"]) for r in q]))
    return float(np.mean([float(r[metric]) for r in q]))


def paired_bootstrap(rows: list[dict[str, object]], selected: dict[str, float]) -> tuple[list[dict[str, object]], dict[str, object]]:
    base = [r for r in rows if math.isclose(float(r["budget"]), 0.05)]
    out: list[dict[str, object]] = []
    index_record: dict[str, object] = {"seed": BOOTSTRAP_SEED, "resamples": BOOTSTRAP_RESAMPLES, "splits": {}}
    for split, months in MONTHS.items():
        # 每个split按同一冻结seed生成；split内部方法、指标与训练seed共享draws。
        draws = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(months), size=(BOOTSTRAP_RESAMPLES, len(months)))
        draw_counts = np.stack([np.bincount(ids, minlength=len(months)) for ids in draws])
        draw_hash = hashlib.sha256(draws.tobytes()).hexdigest()
        index_record["splits"][split] = {"months": list(months), "shape": list(draws.shape), "index_sha256": draw_hash}
        # 先聚合到完整月份，之后所有方法/指标/seed复用同一draw count矩阵。
        monthly: dict[tuple[object, ...], tuple[np.ndarray, np.ndarray]] = {}
        for method in METHODS:
            for seed in SEEDS:
                for subset in SUBSETS:
                    q0 = [r for r in base if r["split"] == split and r["seed"] == seed and r["method"] == method and (subset == "CD" or r["level"] == subset)]
                    for metric in ("density_nll", "coverage", "distance_all_m"):
                        numer = np.zeros(len(months), dtype=float)
                        denom = np.zeros(len(months), dtype=float)
                        for i, month in enumerate(months):
                            q = [r for r in q0 if r["month"] == month]
                            if metric == "coverage":
                                numer[i] = sum(int(r["hits"]) for r in q)
                                denom[i] = sum(int(r["events"]) for r in q)
                            else:
                                key = "distance_m" if metric == "distance_all_m" else metric
                                numer[i] = sum(float(r[key]) for r in q)
                                denom[i] = len(q)
                        monthly[method, seed, subset, metric] = (numer, denom)
        for method, baseline in CONTRASTS:
            for subset in SUBSETS:
                for metric in ("density_nll", "coverage", "distance_all_m"):
                    seed_values = []
                    for seed in SEEDS:
                        mn, md = monthly[method, seed, subset, metric]
                        bn, bd = monthly[baseline, seed, subset, metric]
                        mden, bden = draw_counts @ md, draw_counts @ bd
                        mv = np.divide(draw_counts @ mn, mden, out=np.full(BOOTSTRAP_RESAMPLES, np.nan), where=mden > 0)
                        bv = np.divide(draw_counts @ bn, bden, out=np.full(BOOTSTRAP_RESAMPLES, np.nan), where=bden > 0)
                        seed_values.append(mv - bv)
                    matrix = np.stack(seed_values)
                    valid = np.sum(np.isfinite(matrix), axis=0)
                    z = np.divide(np.nansum(matrix, axis=0), valid, out=np.full(BOOTSTRAP_RESAMPLES, np.nan), where=valid > 0)
                    z = z[np.isfinite(z)]
                    out.append({
                        "split": split, "contrast": f"{method}-{baseline}", "subset": subset,
                        "budget": 0.05, "metric": metric, "resamples": BOOTSTRAP_RESAMPLES,
                        "effective_resamples": len(z), "q025": float(np.quantile(z, 0.025)) if len(z) else math.nan,
                        "median": float(np.median(z)) if len(z) else math.nan,
                        "q975": float(np.quantile(z, 0.975)) if len(z) else math.nan,
                        "bootstrap_seed": BOOTSTRAP_SEED, "month_count": len(months), "draw_index_sha256": draw_hash,
                        "method_alpha": selected[method], "base_alpha": selected[baseline],
                    })
    return out, index_record


def compare_old(new_rows: list[dict[str, object]], old_name: str, key_fields: tuple[str, ...], value_fields: tuple[str, ...]) -> dict[str, object]:
    old = read_csv(SRC / old_name)
    def key(row: dict[str, object]) -> tuple[str, ...]:
        return tuple(str(row[k]) for k in key_fields)
    old_index = {key(r): r for r in old}
    max_abs = {field: 0.0 for field in value_fields}
    missing = []
    for row in new_rows:
        prior = old_index.get(key(row))
        if prior is None:
            missing.append(key(row))
            continue
        for field in value_fields:
            a, b = as_float(row[field]), as_float(prior[field])
            if np.isfinite(a) and np.isfinite(b):
                max_abs[field] = max(max_abs[field], abs(a - b))
            elif not (math.isnan(a) and math.isnan(b)):
                max_abs[field] = math.inf
    return {"old_file": old_name, "new_rows": len(new_rows), "old_rows": len(old), "missing_keys": len(missing), "max_abs_diff": max_abs}


def mean_delta(paired: list[dict[str, object]], split: str, contrast: str, subset: str, metric: str, budget: float = 0.05) -> float:
    q = [r for r in paired if r["split"] == split and r["contrast"] == contrast and r["subset"] == subset and math.isclose(float(r["budget"]), budget)]
    return float(np.mean([float(r[f"delta_{metric}"]) for r in q]))


def seed_deltas(paired: list[dict[str, object]], split: str, contrast: str, subset: str, metric: str, budget: float = 0.05) -> list[float]:
    return [float(r[f"delta_{metric}"]) for r in paired if r["split"] == split and r["contrast"] == contrast and r["subset"] == subset and math.isclose(float(r["budget"]), budget)]


def make_case_metrics(rows: list[dict[str, object]], selected: dict[str, float]) -> tuple[list[dict[str, object]], str]:
    idx = event_index(rows)
    cases = [r for r in rows if r["date"] in CASE_DATES and r["seed"] == 42 and math.isclose(float(r["budget"]), 0.05)]
    identities = sorted({(r["split"], r["date"], r["source_row"], r["event_id"], r["level"]) for r in cases})
    out = []
    lines = ["# 固定案例分析（冻结 alpha 纠偏版）", "", "四日与seed42均为原计划固定项。下列分母来自冻结事件表；真值仅用于评分，未参与候选构造或alpha选择。A采用alpha=0，故逐事件必须与P恒等。"]
    for split, date, source_row, event_id, level in identities:
        p = idx[split, date, 42, "P", source_row, event_id]
        a = idx[split, date, 42, "A", source_row, event_id]
        b = idx[split, date, 42, "B", source_row, event_id]
        out.append({
            "split": split, "date": date, "seed": 42, "source_row": source_row, "event_id": event_id, "level": level,
            "P_alpha": selected["P"], "A_alpha": selected["A"], "B_alpha": selected["B"],
            "P_probability_mass": p["probability_mass"], "A_probability_mass": a["probability_mass"], "B_probability_mass": b["probability_mass"],
            "A_minus_P_probability_mass": float(a["probability_mass"]) - float(p["probability_mass"]),
            "B_minus_P_probability_mass": float(b["probability_mass"]) - float(p["probability_mass"]),
            "P_density_nll": p["density_nll"], "A_density_nll": a["density_nll"], "B_density_nll": b["density_nll"],
            "A_minus_P_density_nll": float(a["density_nll"]) - float(p["density_nll"]),
            "B_minus_P_density_nll": float(b["density_nll"]) - float(p["density_nll"]),
            "P_hit": p["hits"], "A_hit": a["hits"], "B_hit": b["hits"],
            "P_distance_m": p["distance_m"], "A_distance_m": a["distance_m"], "B_distance_m": b["distance_m"],
        })
    for date in CASE_DATES:
        q = [r for r in out if r["date"] == date]
        lines += ["", f"## {date}（seed42，5%预算）"]
        if not q:
            lines.append("- 冻结事件表无该日，记NA；未补推理。")
            continue
        lines.append(f"- 冻结分母{len(q)}个事件（C={sum(r['level']=='C' for r in q)}，D={sum(r['level']=='D' for r in q)}）；P/A/B命中分别为{sum(int(r['P_hit']) for r in q)}/{len(q)}、{sum(int(r['A_hit']) for r in q)}/{len(q)}、{sum(int(r['B_hit']) for r in q)}/{len(q)}。")
        for r in q:
            change = float(r["B_minus_P_probability_mass"])
            hit_change = f"{r['P_hit']}→{r['B_hit']}"
            lines.append(f"- source_row={r['source_row']}，{r['level']}，event_id={r['event_id']}：P概率={float(r['P_probability_mass']):.8g}，B概率={float(r['B_probability_mass']):.8g}（Δ={change:+.8g}）；密度NLL Δ={float(r['B_minus_P_density_nll']):+.6f}，5%命中{hit_change}，距离{float(r['P_distance_m']):.3f}→{float(r['B_distance_m']):.3f}m。A与P逐项恒等。")
        lines.append("- 覆盖由固定面积内的二值命中决定，概率/NLL则读取事件所在格的连续质量；因此命中不变时NLL仍可改善或退化，二者并不矛盾。")
    return out, "\n".join(lines) + "\n"


def write_reports(paired: list[dict[str, object]], bootstrap: list[dict[str, object]], cases_md: str, checks: dict[str, object]) -> None:
    def d(split: str, contrast: str, metric: str, subset: str = "CD") -> float:
        return mean_delta(paired, split, contrast, subset, metric)
    def interval(split: str, contrast: str, metric: str, subset: str = "CD") -> dict[str, object]:
        return next(r for r in bootstrap if r["split"] == split and r["contrast"] == contrast and r["subset"] == subset and r["metric"] == metric)
    bp_nll, bp_cov = interval("evaluation", "B-P", "density_nll"), interval("evaluation", "B-P", "coverage")
    correction = f"""# 融合验证统计纠偏报告

## 根因与处理边界
旧 `scripts/run_frozen_xy_profile_fusion.py` 的主 `summary_metrics.csv` 与 `paired_metrics.csv` 在聚合时已按冻结alpha筛选；但救回字典、bootstrap输入和固定案例计数只筛 split/seed/budget，验证期A/B的四个候选alpha因此混入，重复事件键又被最后alpha覆盖。评价期本来只写冻结alpha，未受候选混入影响。本任务没有重选alpha：只读 `selection.json` 并断言 P=0、A=0、B=0.5。

## 影响与未影响
- 失效：旧验证期 `rescue_loss.csv`、旧验证bootstrap区间、旧验证案例命中叙述；这些文件原样保留，不覆盖。
- 未影响：alpha选择候选表、冻结选择、旧summary/paired的冻结聚合、评价逐事件与评价summary/paired。新表与旧正确表最大数值差见 `numeric_checks.json`。
- 新 `frozen_event_metrics.csv` 对每个 split/method/seed/budget/event identity 仅保留冻结alpha；验证每组合36事件（D=6），评价139事件（D=10）。2022-09-25 seed42每法只有1个事件，不再显示错误的0/4或4/4分母。

## 修正结果
验证A-P在NLL、覆盖和距离的逐事件输入完全相同，所有配对点估计与bootstrap区间均为0；B-A与B-P逐项相同。验证B-P三seed均值：CD密度NLL {d('validation','B-P','density_nll'):+.6f}，5%覆盖 {d('validation','B-P','coverage')*100:+.3f}个百分点，全事件距离 {d('validation','B-P','distance_all_m'):+.3f}m。评价B-P：CD密度NLL {d('evaluation','B-P','density_nll'):+.6f}，5%覆盖 {d('evaluation','B-P','coverage')*100:+.3f}个百分点，全事件距离 {d('evaluation','B-P','distance_all_m'):+.3f}m。

评价B-P的CD密度NLL配对月bootstrap 95%区间为[{float(bp_nll['q025']):+.6f}, {float(bp_nll['q975']):+.6f}]；5%覆盖区间为[{float(bp_cov['q025']):+.6f}, {float(bp_cov['q975']):+.6f}]。覆盖区间触及0时不写作显著下降。bootstrap固定包含验证12月、评价13月（包括空月），2000次、seed={BOOTSTRAP_SEED}；各方法、指标、seed共享月份draw，每次逐seed求方法差后再平均。索引hash与有效次数在 `bootstrap_index.json` 和 `monthly_bootstrap.csv` 中记录。

## 防误用
旧runner没有修改，其缺陷保留在本报告中供追溯；后续报告应使用本目录冻结表。此次仅统计修复和写作：训练、反向、optimizer、神经前向、候选重组、alpha重选均为0。
"""
    (OUT / "correction_report_中文.md").write_text(correction, encoding="utf-8")
    (OUT / "case_analysis_中文.md").write_text(cases_md, encoding="utf-8")
    seed_bp_nll = seed_deltas(paired, "evaluation", "B-P", "CD", "density_nll")
    seed_bp_cov = seed_deltas(paired, "evaluation", "B-P", "CD", "coverage")
    seed_bp_dist = seed_deltas(paired, "evaluation", "B-P", "CD", "distance_all_m")
    seed_d_nll = seed_deltas(paired, "evaluation", "B-P", "D", "density_nll")
    seed_d_cov = seed_deltas(paired, "evaluation", "B-P", "D", "coverage")
    seed_d_dist = seed_deltas(paired, "evaluation", "B-P", "D", "distance_all_m")
    stage = f"""# 冻结融合验证统计纠偏与阶段总结

状态：`completed_and_stopped`。本轮只修正报告统计，不训练、不推理、不重选alpha。冻结选择为A=0、B=0.5；A与P恒等。验证B-P三seed均值为CD密度NLL {d('validation','B-P','density_nll'):+.6f}、5%覆盖 {d('validation','B-P','coverage')*100:+.3f}个百分点；评价方向反转为 {d('evaluation','B-P','density_nll'):+.6f}、{d('evaluation','B-P','coverage')*100:+.3f}个百分点。

评价B-P逐seedCD密度NLL差为 {'/'.join(f'{x:+.6f}' for x in seed_bp_nll)}，5%覆盖净事件方向为 {'/'.join(f'{x*139:+.0f}' for x in seed_bp_cov)}，全事件均距差为 {'/'.join(f'{x:+.3f}' for x in seed_bp_dist)}m。D的NLL差为 {'/'.join(f'{x:+.6f}' for x in seed_d_nll)}，5%命中净变化为 {'/'.join(f'{x*10:+.0f}' for x in seed_d_cov)}，全事件均距差为 {'/'.join(f'{x:+.3f}' for x in seed_d_dist)}m：D既非全部改善，也非全部退化。

结论保持原P。A只采用XZ的X边缘，不是完整XZ；B基于给定Z时X/Y条件独立近似，且B-A因alpha不同不是纯YZ消融。配对月区间支持当前条件范围内评价NLL退化，但覆盖区间触及0，不表述为显著下降。完整根因、案例与章节分别见 `correction_report_中文.md`、`case_analysis_中文.md` 和 `chapter_singleview_results_final.md`。
"""
    (OUT / "stage_summary_中文.md").write_text(stage, encoding="utf-8")

    chapter = f"""# 单视图条件空间预测阶段结果：从独立视图到冻结二维重组

## 1 研究问题、统一口径与证据边界
本阶段研究的不是事件会不会发生、当天会发生多少次，而是在目标日已有C/D事件这一条件下，对事件在既定完整矩形XY域或XZ/YZ剖面域中的位置概率质量进行排序。计算域始终采用 `config/domain.json` 的完整长方体，固定5m水平网格；工作面轮廓和采掘线只作工程参照，不作为硬掩膜或额外计数通道。验证期共有36个CD事件，其中D为6个；评价期139个，其中D为10个。三随机种子用于描述训练随机性，不是三份独立事件样本。评价集经历过多轮开发查看，因此以下结果属于追加探索，不是外部盲测。Z绝对基准、监测完整性与未知地质均保持pending，不以静默填补、裁剪或推断换取更整齐的结论。

统一评价同时保留概率质量NLL、固定面积覆盖和事件到选区距离。主5%预算为1626个5m×5m格，即40650m²；命中记为事件落入固定面积选区，距离指标对命中记0。NLL回答事件所在格获得了多少连续概率质量，覆盖回答其是否跨过固定预算的排序边界，所以覆盖不变而NLL变化完全可能。所有比较均按同一事件身份和source_row配对；源事件入口只读 `data/source/events_local.csv`。

## 2 XY主线：N/P、历史先验、几何与辅助监督
XY的N只接收D-9至D-1历史活动，P在相同历史基础上增加20个既定采动条件通道。编码器是ConvGRU式门控更新，不能写成ConvLSTM。由于P同时改变输入维度与容量，P-N代表“采动输入加容量”的整体策略包，而不是等容量采动因果消融。`../xy_strategy_synthesis_v1/chapter_xy_results.md` 汇总了历史先验NH/PH、有限线段距离PS、距离辅助PA和排序辅助PR：历史热点能提供很强的初始化，有些seed甚至在epoch 0被选中；代理几何会改变排序，但实际采动位置仍代替了前瞻计划位置；辅助监督则揭示面积、概率与距离之间并不总同向。

最清楚的预算取舍来自PR。它在评价5%预算下三个seed的NLL和覆盖均退化，但在共同漏点集合上，PR-P距离分别缩短1.665、3.215和3.573m；到10%预算，命中数又从P的122/121/122增加到123/125/124。这不是“PR全面更优”，而是说明较宽预算和漏点接近程度可局部受益，不能用事后预算替换预先固定的5%主口径。综合这些证据，原P仍是本轮唯一XY锚点，N及后续分支用于解释机制和工程取舍，不自动晋级。

历史先验、采动几何和辅助监督还对应三种不同的工程动作。历史先验改变初始化与可更新空间，适合说明近期活动热点是否已经构成强基线；有限线段距离改变的是采动条件的空间表达，适合检验“点或无限延长线”是否引入不合理近邻；辅助监督则在不改变事件入口的前提下，改变网络对漏点距离和高分负格的惩罚。三类动作不能压缩成一个“加入更多信息”的笼统标签。尤其是NH/PH在部分seed上停留于初始状态，既显示简单历史场的竞争力，也显示验证样本有限时复杂更新未必被支持；它不证明未来日期都应直接复制历史热点。

因此保留P不是因为每项指标都由P占优，而是因为主5%预算、冻结评价口径和跨seed稳定性共同约束了替换条件。距离改善若伴随NLL和覆盖退化，只能作为漏点接近程度的补充证据；10%覆盖增加也只能表明扩大工程搜索面积后排序尾部有所变化。若把这些次级收益合成为事后总分，就会绕过固定预算和预注册主指标，造成选择口径漂移。本阶段坚持分别报告，不用单一加权分数掩盖取舍。

## 3 XZ/YZ独立预测与采动条件
XZ与YZ不是从XY结果拉伸，而是把规范事件投影到各自完整二维剖面域独立累计和训练。水平轴保持5m格，Z末格采用真实厚度，面积预算按概率密度稳定排序，不能再次乘dz。`../vertical_mining_ablation_v1/stage_summary_中文.md` 给出的评价CD三seed均值显示，P-N在XZ的NLL差为-0.138387、5%覆盖差+0.0096，在YZ分别为-0.118274与+0.0480；但XZ修正Z中心W1反而增加4.354m。也就是说，采动策略在剖面NLL和覆盖上有收益，却没有让所有空间误差指标同步改善，不能写成“全面变好”。

剖面命中只约束两个坐标。例如XZ命中并不知道Y，YZ命中并不知道X，因此剖面覆盖不能直接计作XY救回，更不能冒充三维定位。后续互补与融合的关键要求正是：任何收益必须回到共同XY面积预算重新评分，而不是把不同二维域的命中数相加。

剖面评价还必须区分概率密度排序与几何误差。Z方向存在非等厚末格，面积预算使用真实格面积，概率质量与概率密度不可混写；中心W1衡量Z边缘整体搬运距离，也不同于事件格NLL。XZ中NLL和覆盖改善而Z-W1退化4.354m，正是多个指标回答不同问题的实例：模型可能提高事件所在二维格的概率并把更多投影纳入固定面积，却同时把整体Z质量中心移到较差位置。论文表述应保留这类反例，避免只挑同方向数字。

## 4 静态高度、170孔层序与对照身份
普通等宽高度A与170孔层序B是匹配表示对照。评价期B-A在XZ/YZ的NLL差分别为-0.022693和-0.071789，说明层序组织相对普通高度存在局部改善；然而B-P分别为+0.106984和+0.312909，相对原剖面P仍明显退化。这里“A”和“P”属于剖面高度编码实验，与本轮融合方法A/P的命名语境不同，报告必须依靠任务路径和对照定义区分。

170孔资料在本工程只能充当水平条件代理，不代表全域三维地质界面已知。因而证据支持的是“在当前单孔条件下，层序分组相对等宽分组影响了表示”，而不是岩性因果，更不是全域层位已被恢复。B-A局部改善与B-P总体退化可以同时成立，任何只报前一个对照的总结都会夸大结论。

静态层序实验的价值主要在于限定表示边界。它表明同一批高度信息按等宽或按单孔层序组织，会改变剖面概率分布；但当二者都不如原P时，合理结论是“编码方式敏感且当前层序代理不足以晋级”，而不是继续在评价集上搜索更多分层数。单孔边界无法回答横向延展、断层错动或未知层位变化，缺失部分也不能按邻近层静默补齐。把这些不确定性保留为pending，是防止局部数值改善被误读成地质重建成功的必要条件。

## 5 动态高度记忆与温和Z重配
动态等宽高度记忆使用历史CD活动形成衰减分布。验证期相对静态A/B的密度NLL差分别为+0.626659/+0.413430，方向是退化；评价期却转为-0.976491/-0.909149，出现明显跨期反转。评价动态A相对静态A的W1差-30.508m、5%覆盖+0.3453，动态B相对静态B为-42.297m和+0.2734；但动态B相对动态A又出现NLL+0.247687、W1+17.303m、覆盖-0.0719。收益来自动态历史统计，而不是170孔层序天然优越。

随后将冻结dynamic_A与网络剖面的Z边缘比较，并采用预先固定的lambda=0.25作温和重配：保留每个Z层内的水平条件分布，只调整层间质量。`../vertical_dynamic_height_blend_v1/stage_summary_中文.md` 显示评价12个剖面实例的CD二维NLL和Z-W1全部改善，5%覆盖11个改善、1个持平，10%覆盖12个改善；与此同时D二维NLL仍有5/12实例退化。这里的“12”是视图×家族×seed实例数，不是12个事件或12种融合组合。动态A是网络Z边缘的外部参照，lambda重配仍只是二维剖面后处理，不生成唯一三维联合分布。

动态记忆验证反向、评价改善说明时间分布变化比单一总体均值更重要。若只展示评价期，会掩盖该候选在验证期并未得到支持；若只展示验证期，又会遗漏它在后续时期的描述性价值。lambda=0.25的剖面重配之所以保留为独立成果，是因为它不改变层内水平排序，机制较窄且结果可从冻结场追溯；但D的5/12退化仍要求逐实例呈现，而不能用CD总体改善替代安全性判断。该成果与本轮XY融合也不应合并成“多视图模型”，二者输出域和假设不同。

## 6 XY高度组成输入的负结果与D例外
XY高度组成任务设置P_capacity、P_height和P_layer三组等参数模型，只改变新增历史高度通道的组织。评价CD三seed均值中，P_height-P_capacity的NLL为+0.052640、5%覆盖-0.0911；P_layer-P_height的NLL为+0.048516、覆盖+0.0216；P_layer-P_capacity的NLL累计为+0.101156、覆盖-0.0695。相对原P，capacity仅有NLL-0.015748和覆盖+0.0024的小变化。整体证据因此不支持把height或layer替换为新主模型。

但“总体退化”不等于所有高度信息都无用。P_height相对capacity在仅10个评价D事件上的NLL三seed均改善，这是C主导总体损失之外的明确例外。由于D样本小且评价已被查看，不能据此重选模型。它与剖面lambda重配也不矛盾：一个把高度组成作为XY神经输入，另一个只调整冻结剖面的Z边缘，两者机制、训练风险和输出空间均不同。

这一负结果也说明“信息存在”与“当前接口可利用”必须分开。height通道把历史事件按等宽高度组成输入XY网络，layer通道再以170孔层组重排；两者都需要网络在有限事件下学习高度组成与水平位置的关系。剖面后处理则直接约束已经形成的Z边缘，学习负担更小。因而前者退化、后者改善并非逻辑冲突，也不能反推高度完全无关。更稳妥的结论是：现有XY输入接口没有形成总体增益，D局部例外只作为后续假设来源，不在本阶段触发训练或模型选择。

## 7 单视图互补性：机会与硬交集风险
冻结互补性分析在评价P、5%预算下分别统计真实事件分母。seed42/43/44的XY漏点分母分别为43/40/47；其中XZ投影命中30/29/34，YZ投影命中15/15/21，至少一个剖面命中31/29/36。对应XY命中分母为96/99/92，而XZ与YZ同时命中的只有70/57/56。它询问：当XY漏掉一个事件时，XZ或YZ是否命中其二维投影；以及当XY命中时，剖面硬约束是否可能把它排除。前者给出互补机会，后者暴露硬交集风险。各比率必须使用各自真实分母，不能把三个seed、两个剖面或命中/漏点分母拼成所谓12组合，也不能把投影命中直接称为融合救回。

这一阶段得到的结论只是各视图排序结构不同：XY漏点中存在被某一剖面覆盖的事件，XY命中中也存在未被两剖面共同覆盖的事件。若直接采用硬交集，互补机会可能伴随对原有XY命中的排斥。真正的融合检验必须构造完整XY概率场、固定面积后再逐事件评分，这正是冻结二维重组的出发点。

例如seed42中，43个XY漏点有31个被至少一个剖面投影命中，显示候选结构确实丰富；但96个XY命中只有70个同时满足两剖面投影，若把三个视图直接硬交，最多会面临26个原命中的排斥风险。这里“最多”仍不是实际XY损失，因为剖面缺少另一水平坐标；它只是说明硬交逻辑过强。软融合采用概率重组而非布尔交集，正是为了让原P保留至少一半质量并在完整XY域重新排序，但软化并不保证跨期收益。

## 8 冻结二维融合：公式、选择与跨期反转
本轮融合没有训练或神经前向。候选A只用调整后XZ的X边缘aX(x)，保留原P的p(y|x)，构造qA(y,x)=p(y|x)aX(x)，再与P按alpha混合；它只使用X边缘，不是完整XZ。候选B以XZ的a(z,x)为锚、以YZ提供b(y|z)，通过qB(y,x)=Σz a(z,x)b(y|z)构造二维场，隐含给定Z时X与Y条件独立。B不是唯一联合分布，也不保证重现所有边缘。

alpha只按验证候选表中的固定规则选择并在评价前冻结：A=0，B=0.5。本次纠偏严格读取该选择，不重选。验证B-P三seed均值CD密度NLL为{d('validation','B-P','density_nll'):+.6f}，5%覆盖增加{d('validation','B-P','coverage')*100:.3f}个百分点，即每seed净多{d('validation','B-P','coverage')*36:.0f}个命中；这构成验证期的有限正向证据。A=0意味着A逐格、逐事件、逐指标都与P恒等。

评价期方向反转。B-P逐seedCD NLL差为{'/'.join(f'{x:+.6f}' for x in seed_bp_nll)}；5%净命中变化为{'/'.join(f'{x*139:+.0f}' for x in seed_bp_cov)}个；全事件均距增加{'/'.join(f'{x:+.3f}' for x in seed_bp_dist)}m。评价D的NLL差为{'/'.join(f'{x:+.6f}' for x in seed_d_nll)}，5%净命中变化{'/'.join(f'{x*10:+.0f}' for x in seed_d_cov)}，全事件均距增加{'/'.join(f'{x:+.3f}' for x in seed_d_dist)}m。因此D不能概括为全部好或全部坏。由于A与B冻结alpha不同，B-A等于两个选择策略包之差，不是同强度的纯YZ消融。

验证期B的平均NLL改善与每seed净增3个命中，使alpha=0.5按原规则被接受；评价期三个seed却都出现CD NLL增加，并分别净损失10、3、3个5%命中。全事件距离也全部增加，说明退化不只来自少数边界事件。D的三个seed方向混合更明显：seed42 NLL改善但少1个命中，seed43 NLL退化且命中不变，seed44 NLL退化但多1个命中；三者距离均增加约4至5m。概率、覆盖和距离再次给出不同侧面，不能只用其中一个指标给D下“安全”或“危险”的总判断。

条件独立假设是跨期反转的一个可能机制边界，但现有证据不能把它确认为唯一原因。qB通过共同Z把X与Y联系起来，若不同时期的X-Y局部依赖并不能由Z解释，重组就可能把质量移向投影上合理、完整XY上不匹配的位置。另一方面，评价被多轮查看、D样本很小、剖面本身也经过动态重配，这些因素都限制归因。阶段结论因此停在“当前冻结公式未跨期稳定”，而不是继续加权、改alpha或搜索新的联合假设。

## 9 本次统计纠偏、配对区间与固定案例
旧runner在summary/paired聚合时正确筛选了冻结alpha，但救回字典、bootstrap输入和案例计数遗漏筛选，导致验证期四个候选alpha混入。评价期原本只含冻结alpha，所以评价逐事件与主汇总未受影响。本次建立唯一的 `frozen_event_metrics.csv`：每个split/method/seed/budget/source_row/event_id仅一行，验证每组合36条、评价139条；2022-09-25 seed42每法实际只有1个事件。A概率、命中、NLL和距离与P逐项恒等，B-A与B-P也逐项一致。

修正bootstrap对验证12个完整月份和评价13个完整月份（含空月）共同抽样，2000次、seed={BOOTSTRAP_SEED}。每次先在每个训练seed内部计算方法差，再平均三seed；区间直接来自配对差，不用两个单组区间相减。评价B-P的CD NLL区间为[{float(bp_nll['q025']):+.6f},{float(bp_nll['q975']):+.6f}]，支持当前条件范围内退化；覆盖区间为[{float(bp_cov['q025']):+.6f},{float(bp_cov['q975']):+.6f}]，触及0，不能写成显著下降。固定四日案例在 `case_metrics.csv` 中逐条保留source_row、C/D、概率、NLL、命中和距离。它们也说明固定面积命中不变时，连续概率和NLL仍可变化。

纠偏的关键不是重新评价模型，而是恢复选择之后应有的唯一统计口径。旧验证逐事件表同时保存四个alpha，这是候选分析所需；错误发生在报告阶段把候选表当成冻结表使用。新表按split、method、seed、budget、source_row和event_id筛到唯一冻结alpha，并断言每组合事件数、D数与事件键。新summary和paired与旧正确聚合逐项差为0，证明原alpha选择和全部评价并未因此作废；真正失效的只是旧验证救回、旧验证bootstrap和案例分母叙述。

四个固定日进一步展示了这一点。2022-09-25在seed42每法实际只有1个D事件，P/A/B均未命中；B相对P概率下降，NLL增加0.099578，距离由8.426m增至10.903m。2023-06-09的三个C事件命中数保持2/3，但其中一个事件概率上升、两个下降，漏点距离反而由10.512m缩短到4.108m。2023-09-10两个事件仍为1/2命中，却同时出现一个D概率下降和一个C概率上升。案例不替代总体统计，但能解释为何覆盖不变时NLL与距离仍可向不同方向变化。

## 10 局限、阶段结论与停止点
首先，评价数据已在多轮研究中查看，跨期方向和区间只能解释当前条件范围，不能替代外部盲测。其次，三seed共享事件与数据生成过程，不是独立样本；月bootstrap用于保留时间聚集并进行方法配对，也不能消除样本依赖。第三，采动条件实际使用目标日代理而非独立计划输入，真正前瞻性仍未完成。第四，本任务是事件已发生条件下的空间排序，不能外推事件发生率。第五，170孔只作水平条件代理，Z绝对基准、监测完整性和未知地质保持pending。

阶段证据支持保留原P作为XY主锚点，同时把剖面动态lambda=0.25重配保留为独立二维成果。独立视图确有互补排序，但本轮条件独立融合B在验证改善、评价退化，不能据验证结果自动替换P，也不能推断多视图或地质信息普遍无效。冻结alpha、修正统计和综合写作到此完成；不扩展候选、不新增三维模型、不训练、不推理，并在 `completed_and_stopped` 状态停止。

从研究链条看，本阶段依次回答了四个层次的问题：XY历史与采动策略如何形成主锚点；XZ/YZ独立剖面是否提供不同排序；高度表示和动态记忆在何种输出域内有效；这些差异能否在冻结规则下重组为共同XY收益。答案不是单一的“成功”或“失败”：采动和动态Z重配在部分既定口径下有稳定证据，静态层序与XY高度输入只呈局部或负结果，视图互补机会真实存在，但当前B公式没有跨期稳定。保留这些分层结论比追求统一冠军更符合现有样本和工程边界。

最终停止点也具有方法学含义。若在看到评价退化后重新选择alpha、扩大候选、修改条件独立公式或重新训练，就会把本次冻结检验变成新的评价驱动搜索。本轮明确不这样做：旧结果、缓存和权重原样保留，候选验证表仅作候选分析，纠偏目录只增加可追溯的冻结统计、案例和文本。后续如需新的联合模型或外部验证，必须作为另行授权任务重新定义协议；本阶段不自动接续。
"""
    (OUT / "chapter_singleview_results_final.md").write_text(chapter, encoding="utf-8")


def verify_source_manifest() -> dict[str, object]:
    manifest = json.loads((SRC / "source_manifest.json").read_text(encoding="utf-8"))
    mismatches = []
    checked = {}
    for raw, expected in manifest.items():
        path = ROOT / Path(raw.replace("\\", "/"))
        actual = sha256(path)
        checked[path.relative_to(ROOT).as_posix()] = actual
        if actual != expected:
            mismatches.append({"path": str(path), "expected": expected, "actual": actual})
    assert not mismatches, mismatches
    return {"status": "unchanged", "files": checked}


def main() -> None:
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    lock = OUT / ".run.lock"
    if lock.exists():
        raise RuntimeError(f"active run lock exists: {lock}")
    lock.write_text(str(__import__("os").getpid()), encoding="ascii")
    try:
        selected, selection = selected_alphas()
        sources_before = {p.name: sha256(p) for p in (SRC / "event_metrics.csv", SRC / "selection.json", SRC / "summary_metrics.csv", SRC / "paired_metrics.csv", SRC / "source_manifest.json")}
        source_chain = verify_source_manifest()
        raw = [typed_event(r) for r in read_csv(SRC / "event_metrics.csv")]
        frozen = freeze_rows(raw, selected)
        summary = make_summary(frozen, selected)
        paired = make_paired(summary)
        daily = make_daily(frozen)
        rescue = make_rescue(frozen, selected)
        bootstrap, bootstrap_index = paired_bootstrap(frozen, selected)
        case_metrics, cases_md = make_case_metrics(frozen, selected)

        write_csv(OUT / "frozen_event_metrics.csv", frozen)
        write_csv(OUT / "daily_metrics.csv", daily)
        write_csv(OUT / "summary_metrics.csv", summary)
        write_csv(OUT / "paired_metrics.csv", paired)
        write_csv(OUT / "rescue_loss.csv", rescue)
        write_csv(OUT / "D_event_review.csv", [r for r in frozen if r["level"] == "D"])
        write_csv(OUT / "case_metrics.csv", case_metrics)
        write_csv(OUT / "monthly_bootstrap.csv", bootstrap)
        dump_json(OUT / "bootstrap_index.json", bootstrap_index)
        shutil.copy2(SRC / "validation_candidates.csv", OUT / "validation_candidates_readonly_copy.csv")
        shutil.copy2(SRC / "validation_candidate_means.csv", OUT / "validation_candidate_means_readonly_copy.csv")

        summary_compare = compare_old(summary, "summary_metrics.csv", ("split", "method", "seed", "subset", "budget"), ("mass_nll", "density_nll", "coverage", "distance_all_m"))
        paired_compare = compare_old(paired, "paired_metrics.csv", ("split", "contrast", "seed", "subset", "budget"), ("delta_mass_nll", "delta_density_nll", "delta_coverage", "delta_distance_all_m"))
        a_rows = [r for r in frozen if r["method"] == "A"]
        p_index = {
            (r["split"], r["date"], r["seed"], r["budget"], r["source_row"], r["event_id"]): r
            for r in frozen if r["method"] == "P"
        }
        identity_fields = ("probability_mass", "probability_density", "mass_nll", "density_nll", "hits", "distance_m", "selected_cells", "selected_area_m2")
        alpha0_identity = all(all(a[k] == p_index[a["split"], a["date"], a["seed"], a["budget"], a["source_row"], a["event_id"]][k] for k in identity_fields) for a in a_rows)
        assert alpha0_identity
        val_ap_boot = [r for r in bootstrap if r["split"] == "validation" and r["contrast"] == "A-P"]
        assert all(float(r[k]) == 0.0 for r in val_ap_boot for k in ("q025", "median", "q975"))
        for split in MONTHS:
            for subset in SUBSETS:
                for metric in ("density_nll", "coverage", "distance_all_m"):
                    bp = next(r for r in bootstrap if r["split"] == split and r["contrast"] == "B-P" and r["subset"] == subset and r["metric"] == metric)
                    ba = next(r for r in bootstrap if r["split"] == split and r["contrast"] == "B-A" and r["subset"] == subset and r["metric"] == metric)
                    assert all(float(bp[k]) == float(ba[k]) for k in ("q025", "median", "q975"))
        day = [r for r in frozen if r["date"] == "2022-09-25" and r["seed"] == 42 and math.isclose(float(r["budget"]), 0.05)]
        assert Counter(r["method"] for r in day) == Counter({"P": 1, "A": 1, "B": 1})
        sources_after = {p.name: sha256(p) for p in (SRC / "event_metrics.csv", SRC / "selection.json", SRC / "summary_metrics.csv", SRC / "paired_metrics.csv", SRC / "source_manifest.json")}
        assert sources_after == sources_before

        checks = {
            "status": "passed", "task_id": TASK, "source_task": SOURCE_TASK,
            "selected_alpha_read_only": selected, "alpha_reselected": False,
            "training": 0, "backward": 0, "optimizer": 0, "neural_forward": 0, "prediction_npz_loaded": 0,
            "frozen_event_rows": len(frozen), "validation_events_per_method_seed_budget": 36,
            "evaluation_events_per_method_seed_budget": 139, "validation_D": 6, "evaluation_D": 10,
            "unique_frozen_keys": True, "alpha0_event_identity": alpha0_identity,
            "validation_A_minus_P_bootstrap_all_zero": True, "B_minus_A_equals_B_minus_P_bootstrap": True,
            "case_2022_09_25_seed42_events_per_method": 1,
            "summary_old_correct_table_comparison": summary_compare,
            "paired_old_correct_table_comparison": paired_compare,
            "source_reporting_files_unchanged": sources_after == sources_before,
            "upstream_source_manifest": source_chain,
        }
        dump_json(OUT / "numeric_checks.json", checks)
        write_reports(paired, bootstrap, cases_md, checks)
        protocol = {
            "task_id": TASK, "purpose": "frozen fusion reporting correction only",
            "source_task": SOURCE_TASK, "selected_alpha": selected,
            "selection_sha256": sha256(SRC / "selection.json"),
            "event_metrics_sha256": sha256(SRC / "event_metrics.csv"),
            "training": 0, "backward": 0, "optimizer": 0, "neural_forward": 0,
            "alpha_reselection": 0, "candidate_recomposition": 0,
            "bootstrap": {"months": {k: list(v) for k, v in MONTHS.items()}, "resamples": BOOTSTRAP_RESAMPLES, "seed": BOOTSTRAP_SEED, "shared_draws": True},
        }
        dump_json(OUT / "protocol.json", protocol)
        dump_json(OUT / "source_manifest.json", {
            "direct_inputs": {f"results/{SOURCE_TASK}/{name}": digest for name, digest in sources_before.items()},
            "upstream_frozen_sources": source_chain["files"],
        })
        dump_json(OUT / "completion.json", {
            "task_id": TASK, "status": "completed_and_stopped", "checks": "passed",
            "training": 0, "neural_forward": 0, "alpha_reselection": 0,
            "selected_alpha": selected, "elapsed_seconds": time.time() - start,
        })
        files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in {"SHA256SUMS.txt", ".run.lock"})
        (OUT / "SHA256SUMS.txt").write_text("".join(f"{sha256(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files), encoding="utf-8")
        print(json.dumps({"task_id": TASK, "status": "completed_and_stopped", "files": len(files) + 1, "selected_alpha": selected, "seconds": time.time() - start}, ensure_ascii=False))
    finally:
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()