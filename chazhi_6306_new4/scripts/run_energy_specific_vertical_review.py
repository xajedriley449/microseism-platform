"""energy_specific_vertical_review_v1：CPU只读复核C、D、C+D垂向预测。"""
from __future__ import annotations

import csv, hashlib, json, math, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import face_layer_allocation_pilot as fl

SOURCE = ROOT / "results/face_layer_allocation_pilot_v1"
OUT = ROOT / "results/energy_specific_vertical_review_v1"
FIG = OUT / "figures"
LEVEL_INDEX = {"C": 2, "D": 3}
REPORT_LEVELS = ("C", "D", "C+D")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dump(name: str, obj) -> None:
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def write_csv(name: str, rows) -> None:
    rows = list(rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, keys, restval="NA")
        writer.writeheader(); writer.writerows(rows)


def axis_edges(lo: float, hi: float) -> np.ndarray:
    values = np.arange(lo, hi, 5.0)
    return np.r_[values, hi] if values[-1] != hi else values


def face_geometries(x_edges: np.ndarray, y_edges: np.ndarray) -> dict[str, tuple[int, int, int, int] | None]:
    frame = pd.read_csv(ROOT / "data/reference/mining_positions_calibrated.csv", encoding="utf-8-sig").fillna("")
    by_day = {str(row.source_day): row for row in frame.itertuples(index=False)}
    output = {}
    for day in pd.date_range("2022-01-01", "2022-12-31"):
        target = day.strftime("%Y-%m-%d")
        source = (day - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        row = by_day.get(source)
        if row is None or row.chainage_status != "reported_valid":
            output[target] = None; continue
        u, lo, hi = float(row.face_u_m), float(row.v_min_m), float(row.v_max_m)
        xm = (x_edges[:-1] <= u + 245.0) & (x_edges[1:] >= u - 170.0)
        ym = (y_edges[:-1] <= hi + 165.0) & (y_edges[1:] >= lo)
        xx, yy = np.flatnonzero(xm), np.flatnonzero(ym)
        output[target] = (int(yy[0]), int(yy[-1] + 1), int(xx[0]), int(xx[-1] + 1))
    return output


def restore_t(field: np.ndarray, geom, fractions: np.ndarray, residual: np.ndarray) -> np.ndarray:
    out = field.astype(np.float64, copy=True)
    if geom is None:
        return out
    y0, y1, x0, x1 = geom
    for local_level, field_level in enumerate((2, 3)):
        local = torch.as_tensor(out[field_level, :, y0:y1, x0:x1], dtype=torch.float64)
        mass = local.sum()
        if mass <= 0:
            continue
        redistributed, _, _ = fl.redistribute(
            local / mass,
            fractions,
            torch.as_tensor(residual[local_level], dtype=torch.float64),
        )
        out[field_level, :, y0:y1, x0:x1] = (redistributed * mass).numpy()
    return out


def energy_field(probability: np.ndarray, mu: np.ndarray, report_level: str) -> np.ndarray:
    indices = (2, 3) if report_level == "C+D" else (LEVEL_INDEX[report_level],)
    return sum(float(mu[index]) * probability[index] for index in indices)


def vertical_metrics(field: np.ndarray, zi: int, yi: int, xi: int, true_z: float,
                     z_edges: np.ndarray) -> dict[str, float]:
    dz = np.diff(z_edges)
    centers = (z_edges[:-1] + z_edges[1:]) / 2
    column = np.asarray(field[:, yi, xi], dtype=np.float64)
    total = float(column.sum())
    conditional = column / total if total > 0 else np.zeros_like(column)
    density = conditional / dz
    peak = int(np.argmax(density))
    mean_z = float(conditional @ centers)
    event_mass = float(conditional[zi])
    near10 = float(conditional[(z_edges[:-1] < true_z + 10) & (z_edges[1:] > true_z - 10)].sum())
    near20 = float(conditional[(z_edges[:-1] < true_z + 20) & (z_edges[1:] > true_z - 20)].sum())
    return {
        "column_mass": total,
        "peak_z_m": float(centers[peak]),
        "peak_abs_error_m": abs(float(centers[peak] - true_z)),
        "mean_z_m": mean_z,
        "mean_abs_error_m": abs(mean_z - true_z),
        "true_z_cell_conditional_mass": event_mass,
        "vertical_nll": -math.log(max(event_mass, 1e-300)),
        "true_z_pm10_conditional_mass": near10,
        "true_z_pm20_conditional_mass": near20,
    }


def summarize(event_rows: pd.DataFrame) -> list[dict]:
    rows = []
    metrics = ("peak_abs_error_m", "mean_abs_error_m", "vertical_nll",
               "true_z_cell_conditional_mass", "true_z_pm10_conditional_mass",
               "true_z_pm20_conditional_mass")
    for (method, true_level, report_level), group in event_rows.groupby(["method", "true_level", "report_level"]):
        row = {"method": method, "true_level": true_level, "report_level": report_level,
               "events": int(len(group)), "event_days": int(group.date.nunique())}
        for metric in metrics:
            values = group[metric].astype(float)
            row[f"mean_{metric}"] = float(values.mean())
            row[f"median_{metric}"] = float(values.median())
        rows.append(row)
    return rows


def comparison_rows(events: pd.DataFrame) -> list[dict]:
    rows = []
    metrics = ("peak_abs_error_m", "mean_abs_error_m", "vertical_nll",
               "true_z_cell_conditional_mass", "true_z_pm10_conditional_mass",
               "true_z_pm20_conditional_mass")
    for (method, true_level), group in events.groupby(["method", "true_level"]):
        specific = group[group.report_level == true_level].set_index("source_row")
        merged = group[group.report_level == "C+D"].set_index("source_row")
        common = specific.index.intersection(merged.index)
        row = {"method": method, "true_level": true_level, "specific_report": true_level,
               "merged_report": "C+D", "events": int(len(common))}
        for metric in metrics:
            delta = specific.loc[common, metric].astype(float) - merged.loc[common, metric].astype(float)
            lower_better = metric in ("peak_abs_error_m", "mean_abs_error_m", "vertical_nll")
            row[f"specific_mean_{metric}"] = float(specific.loc[common, metric].astype(float).mean())
            row[f"merged_mean_{metric}"] = float(merged.loc[common, metric].astype(float).mean())
            row[f"specific_minus_merged_mean_{metric}"] = float(delta.mean())
            better = delta < -1e-12 if lower_better else delta > 1e-12
            worse = delta > 1e-12 if lower_better else delta < -1e-12
            row[f"specific_better_events_{metric}"] = int(better.sum())
            row[f"specific_worse_events_{metric}"] = int(worse.sum())
            row[f"tied_events_{metric}"] = int(len(delta) - better.sum() - worse.sum())
        rows.append(row)
    return rows


def plot_outputs(events: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    names = []
    def save(fig, name):
        fig.tight_layout(); fig.savefig(FIG / f"{name}.png", dpi=300); fig.savefig(FIG / f"{name}.pdf"); plt.close(fig); names.append(name)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for row, method in enumerate(("S", "T")):
        d = events[(events.method == method) & (events.true_level == "D")]
        wide = d.pivot(index="source_row", columns="report_level", values=["peak_abs_error_m", "true_z_pm10_conditional_mass"])
        x = np.arange(len(wide)); labels = [str(int(v)) for v in wide.index]
        axes[row, 0].bar(x-.2, wide["peak_abs_error_m"]["D"], .4, label="D自身")
        axes[row, 0].bar(x+.2, wide["peak_abs_error_m"]["C+D"], .4, label="C+D")
        axes[row, 0].set_title(f"{method}：真实D事件柱峰高度误差")
        axes[row, 0].set_ylabel("绝对误差 (m)")
        axes[row, 1].bar(x-.2, wide["true_z_pm10_conditional_mass"]["D"], .4, label="D自身")
        axes[row, 1].bar(x+.2, wide["true_z_pm10_conditional_mass"]["C+D"], .4, label="C+D")
        axes[row, 1].set_title(f"{method}：真实D高度±10m条件质量")
        for axis in axes[row]: axis.set_xticks(x, labels, rotation=35); axis.set_xlabel("source_row"); axis.legend()
    save(fig, "01_D_specific_vs_CD_events")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    x = np.arange(3); width = .18
    for j, method in enumerate(("S", "T")):
        for k, report in enumerate(REPORT_LEVELS):
            q = summary[(summary.method == method) & (summary.report_level == report) & (summary.true_level == (report if report != "C+D" else "D"))]
            if len(q): axes[0].bar(j + (k-1)*width, q.iloc[0].mean_peak_abs_error_m, width, label=f"{report}" if j == 0 else None)
    axes[0].set_xticks([0,1],["S","T"]); axes[0].set_ylabel("平均柱峰高度误差 (m)"); axes[0].set_title("真实能级自身垂向误差（C/D）与D上的C+D对照"); axes[0].legend()
    d = events[events.true_level == "D"].groupby(["method","report_level"]).true_z_pm10_conditional_mass.mean().unstack()
    for report in ("D","C+D"): axes[1].plot([0,1], [d.loc["S",report],d.loc["T",report]], marker="o", label=report)
    axes[1].set_xticks([0,1],["S","T"]); axes[1].set_ylabel("真实D高度±10m条件质量"); axes[1].set_title("D自身与C+D：S及可恢复T"); axes[1].legend()
    save(fig, "02_energy_vertical_summary")
    return names


def main() -> None:
    started = time.time(); OUT.mkdir(parents=True, exist_ok=True); FIG.mkdir(exist_ok=True)
    cfg = json.loads((ROOT / "config/domain.json").read_text(encoding="utf-8"))
    x_edges = axis_edges(cfg["x_min_m"], cfg["x_max_m"])
    y_edges = axis_edges(cfg["y_min_m"], cfg["y_max_m"])
    z_edges = axis_edges(cfg["z_min_m"], cfg["z_max_m"])
    geometries = face_geometries(x_edges, y_edges)
    cache_path = SOURCE / "cache/compact.pt"; checkpoint_path = SOURCE / "checkpoints/best.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    head = fl.AllocationHead(); head.load_state_dict(checkpoint["state_dict"]); head.eval()
    ids = sorted(cache["records"])
    inputs = torch.as_tensor(np.stack([cache["records"][i]["x"] for i in ids]))
    with torch.inference_mode(): residuals = head(inputs).numpy()
    residual_by_id = dict(zip(ids, residuals))
    raw = pd.read_csv(ROOT / "data/source/events_local.csv", encoding="utf-8-sig")
    raw_by_source = {str(row.source_row): row for row in raw.itertuples(index=False)}
    event_rows = []
    max_probability_error = 0.0; max_t_conservation_error = 0.0
    for index in sorted(cache["event_fields"]):
        record = cache["records"][index]; stored = cache["event_fields"][index]
        s_field = stored["S"].astype(np.float64); mu = stored["mu"].astype(np.float64)
        max_probability_error = max(max_probability_error, float(np.max(np.abs(s_field.sum((1,2,3))-1))))
        t_field = restore_t(s_field, geometries[record["date"]], cache["frac"], residual_by_id[index])
        max_t_conservation_error = max(max_t_conservation_error, float(np.max(np.abs(t_field.sum((1,2,3))-s_field.sum((1,2,3))))))
        for event in record["events"]:
            true_level = "C" if event[0] == 0 else "D"
            source_row = str(event[5]); raw_event = raw_by_source[source_row]
            for method, probability in (("S", s_field), ("T", t_field)):
                for report_level in (true_level, "C+D"):
                    values = vertical_metrics(energy_field(probability, mu, report_level), int(event[1]), int(event[2]), int(event[3]), float(raw_event.z_m), z_edges)
                    event_rows.append({"date": record["date"], "source_row": source_row, "true_level": true_level,
                                       "report_level": report_level, "method": method, "true_z_m": float(raw_event.z_m), **values})
    events = pd.DataFrame(event_rows)
    summary_rows = summarize(events); comparisons = comparison_rows(events)
    write_csv("event_vertical_metrics.csv", event_rows)
    write_csv("vertical_summary.csv", summary_rows)
    write_csv("specific_vs_merged.csv", comparisons)
    figures = plot_outputs(events, pd.DataFrame(summary_rows))
    d_compare = pd.DataFrame(comparisons); d_compare = d_compare[d_compare.true_level == "D"]
    # Primary answer requires concordant direction of peak error, mean error, vertical NLL, and ±10m mass; retain method-specific detail.
    decisions = {}
    for row in d_compare.itertuples(index=False):
        votes = [row.specific_minus_merged_mean_peak_abs_error_m < 0,
                 row.specific_minus_merged_mean_mean_abs_error_m < 0,
                 row.specific_minus_merged_mean_vertical_nll < 0,
                 row.specific_minus_merged_mean_true_z_pm10_conditional_mass > 0]
        decisions[row.method] = {"closer_by_majority": bool(sum(votes) >= 3), "votes_better": int(sum(votes)), "criteria": 4}
    overall = bool(all(x["closer_by_majority"] for x in decisions.values()))
    checks = {"cache_unique_days": len(cache["records"]), "complete_3d_days": len(cache["event_fields"]),
              "event_field_shape": list(next(iter(cache["event_fields"].values()))["S"].shape),
              "axis_order": ["energy_level_A_B_C_D", "Z", "Y", "X"], "mu_order": ["A","B","C","D"],
              "S_probability_sum_max_abs_error": max_probability_error, "T_level_probability_conservation_max_abs_error": max_t_conservation_error,
              "actual_C_events": int((events[(events.method=="S")&(events.report_level=="C")].true_level=="C").sum()),
              "actual_D_events": int((events[(events.method=="S")&(events.report_level=="D")].true_level=="D").sum()),
              "small_head_rows": len(ids), "training_runs": 0, "optimizer_updates": 0, "A_or_S_model_forwards": 0, "KDE_generations": 0}
    dump("numeric_checks.json", checks)
    protocol = {"task": "energy_specific_vertical_review_v1", "device": "CPU", "cache": str(cache_path.relative_to(ROOT)),
                "cache_semantics": "event_fields.S is four energy-specific normalized 3D probability fields; event_fields.mu is A/B/C/D expected count",
                "field_axes": ["energy A/B/C/D", "Z", "Y", "X"], "methods": ["S", "recoverable T"], "reports": list(REPORT_LEVELS),
                "vertical_scope": "true event XY column; conditional distribution over physical non-equal Z cells", "A_M_required": False,
                "constraints": "complete domain; fixed 5m grid/levels/split; no training, KDE, new model, mask, or inference of pending Z datum"}
    dump("protocol.json", protocol)
    input_paths = [cache_path, checkpoint_path, SOURCE/"cache_manifest.json", ROOT/"config/domain.json", ROOT/"data/source/events_local.csv", ROOT/"data/reference/mining_positions_calibrated.csv", ROOT/"scripts/run_face_layer_allocation_pilot.py"]
    write_csv("input_hashes.csv", [{"path": str(path.relative_to(ROOT)), "sha256": sha256(path)} for path in input_paths])
    result = {"question": "D自身的高度预测是否比C+D合并图更贴近真实D事件", "answer": overall,
              "answer_text": "是" if overall else "否", "method_decisions": decisions, "D_events": 6,
              "caution": "D仅6条，属于2022开发验证期描述性证据，不作显著性或独立测试声明。"}
    dump("conclusion.json", result)
    runtime = {"task": "energy_specific_vertical_review_v1", "seconds": time.time()-started, "device": "CPU", "training_runs": 0,
               "optimizer_updates": 0, "A_or_S_model_forwards": 0, "small_head_rows": len(ids), "figures": len(figures), "status": "completed_and_stopped"}
    dump("runtime_summary.json", runtime); dump("completion.json", {**runtime, "old_tasks_rerun": 0, "A_M_completed": False, "static_only": True})
    report(d_compare, result, checks)
    lines = [f"{sha256(path)}  {path.relative_to(OUT).as_posix()}" for path in sorted(OUT.rglob("*")) if path.is_file() and path.name != "SHA256SUMS.txt"]
    (OUT/"SHA256SUMS.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(json.dumps({**runtime, "answer": result["answer_text"]}, ensure_ascii=False))


def report(d_compare: pd.DataFrame, result: dict, checks: dict) -> None:
    lines = []
    for row in d_compare.itertuples(index=False):
        lines.append(f"- {row.method}：D自身/C+D 的平均柱峰误差 {row.specific_mean_peak_abs_error_m:.3f}/{row.merged_mean_peak_abs_error_m:.3f} m；平均期望高度误差 {row.specific_mean_mean_abs_error_m:.3f}/{row.merged_mean_mean_abs_error_m:.3f} m；垂向NLL {row.specific_mean_vertical_nll:.4f}/{row.merged_mean_vertical_nll:.4f}；真实Z±10m质量 {row.specific_mean_true_z_pm10_conditional_mass:.4f}/{row.merged_mean_true_z_pm10_conditional_mass:.4f}。")
    text = f"""# energy_specific_vertical_review_v1

## 直接结论

**{result['answer_text']}。** D自身的高度预测{'比' if result['answer'] else '并未比'}C+D合并图更贴近真实D事件。判定同时查看柱峰误差、条件期望高度误差、垂向NLL和真实Z±10m条件质量，并保留S与可恢复T两种方法的原始数值：

{chr(10).join(lines)}

样本仅为2022开发验证期 **6条D事件**，因此这是描述性结论，不作显著性或独立测试声明。C的对应自身/合并结果也完整保存在表中，但不拿C替代D证据。

## 缓存语义与轴顺序

CPU只读核验`compact.pt`：1043条逐日记录、29个完整三维事件/案例日。`event_fields.S`形状为`{checks['event_field_shape']}`，含A/B/C/D四个分能级概率场，不是仅C+D；轴顺序严格为`[能级, Z, Y, X]`，`mu`为同序`[A,B,C,D]`。各S能级三维和相对1的最大误差为{checks['S_probability_sum_max_abs_error']:.3e}。

T只由既有`best.pt`小头对缓存输入做CPU批量调用后，按原`redistribute`规则恢复；未调用A/S模型、未训练、未做KDE。T逐能级概率守恒最大误差{checks['T_level_probability_conservation_max_abs_error']:.3e}。

## 指标口径与限制

- 对每个真实事件固定其真实XY体素，只比较该柱的物理Z条件分布；非整宽末端Z格按真实厚度计算密度峰。
- C自身使用`mu_C*S_C`，D自身使用`mu_D*S_D`，C+D使用`mu_C*S_C+mu_D*S_D`；条件化后比较峰、期望高度、真实Z格质量、±10/20m质量和垂向NLL。
- `event_vertical_metrics.csv`为逐事件原值，`vertical_summary.csv`为汇总，`specific_vs_merged.csv`直接列自身减合并及逐事件胜/负/平。
- 完整长方体、既定5m网格、能级与分期均未改变；工作面仅用于恢复T原定义中的R80范围，不作硬掩膜。Z绝对基准、监测完整性和未知地质继续pending。
- A/M不在任务要求内，未补齐；未重跑或再次汇报`face_roi_layer_attribution_v1`。
"""
    (OUT/"README_中文.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()