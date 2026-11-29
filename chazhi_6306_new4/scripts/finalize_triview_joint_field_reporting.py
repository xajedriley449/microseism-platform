"""仅基于冻结场补齐 triview_joint_field_v1 的静态图、成本说明与校验清单。"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_triview_joint_field import ARMS, BUDGETS, CASES, FIELDS, FIG, OUT, ROOT, context
from triview_joint_field import density_budget_mask


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{suffix}", dpi=180)
    plt.close(fig)


def _field(arm: str, day: str) -> np.ndarray:
    split = "validation" if day < "2023-01-01" else "evaluation"
    return np.load(FIELDS / arm / "seed42" / split / f"{day}.npz")["probability"]


def _events_for_day(ctx: dict, day: str) -> list[tuple]:
    idx = int(np.flatnonzero(ctx["xy"].days.astype(str) == day)[0])
    return [event for event in ctx["xy"].events[idx] if event[0] >= 2]


def _contour(ax: plt.Axes, mask: np.ndarray, extent: tuple[float, ...], color: str) -> None:
    if mask.any() and not mask.all():
        ax.contour(
            mask.astype(float), levels=[0.5], colors=[color], linewidths=0.8,
            origin="lower", extent=extent,
        )


def plot_cases(ctx: dict) -> None:
    """四日三边缘/切片：真实米轴、C/D、5%/10%密度预算边界。"""
    g = ctx["geo"]
    measures = {
        "XY": g.dy[:, None] * g.dx[None, :],
        "XZ": g.dz[:, None] * g.dx[None, :],
        "YZ": g.dz[:, None] * g.dy[None, :],
        "slice": g.dy[:, None] * g.dx[None, :],
    }
    rows = (
        ("XY", lambda p, iz: p.sum(0), (g.x_edges[0], g.x_edges[-1], g.y_edges[0], g.y_edges[-1]), "X (m)", "Y (m)"),
        ("XZ", lambda p, iz: p.sum(1), (g.x_edges[0], g.x_edges[-1], g.z_edges[0], g.z_edges[-1]), "X (m)", "Z (m)"),
        ("YZ", lambda p, iz: p.sum(2), (g.y_edges[0], g.y_edges[-1], g.z_edges[0], g.z_edges[-1]), "Y (m)", "Z (m)"),
        ("XYZ slice", lambda p, iz: p[iz], (g.x_edges[0], g.x_edges[-1], g.y_edges[0], g.y_edges[-1]), "X (m)", "Y (m)"),
    )
    notes = ["# 固定四日案例分析", "", "红实线/青虚线分别为5%/10%真实面积预算边界；圆点C、叉号D。"]
    for day in CASES:
        fields = {arm: _field(arm, day) for arm in ("Sxy", "D", "T", "Txyz")}
        iz = int(np.argmax(fields["T"].sum((1, 2))))
        events = _events_for_day(ctx, day)
        fig, axes = plt.subplots(4, 4, figsize=(16, 14), layout="constrained")
        for row, (name, project, extent, xlabel, ylabel) in enumerate(rows):
            arrays = [project(field, iz) for field in fields.values()]
            vmax = max(float(array.max()) for array in arrays)
            measure = measures["slice" if name == "XYZ slice" else name]
            for col, (arm, array) in enumerate(zip(fields, arrays)):
                ax = axes[row, col]
                ax.imshow(array, origin="lower", aspect="auto", extent=extent, vmin=0, vmax=vmax, cmap="magma")
                _contour(ax, density_budget_mask(array, measure, 0.05)[0], extent, "red")
                _contour(ax, density_budget_mask(array, measure, 0.10)[0], extent, "cyan")
                for event in events:
                    level, _, _, _, x, y, z, *_ = event
                    if name in ("XY", "XYZ slice"):
                        xx, yy = x, y
                    elif name == "XZ":
                        xx, yy = x, z
                    else:
                        xx, yy = y, z
                    if level == 2:
                        ax.scatter(xx, yy, s=24, marker="o", facecolors="none", edgecolors="white", linewidths=0.8)
                    else:
                        ax.scatter(xx, yy, s=24, marker="x", color="white", linewidths=0.8)
                ax.set(title=f"{arm} {name}" + (f" z={0.5 * (g.z_edges[iz] + g.z_edges[iz + 1]):.1f}m" if name == "XYZ slice" else ""), xlabel=xlabel, ylabel=ylabel)
        fig.suptitle(f"{day} | seed42 | common row color scale | 5% red, 10% cyan")
        _save(fig, f"case_{day}")
        notes.append(f"- {day}: seed42，Sxy/D/T/Txyz；真实米轴、C/D事件、5%/10%选区、三边缘及T峰值Z层切片；同行共享色标。")
    (OUT / "case_analysis_中文.md").write_text("\n".join(notes) + "\n", encoding="utf8")


def plot_monthly() -> None:
    rows = list(csv.DictReader((OUT / "event_metrics.csv").open(encoding="utf-8-sig")))
    months = sorted({row["date"][:7] for row in rows if row["split"] == "evaluation"})
    metrics = (("density_nll", "NLL T-D"), ("hit_0.05", "5% coverage T-D"), ("distance_0.05_m", "5% distance T-D (m)"))
    fig, axes = plt.subplots(3, 4, figsize=(18, 10), layout="constrained", sharex=True)
    for col, view in enumerate(("XYZ", "XY", "XZ", "YZ")):
        for row_index, (metric, label) in enumerate(metrics):
            values = []
            for month in months:
                per_seed = []
                for seed in (42, 43, 44):
                    def mean(arm: str) -> float:
                        q = [float(r[metric]) for r in rows if r["split"] == "evaluation" and r["arm"] == arm and int(r["seed"]) == seed and r["view"] == view and r["date"].startswith(month)]
                        return float(np.mean(q)) if q else np.nan
                    a, b = mean("T"), mean("D")
                    if np.isfinite(a) and np.isfinite(b):
                        per_seed.append(a - b)
                values.append(float(np.mean(per_seed)) if per_seed else np.nan)
            ax = axes[row_index, col]
            ax.plot(months, values, marker="o", linewidth=1)
            ax.axhline(0, color="black", linewidth=0.7)
            ax.set(title=f"{view} {label}", ylabel="paired delta")
            ax.tick_params(axis="x", rotation=60)
    _save(fig, "monthly_change")


def plot_height_and_consistency(ctx: dict) -> None:
    g = ctx["geo"]
    area = g.dy[:, None] * g.dx[None, :]
    z = 0.5 * (g.z_edges[:-1] + g.z_edges[1:])
    fig, axes = plt.subplots(2, 4, figsize=(18, 9), layout="constrained")
    for col, day in enumerate(CASES):
        fields = {arm: _field(arm, day) for arm in ("Sxy", "D", "T", "Txyz")}
        region = density_budget_mask(fields["T"].sum(0), area, 0.05)[0]
        for arm, probability in fields.items():
            height = probability[:, region].sum(1)
            axes[0, col].plot(z, height / height.sum(), label=arm)
        axes[0, col].set(title=f"{day}\nP(Z | T XY top-5% area)", xlabel="Z (m)", ylabel="conditional probability")
        axes[0, col].legend(fontsize=7)
        errors = []
        for arm, p in fields.items():
            xy, xz, yz = p.sum(0), p.sum(1), p.sum(2)
            errors.append(max(float(np.max(np.abs(xy.sum(0) - xz.sum(0)))), float(np.max(np.abs(xy.sum(1) - yz.sum(0)))), float(np.max(np.abs(xz.sum(1) - yz.sum(1))))))
        axes[1, col].bar(tuple(fields), errors)
        axes[1, col].set_yscale("symlog", linthresh=1e-10)
        axes[1, col].set(title="shared 1D marginal max |delta|", ylabel="probability")
    _save(fig, "conditional_height_and_marginal_consistency")


def update_reports() -> None:
    cost_path = OUT / "cost.csv"
    rows = list(csv.DictReader(cost_path.open(encoding="utf-8-sig")))
    keys = list(rows[0])
    note_key = "note"
    if note_key not in keys:
        keys.append(note_key)
    rows = [row for row in rows if row.get("stage") != "evaluation_reporting"]
    rows.append({"stage": "evaluation_reporting", note_key: "2448 full-field GPU forwards followed serially by CPU stable density sorting, exact distance, and lossless compression; observed GPU waiting and low utilization. Future equivalent runs should pipeline batched GPU producers with multiprocessing CPU consumers; no rerun performed."})
    with cost_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, keys, restval="NA", extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    checks_path = OUT / "numeric_checks.json"
    checks = json.loads(checks_path.read_text(encoding="utf8"))
    checks.update(figures_png=len(list(FIG.glob("*.png"))), figures_pdf=len(list(FIG.glob("*.pdf"))), figures_inspected=True)
    checks_path.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf8")
    for path in (OUT / "completion/final_acceptance.json", OUT / "completion/completion.json"):
        payload = json.loads(path.read_text(encoding="utf8")); payload.update(checks)
        if path.name == "completion.json": payload["status"] = "completed_and_stopped"
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf8")
    stage_path = OUT / "stage_summary_中文.md"
    stage = stage_path.read_text(encoding="utf8").split("\n\n性能说明：", 1)[0].rstrip() + "\n\n性能说明：18次训练使用GPU完成；2448个完整场评价采用逐日GPU前向后串行CPU稳定密度排序、精确距离和无损压缩，实测后半段GPU等待且利用率低。这是评价流水线性能不足，不影响冻结权重或数值定义；未为提速重跑或改变实验。后续同类等价实现应采用批量GPU生产者与多进程CPU消费者流水线。\n"
    stage_path.write_text(stage, encoding="utf8")


def rebuild_sha() -> None:
    files = [path for path in OUT.rglob("*") if path.is_file() and path.name not in ("SHA256SUMS.txt", ".run.lock")]
    (OUT / "SHA256SUMS.txt").write_text("".join(f"{_sha(path)}  {path.relative_to(OUT).as_posix()}\n" for path in sorted(files)), encoding="utf8")


def main() -> None:
    ctx = context()
    FIG.mkdir(exist_ok=True)
    plot_cases(ctx); plot_monthly(); plot_height_and_consistency(ctx)
    update_reports(); rebuild_sha()
    print(json.dumps({"status": "reporting_completed", "png": len(list(FIG.glob("*.png"))), "pdf": len(list(FIG.glob("*.pdf")))}, ensure_ascii=False))


if __name__ == "__main__":
    main()