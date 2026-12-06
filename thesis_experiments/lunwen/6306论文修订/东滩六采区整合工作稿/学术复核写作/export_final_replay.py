"""Reproduce the 6306 example shown in Chapter 5 from the frozen forecast."""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[4]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKSPACE / "dongtan_deep_experiments_20261205/cross_view"))
sys.path.insert(0, str(WORKSPACE / "microseism-platform/scripts"))
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, mass_change, memory
from export_thesis_replay import payload, prepare_case, write_standalone

day = pd.Timestamp("2023-06-09")
date = day.strftime("%Y-%m-%d")
core = WORKSPACE / "dongtan_mainline_review_20261205/core"
archive = core / "caches/mass_front_only.npy"
csv = core / "results/event_scores.csv"
cohort_path, axes_path = CACHE / "cohort.json", CACHE / "axes.npz"
index, cohort = next((i, entry) for i, entry in enumerate(json.loads(cohort_path.read_text(encoding="utf-8")))
                     if entry["date"] == date)
with np.load(axes_path) as axes:
    edges = {axis: axes[f"{axis.lower()}_edges"] for axis in "XYZ"}
dx, dy, dz = (np.diff(edges[axis]) for axis in "XYZ")
volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
q = np.maximum(np.load(archive, mmap_mode="r")[index].astype(np.float64), FLOOR)
q /= q.sum()
events, rates = load()
history, history_count = memory(events, day, tuple(edges[axis] for axis in "ZYX"),
                                volume, rates, (10_000, np.inf))
mu = float(rates.at[day, "mu"])
asof = rates.at[day, "asof_day"].strftime("%Y-%m-%d")
gate = mu / (mu + 0.35) if history_count else 0.0
p = mass_change(q, sum(marginal_residual(q, history)) / 3 * gate, 1.0, "all_views")
assert abs(p.sum() - 1) < 1e-10
ordering = np.argsort(-(p / volume).ravel(), kind="stable")
cumulative = np.cumsum(volume.ravel()[ordering])
physical_volume = volume.sum()
budgets = {}
for percentage in (1, 5, 10):
    mask = np.zeros(volume.size, dtype=bool)
    n = np.searchsorted(cumulative, physical_volume * percentage / 100 + 1e-10, side="right")
    mask[ordering[:n]] = True
    budgets[str(percentage)] = mask.reshape(volume.shape), float(mask @ volume.ravel() / physical_volume)

archive_scores = pd.read_csv(csv)
records = archive_scores.loc[archive_scores["day"].eq(date)
                             & archive_scores["arm"].eq("front_only/rate_legacy")].set_index("event_id")
raw = events.set_index("event_id")
target = [{"id": row["event_id"], "level": "ABCD"[row["band"]], "sourceRow": int(row["source_row"]),
           "energyJ": float(raw.at[row["event_id"], "energy_j"]),
           **dict(zip("zyx", row["position_zyx"], strict=True))}
          for row in cohort["events"]]
assert len(target) == int(rates.at[day, "count"])
sources = {}
for path in (archive, cohort_path, axes_path, csv):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    sources[path.relative_to(WORKSPACE).as_posix()] = digest
case = prepare_case({"mine": "东滩煤矿", "face": "6306", "date": date, "asof": asof,
                     "model": "精简前缘三视图＋近期率校正", "mu": mu, "observed": len(target),
                     "variantLabel": "论文主模型",
                     "role": "主留后逐日历史回放", "gridLabel": "6306 正式三维计算域",
                     }, p, mu * p, edges, target, sources, budgets=budgets)
for event in case["events"]:
    scored = records.loc[event["id"]]
    np.testing.assert_allclose(event["density_nll"], scored["xyz_nll"], atol=1e-10)
    assert all(event["hit"][str(pct)] == scored[f"hit{pct}"] for pct in (1, 5))
page = OUT / "6306正式模型离线回放.html"
write_standalone(page, payload([case]))
page.write_text(page.read_text(encoding="utf-8").replace(
    '${current.date} · ${current.model}',
    '${current.date} · 资料截止 ${current.asof} · ${current.model}'),
    encoding="utf-8")
receipts = {key: case[key] for key in ("date", "asof", "model", "mu", "observed", "shape", "events", "budgets", "sources")}
receipts.update(memory_count=history_count, gate=gate, chainage_d2_m=float(rates.at[day,"chainage_d2_m"]))
(OUT / "6306终稿模型回放.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2), encoding="utf-8")

plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False, "font.size": 11})
fig = plt.figure(figsize=(11.4, 6.3), layout="constrained")
layout = fig.add_gridspec(2, 2, height_ratios=(1.1, 1))
ax_xy, ax_yz, ax_xz, summary = (fig.add_subplot(key) for key in (layout[0,0], layout[0,1], layout[1,0], layout[1,1]))
projections = [(ax_xy, 0, "X", "Y"), (ax_xz, 1, "X", "Z"), (ax_yz, 2, "Y", "Z")]
maximum = max((mu * p).sum(axis=axis).max() for _,axis,_,_ in projections)
for ax, axis, horizontal, vertical in projections:
    mesh = ax.pcolormesh(edges[horizontal], edges[vertical], (mu * p).sum(axis=axis),
                         norm=PowerNorm(0.5, vmin=0, vmax=maximum), cmap="Blues", shading="flat")
    for pct, shade in (("5", "#a7702d"), ("1", "#087b83")):
        mask = budgets[pct][0].any(axis=axis)
        if mask.any() and not mask.all():
            centers = [0.5 * (edges[key][1:] + edges[key][:-1]) for key in (horizontal, vertical)]
            ax.contour(*centers, mask, levels=[0.5], colors=[shade], linewidths=[1.1])
    ax.scatter([e[horizontal.lower()] for e in target], [e[vertical.lower()] for e in target],
               marker="x", c="#ab322c", linewidths=1.7, s=42, zorder=6)
    ax.set_title(horizontal + vertical, loc="left", fontweight="bold")
    ax.set(xlabel=horizontal + " / m", ylabel=vertical + " / m")
    ax.spines[["top", "right"]].set_visible(False)
summary.set_axis_off()
summary.text(0.02, 0.92, "6306　冻结模型回放", fontsize=16, weight="bold")
summary.text(0.02, 0.72, f"目标日 {date}　资料截止 {asof}", fontsize=11)
summary.text(0.02, 0.55, f"预计达阈次数 {mu:.2f}　实测 {len(target)} 起")
summary.text(0.02, 0.38, f"三维命中　前1%  {case['budgets']['1']['hits']}/{len(target)}"
                         f"　　 前5%  {case['budgets']['5']['hits']}/{len(target)}")
summary.text(0.02, 0.22, "青线 1%体积投影　棕线 5%体积投影　× 实测震源", color="#364358", fontsize=9.5)
axis = summary.inset_axes([0.03, 0.11, 0.82, 0.053])
fig.colorbar(mesh, cax=axis, orientation="horizontal")
axis.set_xlabel("投影单元期望次数")
fig.savefig(OUT / "6306终稿模型回放.png", dpi=200, facecolor="white")
print(OUT / "6306终稿模型回放.json")

