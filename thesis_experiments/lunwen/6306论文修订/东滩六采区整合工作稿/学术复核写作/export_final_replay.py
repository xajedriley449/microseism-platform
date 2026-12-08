"""Reproduce the 6306 example shown in Chapter 5 from the frozen forecast."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

WORKSPACE = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(WORKSPACE / subdir) for subdir in (
    "dongtan_deep_experiments_20261205/cross_view", "microseism-platform/scripts",
)]
from run_causal_fusion import CACHE, EXT, FLOOR, MAIN, PROJECT, load, marginal_residual, mass_change, memory
from export_thesis_replay import (
    grid_volume, payload, prepare_case, read_json, require, source_hashes, write_standalone, write_text_atomic,
)


def build_case():
    date = "2023-06-09"
    day = pd.Timestamp(date)
    core = WORKSPACE / "dongtan_mainline_review_20261205/core"
    archive = core / "caches/mass_front_only.npy"
    archive_receipt = archive.with_name("mass_front_only_receipt.json")
    scores_path = core / "results/event_scores.csv"
    cohort_path, axes_path = CACHE / "cohort.json", CACHE / "axes.npz"
    sources = source_hashes(
        archive, archive_receipt, cohort_path, axes_path, scores_path,
        PROJECT / "data/source/events_local.csv", MAIN, EXT / "extension_events_local.csv", EXT / "daily_forecasts.csv",
    )
    frozen = read_json(archive_receipt)
    for path, key in ((archive, "cache_sha256"), (cohort_path, "archive_cohort_sha256")):
        require(sources[path.relative_to(WORKSPACE).as_posix()] == frozen[key],
                f"Frozen case input differs from its archive receipt: {path.name}")
    cohorts = read_json(cohort_path)
    matches = [(i, entry) for i, entry in enumerate(cohorts) if entry["date"] == date]
    require(len(matches) == 1 and matches[0][1]["split"] == "evaluation", "Missing or ambiguous evaluation case")
    index, cohort = matches[0]
    with np.load(axes_path, allow_pickle=False) as axes:
        edges = {axis: axes[f"{axis.lower()}_edges"] for axis in "XYZ"}
    volume = grid_volume(edges)
    fields = np.load(archive, mmap_mode="r", allow_pickle=False)
    require(fields.shape == (len(cohorts), *volume.shape), "Frozen field archive disagrees with the case calendar or grid")
    q = fields[index].astype(np.float64)
    require(np.isfinite(q).all() and (q >= 0).all() and abs(q.sum() - 1) < 2e-5, "Invalid frozen location field")
    q = np.maximum(q, FLOOR)
    q /= q.sum()

    events, rates = load()
    asof = rates.at[day, "asof_day"]
    require(asof == day - pd.Timedelta(days=2), "Frozen count forecast has a different cutoff from D−2")
    history, history_count = memory(events.loc[events["day"] <= asof], day, tuple(edges[axis] for axis in "ZYX"),
                                    volume, rates, (10_000, np.inf))
    mu = float(rates.at[day, "mu"])
    require(np.isfinite(mu) and mu >= 0, "Invalid frozen count forecast")
    gate = mu / (mu + 0.35) if history_count else 0.0
    p = mass_change(q, sum(marginal_residual(q, history)) / 3 * gate, 1.0, "all_views")
    ordering = np.argsort(-(p / volume).ravel(), kind="stable")
    cumulative = np.cumsum(volume.ravel()[ordering])
    physical_volume = volume.sum()
    budgets = {}
    for percentage in (1, 5, 10):
        mask = np.zeros(volume.size, dtype=bool)
        n = np.searchsorted(cumulative, physical_volume * percentage / 100 + 1e-10, side="right")
        mask[ordering[:n]] = True
        budgets[str(percentage)] = (mask.reshape(volume.shape), float(volume.ravel()[mask].sum() / physical_volume))

    archive_scores = pd.read_csv(scores_path)
    records = archive_scores.loc[archive_scores["day"].eq(date)
                                 & archive_scores["arm"].eq("front_only/rate_legacy")].set_index("event_id")
    catalog = events.loc[events["day"].eq(day) & events["energy_j"].ge(10_000)].set_index("event_id")
    cohort_ids = {event["event_id"] for event in cohort["events"]}
    require(len(cohort_ids) == len(cohort["events"]) == int(rates.at[day, "count"])
            and records.index.is_unique and set(records.index) == set(catalog.index) == cohort_ids,
            "Frozen occurrence, score log and target-day catalogue disagree on event identities")
    target = []
    for row in cohort["events"]:
        event_id = row["event_id"]
        observed = catalog.loc[event_id]
        position = row["position_zyx"]
        source_row = int(row["source_row"])
        energy = float(observed["energy_j"])
        require(source_row == int(observed["source_row"]) == int(records.at[event_id, "source_row"])
                and row["band"] == (3 if energy >= 100_000 else 2), f"Event metadata mismatch for {event_id}")
        np.testing.assert_allclose(position, observed[["z_m", "local_y_m", "local_x_m"]].to_numpy(dtype=float),
                                   atol=1e-7, rtol=0, err_msg=f"Recorded position mismatch for {event_id}")
        target.append({"id": event_id, "level": "ABCD"[row["band"]], "sourceRow": source_row, "energyJ": energy,
                       **dict(zip("zyx", position, strict=True))})

    case = prepare_case({
        "mine": "东滩煤矿", "face": "6306", "date": date, "asof": asof.date().isoformat(),
        "model": "精简前缘三视图＋近期率校正", "mu": mu, "observed": len(target), "variant": "thesis",
        "variantLabel": "论文主模型", "role": "主留后逐日历史回放", "gridLabel": "6306 正式三维计算域",
        "budgetRule": "按密度降序纳入完整体素，累计体积不超过名义预算",
    }, p, mu * p, edges, target, sources, budgets=budgets)
    frozen_cells = {event["event_id"]: event["cell"] for event in cohort["events"]}
    for event in case["events"]:
        scored = records.loc[event["id"]]
        require(event["cell"] == frozen_cells[event["id"]], f"Frozen voxel index mismatch for {event['id']}")
        np.testing.assert_allclose(event["density_nll"], scored["xyz_nll"], atol=1e-9, rtol=0)
        for percentage in (1, 5):
            require(event["hit"][str(percentage)] == scored[f"hit{percentage}"],
                    f"{percentage}% hit differs from the frozen score for {event['id']}")
    execution = {
        "memory_count": history_count,
        "gate": gate,
        "chainage_d2_m": float(rates.at[day, "chainage_d2_m"]),
    }
    return case, execution, mu * p, edges, budgets


def write_figure(path, case, expected, edges, budgets):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import PowerNorm

    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei"], "axes.unicode_minus": False, "font.size": 11})
    fig = plt.figure(figsize=(11.4, 6.3), layout="constrained")
    layout = fig.add_gridspec(2, 2, height_ratios=(1.1, 1))
    ax_xy, ax_yz, ax_xz, summary = (fig.add_subplot(key) for key in (layout[0, 0], layout[0, 1], layout[1, 0], layout[1, 1]))
    projections = [(ax_xy, 0, "X", "Y"), (ax_xz, 1, "X", "Z"), (ax_yz, 2, "Y", "Z")]
    maximum = case["sharedMax"]
    target = case["events"]
    for ax, axis, horizontal, vertical in projections:
        mesh = ax.pcolormesh(edges[horizontal], edges[vertical], expected.sum(axis=axis),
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
    summary.text(0.02, 0.72, f"目标日 {case['date']}　资料截止 {case['asof']}", fontsize=11)
    summary.text(0.02, 0.55, f"预计达阈次数 {case['mu']:.2f}　实测 {len(target)} 起")
    summary.text(0.02, 0.38, f"三维命中　前1%  {case['budgets']['1']['hits']}/{len(target)}"
                             f"　　 前5%  {case['budgets']['5']['hits']}/{len(target)}")
    summary.text(0.02, 0.22, "青线 1%体积投影　棕线 5%体积投影　× 实测震源", color="#364358", fontsize=9.5)
    axis = summary.inset_axes([0.03, 0.11, 0.82, 0.053])
    fig.colorbar(mesh, cax=axis, orientation="horizontal")
    axis.set_xlabel("投影单元期望次数")
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Output directory for the HTML, receipt, and figure")
    args = parser.parse_args()
    case, execution, expected, edges, budgets = build_case()
    out = args.out
    write_standalone(out / "6306正式模型离线回放.html", payload([case]))
    receipts = {key: case[key] for key in ("date", "asof", "model", "mu", "observed", "shape", "events", "budgets", "sources")}
    receipts.update(execution)
    receipt_path = out / "6306终稿模型回放.json"
    write_text_atomic(receipt_path, json.dumps(receipts, ensure_ascii=False, indent=2, allow_nan=False))
    write_figure(out / "6306终稿模型回放.png", case, expected, edges, budgets)
    print(receipt_path)


if __name__ == "__main__":
    main()
