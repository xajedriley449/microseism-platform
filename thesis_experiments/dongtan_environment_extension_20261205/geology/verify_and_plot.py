"""Paired contrasts, plot, and an unchanged-weight test with the earlier donor prior."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_geology import (
    CACHE, ROOT, HERE, paired_interval, load_source, precise_score, read_csv, read_json,
    save_table, verify_reference, digest, write_json,
)

DONOR = ROOT / "dongtan_multilevel_coupling_20261205/donor/results/prior_6306.npz"


def structure_pairs(origin, output):
    events = read_csv(origin / "event_scores.csv")
    pairs = (("fault_geometry", "fault_distance"), ("fault_goaf", "goaf_geometry"),
             ("fault_goaf_roof", "fault_goaf"))
    summary = []
    prediction = {(row["model"], row["event_id"]): row for row in events}
    for combo, ref in pairs:
        for split in ("evaluation", "extension"):
            paired_rows = [
                (row, prediction[ref, row["event_id"]])
                for row in events if row["model"] == combo and row["split"] == split
            ]
            for group, minimum in (("C+D", 2), ("D", 3)):
                selected = [(row, base) for row, base in paired_rows if int(row["band"]) >= minimum]
                values = np.array([float(row["nll"]) - float(base["nll"]) for row, base in selected])
                if values.size < 3:
                    low, high = "", ""
                else:
                    low, high = paired_interval(values, np.array([row["date"][:7] for row, _ in selected]))
                summary.append({"model": combo, "reference": ref, "split": split, "group": group,
                                "events": len(selected), "delta_nll": float(values.mean()),
                                "ci_low": low, "ci_high": high,
                                "delta_hit_1pct": sum(int(row["hit_1pct"]) - int(base["hit_1pct"]) for row, base in selected),
                                "delta_hit_5pct": sum(int(row["hit_5pct"]) - int(base["hit_5pct"]) for row, base in selected)})
    save_table(output / "structure_pairs.csv", summary)


def donor_sensitivity(origin, output):
    lock_path = CACHE / "locked_weights.json"
    previous = read_json(lock_path)
    assert previous["donor_prior_sha256"] == digest(DONOR)
    alpha = previous["selected"]["C+D"]["direct_d"]
    with np.load(DONOR) as maps:
        donor = alpha * np.log(maps["direct_d"] / maps["geometry"])
    with np.load(origin / "maps.npz") as maps:
        geology = maps["fault_goaf"][0].copy()
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    source = load_source(edges)
    baseline = precise_score(source, np.zeros_like(donor))
    verify_reference(source, baseline)
    prior = precise_score(source, donor)
    prior_reference = {row["event_id"]: row for row in read_csv(CACHE / "event_scores.csv")
                       if row["model"] == "direct_d" and row["group"] == "C+D"}
    for score, event in zip(prior, source.events, strict=True):
        expected = prior_reference[event["event_id"]]
        np.testing.assert_allclose(score, [float(expected[key]) for key in ("xyz_density_nll", "hit_1pct", "hit_5pct")],
                                   rtol=0., atol=1e-9)
    combined = precise_score(source, donor + geology)
    rows = []
    period = np.array([row["split"] for row in source.events])
    months = np.array([row["date"][:7] for row in source.events])
    for split in ("validation", "evaluation", "extension"):
        select = period == split
        differences = combined[select, 0] - prior[select, 0]
        low, high = paired_interval(differences, months[select])
        rows.append({"split": split, "events": int(select.sum()), "donor_only_nll": float(prior[select, 0].mean()),
                     "donor_and_postdated_geology_nll": float(combined[select, 0].mean()),
                     "added_delta_nll": float(differences.mean()), "ci_low": low, "ci_high": high,
                     "donor_hit_1pct": int(prior[select, 1].sum()), "combined_hit_1pct": int(combined[select, 1].sum()),
                     "donor_hit_5pct": int(prior[select, 2].sum()), "combined_hit_5pct": int(combined[select, 2].sum())})
    save_table(output / "donor_sensitivity.csv", rows)
    write_json(output / "donor_sensitivity_note.json",
               {"scope": "Additional sensitivity, combining already selected frozen weights with no new fitting.",
                "donor_selection_sha256": digest(lock_path), "structure_maps_sha256": digest(origin / "maps.npz"),
                "qualification": "Geology is a postdated 2024-04 proxy. Alpha=0.5 is the 2022 selection for C+D as outcome."})


def render(origin, dated, output):
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    records = read_csv(origin / "summary.csv")
    key = ("fault_distance", "fault_geometry", "goaf_geometry", "fault_goaf", "fault_goaf_roof")
    labels = ("断层距离", "断层距离、侧别及端部", "邻采空区几何", "断层＋邻采空区", "再加煤顶高程交互")
    metrics = [next(row for row in records if row["split"] == "evaluation"
                    and row["group"] == "C+D" and row["model"] == name) for name in key]
    older = {r["model"]: r for r in read_csv(dated / "summary.csv") if r["cohort"] == "later_post_archive"}
    old_placebo = [float(row["later_delta"]) for row in read_csv(dated / "placebos.csv")[1:]]
    recent_placebo = [float(row["held_out_delta"]) for row in read_csv(origin / "placebos.csv")[1:]]
    paper_color = "#1D5980"
    diagnostic_color = "#9D6A31"
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), gridspec_kw={"width_ratios": [1.2, 1.]})
    for panel in axes:
        panel.axvline(0, color="#7D8590", linestyle="--", linewidth=.9)
        panel.grid(axis="x", color="#CBD2DC", alpha=.42)
        panel.set_axisbelow(True)
        for k in ("top", "right", "left"):
            panel.spines[k].set_visible(False)
        panel.tick_params(axis="y", length=0)
        panel.set_xlabel("相对冻结 6306 基线的逐震 NLL 差（负值为改善）")
    ax = axes[0]
    for i, row in enumerate(metrics):
        value, low, high = (float(row[k]) for k in ("delta_nll", "ci_low", "ci_high"))
        ax.errorbar(value, i, xerr=[[value - low], [high - value]], fmt="o", ms=6,
                    color=paper_color, linewidth=1.6, capsize=3)
    ax.scatter(recent_placebo, [len(key)] * len(recent_placebo), color=diagnostic_color, marker="|", s=115)
    ax.set(yticks=range(len(key) + 1), yticklabels=(*labels, "组合图循环移位对照"),
           ylim=(len(key) + .65, -.65), xlim=(-.34, .09), title="2024-04 图事后敏感性 ｜ 139 震")
    ax = axes[1]
    ax.scatter([float(older["fault_distance"]["delta_vs_baseline"]),
                float(older["fault_sides_ends"]["delta_vs_baseline"])], [0, 1], color=paper_color, s=36)
    ax.scatter(old_placebo, [2] * len(old_placebo), color=diagnostic_color, marker="|", s=115)
    ax.set(yticks=[0, 1, 2], yticklabels=("断层距离", "断层距离、侧别及端部", "有侧别的移位对照"),
           ylim=(2.6, -.6), xlim=(-.34, .09), title="2023-09 存档图时序对照 ｜ 12 震")
    fig.text(.5, .055, "左图圆点误差线为自然月配对区间。右图是小样本时序检查。竖短线为固定距离循环移位对照。",
             ha="center", fontsize=10, color="#535A64")
    fig.subplots_adjust(left=.17, right=.98, bottom=.18, top=.87, wspace=.7)
    fig.savefig(output / "6306断层与采空区对照.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--postdated", type=Path, default=HERE / "results_v1")
    cli.add_argument("--dated", type=Path, default=HERE / "dated_2023")
    cli.add_argument("--out", type=Path, default=HERE / "verification")
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    structure_pairs(args.postdated, args.out)
    donor_sensitivity(args.postdated, args.out)
    render(args.postdated, args.dated, args.out)

