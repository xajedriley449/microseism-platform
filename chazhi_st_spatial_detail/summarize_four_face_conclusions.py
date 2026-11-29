"""Consolidate the primary four-face comparisons from their paired archived forecasts."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from report_plots import plot_setup


EXPERIMENTS = Path(__file__).resolve().parent / "next_experiments"
FUSION = EXPERIMENTS / "spatial_fusion_6307"
OUT = EXPERIMENTS / "four_face_conclusions"
FACES = ("6306", "1208", "7303", "7304")
ENERGY_KJ = {"6306": 10, "1208": 10, "7303": 5, "7304": 5}
ARMS = {
    "cold": ("stat_static_layout", "stat_plan_nominal", "stat_plan_mix", "cnn_plan_mix"),
    "rolling": ("stat_engineering", "stat_7days", "stat_4plus3", "cnn_7days"),
}
COHORT = {"cold": "all_eligible", "rolling": "full"}
EVENT_KEYS = ["date", "event_id", "ix", "iy"]


def load_scores(face, mode, published):
    root = FUSION / mode / "whole_face" / face
    arms = ARMS[mode]
    days = pd.read_csv(root / "daily_scores.csv")
    events = pd.read_csv(root / "event_scores.csv", dtype={"event_id": str})
    if mode == "rolling":
        days = days.loc[days.availability.eq("full")]
    reference_days = days.loc[days.model.eq(arms[0]), ["date", "events"]].set_index("date").sort_index()
    events = events.loc[events.date.isin(reference_days.index)]
    reference_events = events[events.model.eq(arms[0])].set_index(EVENT_KEYS).sort_index()
    assert reference_events.index.is_unique and reference_days.index.is_unique
    result = []
    for arm in arms:
        d = days.loc[days.model.eq(arm)].set_index("date").sort_index()
        e = events.loc[events.model.eq(arm)].set_index(EVENT_KEYS).sort_index()
        pd.testing.assert_frame_equal(d[["events"]], reference_days)
        pd.testing.assert_index_equal(e.index, reference_events.index)
        if len(e) != d.events.sum():
            raise ValueError(f"Event and daily denominators disagree for {face} {arm}")
        p = published.loc[(face, mode, COHORT[mode], arm)]
        metrics = {"days": len(d), "events": len(e), "hit_5": int(e.hit_5.sum()),
                   "mass_nll": e.mass_nll.mean(), "count_nll": d.count_nll.mean(),
                   "count_brier": d.count_brier.mean(), "expected_events": d.expected_count.sum()}
        for name, value in metrics.items():
            np.testing.assert_allclose(value, p[name], rtol=1e-8, atol=1e-8)
        result.append({"site": face, "threshold_kj": ENERGY_KJ[face], "stage": mode, "cohort": COHORT[mode],
                       "model": arm, **metrics, "hit_5_fraction": metrics["hit_5"] / len(e),
                       "area_for_80pct_events_pct": p.area80_pct})
    return result


def plot(scores, destination):
    plt = plot_setup()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4), layout="constrained")
    sites = list(FACES)
    x = np.arange(len(sites))
    for ax, (stage, base, model, title, labels) in zip(axes, (
        ("cold", "stat_plan_nominal", "stat_plan_mix", "采前 · 只给布局和推进计划", ("名义计划", "四种计划混合")),
        ("rolling", "stat_engineering", "stat_7days", "开采后 · 工程条件相同", ("只用工况", "工况＋7天真实矿震")),
    )):
        frame = scores[scores.stage.eq(stage)].set_index(["model", "site"])
        for arm, position, color, label in zip((base, model), (-.19, .19), ("#88a4b4", "#147867"), labels):
            values = frame.loc[arm].reindex(sites)
            heights = 100 * values.hit_5_fraction
            bars = ax.bar(x + position, heights, width=.34, color=color, label=label)
            ax.bar_label(bars, labels=[f"{h:.0f}%" for h in heights], fontsize=9, padding=2)
        n = frame.loc[model].reindex(sites).events
        ax.set_xticks(x, [f"{s}\n{v}起" for s, v in zip(sites, n)])
        ax.set(ylim=(0, 101), title=title, ylabel="落入每日最高风险5%面积的事件比例 (%)")
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=9, loc="upper left", frameon=False)
    fig.suptitle("四个工作面轮流留出测试", fontsize=15, fontweight="bold")
    fig.supxlabel("左图包含全部可评分日，右图使用7天历史完整的日期。每组柱子比较同一批事件。", fontsize=10)
    fig.savefig(destination, dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    published = pd.read_csv(FUSION / "assessment" / "all_metrics.csv", dtype={"site": str})
    published = published[published.scope.eq("whole_face")].set_index(["site", "mode", "cohort", "model"])
    rows = [entry for face in FACES for mode in ARMS for entry in load_scores(face, mode, published)]
    scores = pd.DataFrame(rows)
    scores.to_csv(OUT / "per_face.csv", index=False)
    combined = scores.groupby(["stage", "cohort", "model"], sort=False, as_index=False)[["days", "events", "hit_5"]].sum()
    combined["event_weighted_hit_5_fraction"] = combined.hit_5 / combined.events
    combined.to_csv(OUT / "event_weighted_coverage.csv", index=False)
    plot(scores, OUT / "四工作面热点覆盖.png")
    records = [
        FUSION / "protocol.json",
        *(FUSION / "assessment" / name for name in ("all_metrics.csv", "all_paired.csv", "weights_verified.csv",
                                                   "multiscale_comparison.csv", "recorded_advance_states.csv")),
        EXPERIMENTS / "cold_start_extension" / "decision_scorecard.csv",
        EXPERIMENTS / "cold_start_extension" / "strata" / "prelaunch_strata_availability.json",
        EXPERIMENTS / "two_window_visuals" / "slow_rapid_score_differences.csv",
        EXPERIMENTS / "temporal_increment" / "visuals" / "engineering" / "score_differences.csv",
        OUT / "per_face.csv", OUT / "event_weighted_coverage.csv",
    ]
    archive = {"scope": "Four-face development evidence; no observed 6307 test outcomes",
               "threshold_kj": ENERGY_KJ, "development_split": "whole_face",
               "cold": {"primary": "stat_plan_mix", "controls": ["stat_static_layout", "stat_plan_nominal"],
                        "schedule_weights": {"nominal": 0.5, "slow": 1/6, "fast": 1/6, "stop_resume": 1/6},
                        "target_event_input": False},
               "rolling": {"primary": "stat_7days", "control": "stat_engineering", "lags_days": [8,7,6,5,4,3,2],
                           "history_pooling": "one unordered observed window with separate band coverage",
                           "unavailable_window": "engineering forecast under the engineering information actually known"},
               "sources_sha256": {p.relative_to(EXPERIMENTS).as_posix(): sha256(p.read_bytes()).hexdigest()
                                  for p in records}}
    (OUT / "study_snapshot.json").write_text(json.dumps(archive, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(combined.to_string(index=False))


if __name__ == "__main__":
    main()
