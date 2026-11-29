"""Cross-check archived 6306 neural view ablations without model refitting."""

from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[3]
MAIN = WORKSPACE / "chazhi_6306_new6/results"
GAP = MAIN / "new6_t_gap_ablation_v1/event_metrics.csv"
JOINT = MAIN / "new6_spatial_evidence_synthesis_v1/source_snapshots/joint/event_metrics.csv"
CALENDAR = WORKSPACE / "chazhi_st_release_benchmark/cohorts/days.csv"
KEYS = ["date", "event_id", "source_row", "seed"]
SEEDS = {42, 43, 44}
CUT = "2023-09-01"
PAIR_METRICS = ["density_nll", "hit_5", "hit_10", "distance_5_m", "distance_10_m", "hit_1", "hit_2p5"]


def conditional_rows(path):
    rows = pd.read_csv(path)
    rows = rows[rows.split.eq("evaluation") & rows.view.eq("XYZ")].copy()
    if not set(rows.seed).issubset(SEEDS):
        raise ValueError(f"Unexpected seed in {path}")
    return rows


def read_arm(rows, method, metrics):
    selection = rows.loc[rows.arm.eq(method), KEYS + metrics].set_index(KEYS).sort_index()
    if (not selection.index.is_unique or len(selection) != 139 * len(SEEDS)
            or set(selection.index.get_level_values("seed")) != SEEDS):
        raise ValueError(f"Incomplete evaluation support for {method}")
    return selection


def interval(deltas, block):
    dates = pd.to_datetime(deltas.index.get_level_values("date"))
    block_ids = (dates.strftime("%Y-%m") if block == "month"
                 else (dates - pd.Timestamp("2023-01-01")).days // 14)
    daily = pd.DataFrame({"block": block_ids, "delta": deltas.to_numpy()})
    blocks = daily.groupby("block", sort=True).delta.agg(["sum", "size"])
    indices = np.random.default_rng(20261122).integers(len(blocks), size=(8000, len(blocks)))
    draws = blocks["sum"].to_numpy()[indices].sum(1) / blocks["size"].to_numpy()[indices].sum(1)
    low, high = np.quantile(draws, [.025, .975])
    return len(blocks), low, high


def main():
    gap, original = map(conditional_rows, (GAP, JOINT))
    long_metrics = PAIR_METRICS[:-2]
    tight = {"hit_0.01": "hit_1", "hit_0.025": "hit_2p5"}
    triplet = read_arm(gap, "T", long_metrics)
    triplet_old = read_arm(original, "T", ["density_nll", *tight]).rename(columns=tight)
    baseline_old = read_arm(original, "D", ["density_nll", *tight]).rename(columns=tight)
    baseline = read_arm(gap, "D_xy_xz", long_metrics)
    for new, old in ((triplet, triplet_old), (baseline, baseline_old)):
        if not new.index.equals(old.index):
            raise ValueError("Original and retrained event keys are not identical")
        np.testing.assert_allclose(new.density_nll, old.density_nll, rtol=0, atol=2e-6)
    calendar = pd.read_csv(CALENDAR, dtype={"site": str})
    strict_days = calendar.loc[calendar.site.eq("6306") & calendar.split.eq("evaluation")
                               & calendar.event_process_strict.eq(1), "date"]
    if strict_days.nunique() != 254:
        raise ValueError("The stored strict evaluation window changed")
    differences = []
    paired = []
    for arm in ("D_xy_xz", "D_xy_yz", "D_xz_yz"):
        duet = read_arm(gap, arm, long_metrics)
        metrics = list(long_metrics)
        three, two = triplet, duet
        if arm == "D_xy_xz":
            three, two = (lhs.join(rhs[list(tight.values())]) for lhs, rhs in ((triplet, triplet_old), (duet, baseline_old)))
            metrics = PAIR_METRICS
        year = three.index.get_level_values("date")
        strict = year.isin(strict_days)
        windows = (("all", year >= "2023-01-01"), ("before_september", year < CUT),
                   ("september_onward", year >= CUT), ("strict_all", strict),
                   ("strict_september_onward", strict & (year >= CUT)))
        for name, mask in windows:
            for metric in metrics:
                selected_three, selected_two = three.loc[mask, metric], two.loc[mask, metric]
                difference = selected_three - selected_two
                line = {"dual": arm, "window": name, "metric": metric,
                        "events": len(difference.index.droplevel("seed").unique()),
                        "dual_result": selected_two.mean(), "triple_result": selected_three.mean(),
                        "delta": difference.mean()}
                for block in ("month", "14day"):
                    n, low, high = interval(difference, block)
                    line.update({f"{block}_blocks": n, f"{block}_lower": low, f"{block}_upper": high})
                differences.append(line)
        for metric in metrics:
            difference = (three[metric] - two[metric]).unstack("seed")
            difference.columns = [f"delta_seed_{seed}" for seed in difference.columns]
            paired.append(difference.assign(dual=arm, metric=metric, mean_delta=difference.mean(axis=1)).reset_index())
    pd.DataFrame(differences).to_csv(HERE / "summary.csv", index=False)
    pd.concat(paired, ignore_index=True).to_csv(HERE / "paired_events.csv", index=False)
    print(f"Aligned 139 events and 3 seeds for each arm. "
          f"Largest per-event density-NLL differences between the two archives: "
          f"T={abs(triplet.density_nll - triplet_old.density_nll).max():.3g}, "
          f"D={abs(baseline.density_nll - baseline_old.density_nll).max():.3g}.")


if __name__ == "__main__":
    main()
