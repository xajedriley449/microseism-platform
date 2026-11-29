"""Score the actual thesis mixture and independent forecasts on the same days."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


OUT = Path(__file__).resolve().parent
PROJECT = OUT.parent
ROOT = PROJECT.parent
ARTIFACTS = PROJECT / "results"
BASELINES = {
    "XYZ_MS": OUT / "1208_xyz_ms_event_scores.csv",
    "thesis_90KDE_10XYZ": OUT / "1208_xyz_mixture_events.csv",
}
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
PAIRS = (
    ("independent_local", "thesis_90KDE_10XYZ_HM"),
    ("independent_v4", "thesis_90KDE_10XYZ_HM"),
    ("local_HM", "thesis_90KDE_10XYZ_HM"),
    ("v4_HM", "thesis_90KDE_10XYZ_HM"),
    ("independent_local", "XYZ_MS_HM"),
)


def index_baseline(frame, old, check_members):
    scores = frame[frame.site.eq("1208") & frame.space.eq("main")].set_index(KEYS)
    paired = old.set_index(KEYS).reindex(scores.index)
    if len(scores) != 105 or scores.index.has_duplicates or paired.mass_nll.isna().any():
        raise ValueError("Source row, voxel, or event IDs differ from the frozen forecast cohort")
    if check_members:
        np.testing.assert_allclose(paired.mass_nll, scores.mass_nll, atol=3e-5, rtol=0)
    return paired.reset_index()


def paired_interval(values):
    blocks = values.groupby(values.index.str[:7]).agg(["sum", "size"])
    draws = np.random.default_rng(71023).integers(len(blocks), size=(10000, len(blocks)))
    means = blocks["sum"].to_numpy()[draws].sum(axis=1) / blocks["size"].to_numpy()[draws].sum(axis=1)
    return np.quantile(means, (0.025, 0.975)), len(blocks)


def main():
    original_events = pd.read_csv(ARTIFACTS / "events.csv", dtype={"site": str, "event_id": str})
    original_daily = pd.read_csv(ARTIFACTS / "daily.csv", dtype={"site": str})
    day_scores = original_daily[original_daily.site.eq("1208")]
    anchor = day_scores[day_scores["count"].eq("HM") & day_scores.space.eq("main")].set_index("date")
    if not anchor.index.is_unique or len(anchor) != 120:
        raise ValueError("The common HM forecast archive does not contain 120 unique dates")

    parts = []
    for name, path in BASELINES.items():
        fields = pd.read_csv(path, dtype={"event_id": str})
        targets = index_baseline(original_events, fields, check_members=name == "XYZ_MS")
        cell_counts = targets.groupby(["date", "ix", "iy", "iz"]).size()
        daily_events = cell_counts.groupby("date").sum().reindex(anchor.index, fill_value=0)
        correction = gammaln(cell_counts + 1).groupby("date").sum().reindex(anchor.index, fill_value=0)
        correction -= gammaln(daily_events + 1)
        np.testing.assert_array_equal(anchor.n_cd, daily_events)
        np.testing.assert_allclose(anchor.factorial_correction, correction, rtol=0, atol=1e-10)
        space = targets.groupby("date").mass_nll.sum().reindex(anchor.index, fill_value=0)
        joint = anchor.assign(arm=f"{name}_HM", space=name, spatial_mass_nll=space,
                              joint_nll=anchor.count_nll + space + correction)
        if name == "XYZ_MS":
            np.testing.assert_allclose(joint.joint_nll, anchor.joint_nll, rtol=0, atol=1e-10)
        parts.append(joint.reset_index())

    for counter, spatial, name in (
        ("independent", "local_marked", "independent_local"), ("independent", "v4_marked", "independent_v4"),
        ("HM", "local_marked", "local_HM"), ("HM", "v4_marked", "v4_HM"),
    ):
        selected = day_scores[day_scores["count"].eq(counter) & day_scores.space.eq(spatial)].set_index("date")
        if set(selected.index) != set(anchor.index) or not selected.index.is_unique:
            raise ValueError(f"Daily event support differs for {name}")
        selected = selected.reindex(anchor.index)
        np.testing.assert_array_equal(selected.n_cd, anchor.n_cd)
        np.testing.assert_allclose(selected.factorial_correction, anchor.factorial_correction, rtol=0, atol=1e-10)
        parts.append(selected.assign(arm=name).reset_index())
    daily = pd.concat(parts, ignore_index=True)
    report = daily.groupby("arm", as_index=False).agg(days=("date", "size"), events=("n_cd", "sum"),
        joint_nll=("joint_nll", "mean"), count_nll=("count_nll", "mean"), spatial_sum_per_day=("spatial_mass_nll", "mean"))
    aligned = daily.pivot(index="date", columns="arm", values="joint_nll")
    pairs = []
    for candidate, reference in PAIRS:
        delta = aligned[candidate] - aligned[reference]
        interval, count = paired_interval(delta)
        pairs.append({"candidate": candidate, "reference": reference, "days": len(delta), "months": count,
                      "delta_joint_nll": delta.mean(), "lower": interval[0], "upper": interval[1]})
    daily.to_csv(OUT / "1208_thesis_joint_daily.csv", index=False)
    report.to_csv(OUT / "1208_thesis_joint_summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(OUT / "1208_thesis_joint_pairs.csv", index=False)
    print(report.to_string(index=False), flush=True)
    print(pd.DataFrame(pairs).to_string(index=False), flush=True)
    sources = [*BASELINES.values(), ARTIFACTS / "events.csv", ARTIFACTS / "daily.csv"]
    (OUT / "1208_thesis_joint_input_sha256.json").write_text(json.dumps({
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
