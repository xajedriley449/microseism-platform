"""Replay the frozen contender on the 6306 report-assisted coverage cohort."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


OUTPUT = Path(__file__).resolve().parent
PROJECT = OUTPUT.parent
sys.path.insert(0, str(PROJECT))

from compare import ADAPTIVE, COHORTS, RESULTS, SPATIAL, WORKSPACE, digest, paired_interval, replay_rates, scored_rates

sys.path[:0] = [str(SPATIAL), str(ADAPTIVE.parent)]
from catalog import load_site
from frozen_v3 import load_frozen
from kernel_adaptation import rescale_frozen, scales_from_history
from run_attribution import tight_volume


KEY = ["date", "event_id", "source_row"]
GRID = ["ix", "iy", "iz"]
V4 = SPATIAL / "6306"
LEGACY = WORKSPACE / "chazhi_6306_new6/results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
COHORT = V4 / "report_assisted_evidence.csv"
STATE = RESULTS / "6306_forecast_state.json"
MATCHES = (
    (("independent", "local_marked"), ("HM", "T_D2_refit")),
    (("independent", "local_marked"), ("HM", "T_frozen_D2")),
    (("independent", "local_marked"), ("HM", "T_frozen_actual")),
    (("independent", "local_marked"), ("independent", "v4_marked")),
    (("independent", "local_marked"), ("HM", "local_marked")),
    (("HM", "local_marked"), ("HM", "T_D2_refit")),
)


def validate_inputs():
    lock = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    if digest(STATE) != lock["state_sha256"][STATE.name]:
        raise ValueError("Frozen prediction state changed")
    days = pd.read_csv(COHORT)
    days = days[days.eligible_for_coverage_sensitivity.eq(1)].set_index("date")
    if not days.index.is_unique or len(days) != 313 or days.observed_cd.sum() != 139:
        raise ValueError("The report-assisted support differs from its existing audit")
    known_zero = days[days.target_count_basis.eq("raw_report_zero")]
    if len(known_zero) != 19 or not (known_zero.target_original_M.eq(0) & known_zero.target_original_N.eq(0)
                                     & known_zero.target_original_R.eq("系统运行正常")).all():
        raise ValueError("Original coverage evidence does not identify 19 exact zero days")
    counts = days.rename(columns={"observed_cd": "target_cd_count"})
    targets = pd.read_csv(COHORTS / "events.csv", dtype={"site": str, "event_id": str})
    targets = targets[targets.site.eq("6306") & targets.date.isin(days.index) & targets.is_cd.eq(1)][KEY + GRID]
    if targets.duplicated(KEY).any():
        raise ValueError("Target event key is duplicated")
    np.testing.assert_array_equal(targets.groupby("date").size().reindex(days.index, fill_value=0), days.observed_cd)
    return counts, targets


def align(targets, source):
    if source.duplicated(KEY).any():
        raise ValueError("A spatial archive contains duplicate event keys")
    keys = KEY + [column for column in GRID if column in source]
    return targets.merge(source, how="left", on=keys, validate="one_to_one")


def replay_missing(site, frozen, subset, alpha):
    widths = (frozen.settings["all"].sigma_xy, frozen.settings["all"].sigma_xy, frozen.settings["all"].sigma_z)
    days = {day.isoformat(): i for i, day in enumerate(site.dates)}
    frames = []
    for label, targets in subset.groupby("date"):
        idx = days[label]
        original = frozen.day(idx, ("unweighted", "raw_dynamic"))
        base = original["unweighted"].base
        ids = base.source_indices[1:]
        if np.any(site.times[ids] >= idx) or np.any(site.times[ids] < idx - 9):
            raise ValueError("A historical event violates the midnight clock")
        factors = scales_from_history(site.xyz[ids], base.weight[1:], widths, alpha)
        model = rescale_frozen(original["raw_dynamic"], site, widths, factors)
        cells = targets[GRID].to_numpy(int)
        ranks = tight_volume(model.density_field(), cells, site.edges, True)
        out = targets.copy()
        out["mass_nll"] = -np.log(model.at_cells(cells))
        for budget, col in ((0.01, "hit_1"), (0.025, "hit_2p5")):
            out[col] = ranks[budget][0].astype(int)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def collect_space(site, targets, alpha):
    archive = pd.read_csv(ADAPTIVE / "event_scores.csv", dtype={"site": str, "event_id": str})
    archive = archive[archive.site.eq("6306") & archive.method.eq("local_marked")]
    metrics = ["mass_nll", "hit_1", "hit_2p5"]
    local = align(targets, archive[KEY + GRID + metrics])
    needs_replay = local.mass_nll.isna()
    missing = local.loc[needs_replay, KEY + GRID]
    if len(missing) != 2:
        raise ValueError("Expected just two additional spatial targets")
    replayed = replay_missing(site, load_frozen(site), missing, alpha)
    local = pd.concat([local.loc[~needs_replay], replayed], ignore_index=True)
    sources = {"local_marked": local}
    old = pd.read_csv(V4 / "event_scores.csv", dtype={"event_id": str})
    old = old[old.split.eq("evaluation") & old.in_report_assisted.eq(1)]
    for source, name in (("raw_dynamic", "v4_marked"), ("T_D2_refit", "T_D2_refit")):
        sources[name] = old[old.method.eq(source)][KEY + GRID + metrics]

    paper = pd.read_csv(LEGACY, dtype={"event_id": str})
    paper = paper[paper.split.eq("evaluation") & paper.view.eq("XYZ")]
    total_edges = [np.diff(axis) for axis in site.edges]
    voxel_volume = np.prod([edges[targets[col].to_numpy(int)] for edges, col in zip(total_edges, GRID, strict=True)], axis=0)
    for source, name in (("T_Dminus2_all", "T_frozen_D2"), ("T", "T_frozen_actual")):
        method = paper[paper.method.eq(source)]
        rank1 = method[method.budget.eq(0.01)][KEY + ["density_nll", "hit"]].rename(columns={"hit": "hit_1"})
        rank2 = method[method.budget.eq(0.025)][KEY + ["hit"]].rename(columns={"hit": "hit_2p5"})
        rows = align(targets, rank1.merge(rank2, on=KEY, validate="one_to_one"))
        rows["mass_nll"] = rows.density_nll - np.log(voxel_volume)
        sources[name] = rows[KEY + GRID + metrics]

    checked = []
    for name, rows in sources.items():
        paired = align(targets, rows).assign(space=name)
        if paired[metrics].isna().any().any():
            raise ValueError(f"Missing scores or rank for {name}")
        paired["density_nll"] = paired.mass_nll + np.log(voxel_volume)
        checked.append(paired)
    return pd.concat(checked, ignore_index=True), missing


def compare(days, scores, old_hm, independent):
    baseline = pd.read_csv(V4 / "daily_scores.csv")
    baseline = baseline[baseline.cohort.eq("report_assisted") & baseline.method.eq("T_D2_refit")].set_index("date")
    if not baseline.index.is_unique or set(baseline.index) != set(days.index):
        raise ValueError("Missing re-trained D−2 T or HM daily data")
    baseline = baseline.loc[days.index]
    np.testing.assert_array_equal(baseline.n_cd, days.target_cd_count)
    cubes = scores[scores.space.eq("T_D2_refit")].groupby(["date", *GRID]).size()
    factorial = gammaln(cubes + 1).groupby(level="date").sum().reindex(days.index, fill_value=0.0)
    factorial -= gammaln(days.target_cd_count + 1)
    np.testing.assert_allclose(factorial, baseline.factorial_correction, rtol=0, atol=1e-10)
    output, zeros = [], []
    for label, rates in (("HM", old_hm), ("independent", independent)):
        counts = scored_rates("6306", days, label, rates).set_index("date")
        if label == "HM":
            np.testing.assert_allclose(counts.log_score, baseline.count_nll, rtol=0, atol=1e-10)
        for group, subset in (("raw_report_zero", counts.loc[days.target_count_basis.eq("raw_report_zero")]),
                              ("all_cd_zero", counts.loc[days.target_cd_count.eq(0)])):
            zeros.append({"scope": group, "count": label, "days": len(subset),
                          "sum_mu": subset.mu_cd.sum(), "mean_mu": subset.mu_cd.mean(),
                          "brier_any": subset.brier_ge1.mean(), "mean_nll": subset.log_score.mean()})
        for space, events in scores.groupby("space", sort=False):
            losses = events.groupby("date").mass_nll.sum().reindex(days.index, fill_value=0.0)
            result = counts.assign(space=space, count=label, space_mass_nll=losses,
                                   joint_nll=counts.log_score + factorial + losses)
            if label == "HM" and space == "T_D2_refit":
                np.testing.assert_allclose(result.joint_nll, baseline.joint_nll, rtol=0, atol=1e-10)
            output.append(result.reset_index())
    daily = pd.concat(output, ignore_index=True)
    pivot = daily.pivot(index="date", columns=["count", "space"], values="joint_nll")
    contrasts = []
    for candidate, reference in MATCHES:
        delta = pivot[candidate] - pivot[reference]
        (lo, hi), months = paired_interval(delta.to_numpy(), delta.index.str[:7])
        contrasts.append({"candidate": "__".join(candidate), "reference": "__".join(reference),
                          "delta": delta.mean(), "low": lo, "high": hi, "months": months})
    coverage_summary = pd.DataFrame(zeros)
    return daily, coverage_summary, pd.DataFrame(contrasts)


def main():
    days, targets = validate_inputs()
    state = json.loads(STATE.read_text(encoding="utf-8"))
    site = load_site("6306")
    scores, new_targets = collect_space(site, targets, state["local_alpha"])
    benchmark = pd.read_csv(V4 / "daily_scores.csv")
    old_hm = benchmark[benchmark.cohort.eq("report_assisted") & benchmark.method.eq("T_D2_refit")].set_index("date").mu_cd
    independent = replay_rates(site, state, days.index)
    daily, zeros, contrasts = compare(days, scores, old_hm, independent)
    summary = daily.groupby(["count", "space"], as_index=False).agg(
        days=("date", "size"), joint_nll=("joint_nll", "mean"), count_nll=("log_score", "mean"))
    space_summary = scores.groupby("space", as_index=False).agg(
        events=("event_id", "size"), density_nll=("density_nll", "mean"), hits_1=("hit_1", "sum"), hits_2p5=("hit_2p5", "sum"))
    artifacts = {"daily": daily, "events": scores, "summary": summary, "zero_days": zeros,
                 "paired": contrasts, "space_summary": space_summary}
    for name, table in artifacts.items():
        table.to_csv(OUTPUT / f"6306_{name}.csv", index=False)
    inputs = [COHORT, LEGACY, STATE, V4 / "daily_scores.csv", V4 / "event_scores.csv",
              ADAPTIVE / "event_scores.csv", COHORTS / "events.csv", Path(__file__), OUTPUT / "6306方案.md"]
    audit = {"source_sha256": {str(p.relative_to(WORKSPACE)): digest(p) for p in inputs},
             "zero_days": int(days.target_count_basis.eq("raw_report_zero").sum()),
             "additional_local_targets": new_targets[KEY].to_dict(orient="records")}
    (OUTPUT / "6306_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Matched 313 days, 139 targets and 19 report-verified zero days")


if __name__ == "__main__":
    main()
