"""Freeze one independent count model per mine and score the crossed forecasts."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln

from count_model import load_count_packet, predict_count


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
RESULTS = PROJECT / "results"
SHARED = WORKSPACE / "chazhi_st_release_benchmark"
COHORTS = SHARED / "cohorts"
EVENT_PROCESS = WORKSPACE / "chazhi_st_event_process"
ARCHIVE = EVENT_PROCESS / "results/v1"
SPATIAL = EVENT_PROCESS / "results/v4_energy_attribution"
ADAPTIVE = WORKSPACE / "chazhi_st_adaptive_octree/adaptive_kde/results"
STRESS = WORKSPACE / "chazhi_st_cross_workface/zero_activity_stress_v3/results"

sys.path[:0] = [str(EVENT_PROCESS), str(SHARED), str(ADAPTIVE.parent.parent)]
from catalog import load_site
from replay import paired_interval
from score_daily_counts import score_row


SITES = ("6306", "1208")
COUNT_CANDIDATES = ("history9", "recent_day", "mining_recent_day")
SHAPES = {"6306": {"validation": (119, 33), "evaluation": (254, 137)},
          "1208": {"validation": (31, 56), "evaluation": (120, 105)}}
MAIN = {"6306": "T_D2_refit", "1208": "XYZ_MS"}
FIELDS = ("main", "v4_marked", "local_marked")
MINING_COLUMNS = ("advance_d2_m", "advance_d4_d2_m", "advance_d8_d2_m")
KEYS = ["site", "date", "event_id"]
VOXEL = ["ix", "iy", "iz"]
DETAILS = ["source_row", *VOXEL]
PAIRS = (
    (("independent", "local_marked"), ("HM", "main")),
    (("independent", "main"), ("HM", "main")),
    (("HM", "local_marked"), ("HM", "main")),
    (("independent", "local_marked"), ("HM", "local_marked")),
    (("independent", "local_marked"), ("independent", "main")),
    (("independent", "v4_marked"), ("HM", "main")),
    (("independent", "local_marked"), ("independent", "v4_marked")),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, content):
    path.write_text(json.dumps(content, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def input_digests():
    paths = [PROJECT / "方案.md", PROJECT / "count_model.py", Path(__file__),
             COHORTS / "days.csv", COHORTS / "events.csv", COHORTS / "manifest.json",
             ARCHIVE / "daily_scores.csv", ARCHIVE / "run_metadata.json",
             EVENT_PROCESS / "catalog.py", SHARED / "score_daily_counts.py",
             ADAPTIVE / "selection.json", ADAPTIVE / "event_scores.csv", ADAPTIVE / "daily_scores.csv",
             STRESS / "daily_inputs.csv", STRESS / "daily_predictions.csv"]
    paths.extend(SPATIAL / site / "model_state.json" for site in SITES)
    return {path.relative_to(WORKSPACE).as_posix(): digest(path) for path in paths}


def shared_cohort(site, split):
    days = pd.read_csv(COHORTS / "days.csv", dtype={"site": str})
    days = days[days.site.eq(site) & days.split.eq(split) & days.event_process_strict.eq(1)].set_index("date")
    if not days.index.is_unique or days.target_cd_count.isna().any():
        raise ValueError("Shared daily target support is ambiguous")
    expected_days, expected_events = SHAPES[site][split]
    if (len(days), days.target_cd_count.sum()) != (expected_days, expected_events):
        raise ValueError(f"Unexpected support for {site} {split}")
    return days


def count_archive(site, split, dates):
    archive = pd.read_csv(ARCHIVE / "daily_scores.csv", dtype={"site": str})
    rows = archive[archive.site.eq(site) & archive.split.eq(split) & archive.cohort.eq("strict")
                   & archive.method.isin(COUNT_CANDIDATES)]
    if rows.duplicated(["date", "method"]).any() or len(rows) != len(dates) * len(COUNT_CANDIDATES):
        raise ValueError(f"Incomplete v1 forecast archive for {site}/{split}")
    for _, arm in rows.groupby("method"):
        aligned = arm.set_index("date").reindex(dates.index)
        np.testing.assert_array_equal(aligned.n_cd, dates.target_cd_count)
        expected = aligned.mu - aligned.n_cd * np.log(aligned.mu) + gammaln(aligned.n_cd + 1)
        np.testing.assert_allclose(aligned.count_nll, expected, rtol=0, atol=1e-10)
    return rows


def freeze():
    selected = {}
    output = []
    adaptive = read_json(ADAPTIVE / "selection.json")["selected"]
    state_hashes = {}
    for site in SITES:
        days = shared_cohort(site, "validation")
        archived = count_archive(site, "validation", days)
        losses = archived.groupby("method").count_nll.mean()
        best = min(COUNT_CANDIDATES, key=lambda method: losses[method])
        selected[site] = best
        for method in COUNT_CANDIDATES:
            output.append({"site": site, "method": method, "validation_days": len(days),
                           "n_cd": int(days.target_cd_count.sum()), "count_nll": float(losses[method]),
                           "chosen": method == best})
        state_file = RESULTS / f"{site}_forecast_state.json"
        dump(state_file, {"site": site, "count": load_count_packet(site, best),
                          "spatial": read_json(SPATIAL / site / "model_state.json"),
                          "local_alpha": adaptive[site]["local"]})
        state_hashes[state_file.name] = digest(state_file)
        print(f"{site} selected {best} ({losses[best]:.6f}/day)", flush=True)
    pd.DataFrame(output).to_csv(RESULTS / "validation.csv", index=False)
    dump(RESULTS / "selection.json", {"selected": selected, "state_sha256": state_hashes, "files": input_digests()})


def actual_counts(site):
    event_days = site.times.astype(int)
    return np.bincount(event_days[site.energy_j >= 10000], minlength=len(site.dates))


def replay_rates(site, state, dates):
    day_index = {day.isoformat(): i for i, day in enumerate(site.dates)}
    history = actual_counts(site)
    rates = {}
    for label in dates:
        day = day_index[label]
        mining = dict(zip(MINING_COLUMNS, site.mining[day], strict=True))
        rates[label] = predict_count(state["count"], history[:day], mining)
    return pd.Series(rates, name="mu_cd").rename_axis("date")


def check_count_replay(site, state):
    validation = shared_cohort(site.name, "validation")
    holdout = shared_cohort(site.name, "evaluation")
    method = state["count"]["method"]
    max_error = 0.0
    result = None
    for split, days in (("validation", validation), ("evaluation", holdout)):
        expected = count_archive(site.name, split, days).query("method == @method").set_index("date").mu.reindex(days.index)
        actual = replay_rates(site, state, days.index)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
        max_error = max(max_error, float((actual - expected).abs().max()))
        result = actual
    return result, max_error


def scored_rates(site, days, method, mu):
    records = []
    mu = mu.reindex(days.index)
    if not np.isfinite(mu).all() or (mu <= 0).any():
        raise ValueError(f"Non-positive or absent rates for {site}/{method}")
    for target_date, n_cd, rate in zip(days.index, days.target_cd_count, mu, strict=True):
        base = {"site": site, "date": target_date, "method": method, "n_cd": int(n_cd), "mu_cd": float(rate)}
        row = score_row(base, cap=20, mean_as_poisson=True)
        p_one = row["p_ge1"] - row["p_ge2"]
        brier012 = ((1.0 - row["p_ge1"] - (n_cd == 0)) ** 2 + (p_one - (n_cd == 1)) ** 2
                    + (row["p_ge2"] - (n_cd >= 2)) ** 2)
        records.append({**row, "mu_cd": float(rate), "brier_012plus": brier012})
    return pd.DataFrame(records)


def space_archive(site, days):
    shared = pd.read_csv(COHORTS / "events.csv", dtype={"site": str, "event_id": str})
    targets = shared[shared.site.eq(site) & shared.date.isin(days.index) & shared.is_cd.eq(1)]
    targets = targets[KEYS + DETAILS]
    np.testing.assert_array_equal(targets.groupby("date").size().reindex(days.index, fill_value=0), days.target_cd_count)
    factorial = gammaln(targets.groupby(["date", *VOXEL]).size() + 1).groupby(level="date").sum()
    factorial = factorial.reindex(days.index, fill_value=0.0) - gammaln(days.target_cd_count + 1)
    archived = pd.read_csv(ADAPTIVE / "event_scores.csv", dtype={"site": str, "event_id": str})
    tables = []
    for field in FIELDS:
        source_method = MAIN[site] if field == "main" else field
        arm = archived[archived.site.eq(site) & archived.method.eq(source_method)]
        keep = [*KEYS, *DETAILS, "mass_nll", "density_nll", "hit_1", "hit_2p5", "realized_1", "realized_2p5"]
        if len(arm) != len(targets):
            raise ValueError(f"Spatial archive support differs for {site}/{field}")
        merged = targets.merge(arm[keep], on=[*KEYS, *DETAILS], validate="one_to_one", how="left")
        if not np.isfinite(merged[["mass_nll", "density_nll"]].to_numpy()).all():
            raise ValueError(f"Unresolved spatial event key for {site}/{field}")
        tables.append(merged.assign(space=field))
    return pd.concat(tables, ignore_index=True), factorial


def crossed_daily(site, days, space, factorial, reference, alternative):
    archive = pd.read_csv(ADAPTIVE / "daily_scores.csv", dtype={"site": str})
    anchor = archive[archive.site.eq(site) & archive.method.eq(MAIN[site])].set_index("date")
    if not anchor.index.is_unique or set(anchor.index) != set(days.index):
        raise ValueError("HM does not cover the complete common cohort")
    anchor = anchor.reindex(days.index)
    np.testing.assert_array_equal(anchor.n_cd, days.target_cd_count)
    np.testing.assert_allclose(anchor.factorial_correction, factorial, rtol=0, atol=1e-10)
    count_tables = [scored_rates(site, days, label, rates)
                    for label, rates in (("HM", reference), ("independent", alternative))]
    joined = []
    for count_scores in count_tables:
        current = count_scores.set_index("date").rename(columns={"method": "count", "log_score": "count_nll"})
        count_name = current["count"].iat[0]
        if count_name == "HM":
            np.testing.assert_allclose(current.count_nll, anchor.count_nll, rtol=0, atol=1e-10)
        for field, points in space.groupby("space"):
            mass_sum = points.groupby("date").mass_nll.sum().reindex(days.index, fill_value=0.0)
            delta = mass_sum + factorial
            block = current.assign(space=field, spatial_mass_nll=mass_sum, factorial_correction=factorial,
                                   joint_nll=current.count_nll + delta)
            if count_name == "HM" and field == "main":
                np.testing.assert_allclose(block.joint_nll, anchor.joint_nll, rtol=0, atol=1e-10)
            joined.append(block.reset_index())
    return pd.concat(joined, ignore_index=True)


def compare_sites(daily, events):
    records, hit_records = [], []
    for site, site_days in daily.groupby("site"):
        by_arm = {key: values.set_index("date") for key, values in site_days.groupby(["count", "space"])}
        for candidate, reference in PAIRS:
            preferred = by_arm[candidate]
            baseline = by_arm[reference]
            delta = preferred.joint_nll - baseline.joint_nll
            count_delta = preferred.count_nll - baseline.count_nll
            space_delta = preferred.spatial_mass_nll - baseline.spatial_mass_nll
            np.testing.assert_allclose(delta, count_delta + space_delta, rtol=0, atol=1e-10)
            month = delta.index.str[:7]
            (lo, hi), month_blocks = paired_interval(delta.to_numpy(), month)
            (count_lo, count_hi), _ = paired_interval(count_delta.to_numpy(), month)
            (space_lo, space_hi), _ = paired_interval(space_delta.to_numpy(), month)
            identity = {"site": site, "candidate": "__".join(candidate), "reference": "__".join(reference)}
            records.append({**identity, "days": len(delta), "months": month_blocks, "joint_delta": delta.mean(),
                            "joint_low": lo, "joint_high": hi, "count_delta": count_delta.mean(),
                            "count_low": count_lo, "count_high": count_hi, "space_delta": space_delta.mean(),
                            "space_low": space_lo, "space_high": space_hi})

        spatial = events[events.site.eq(site)].pivot(index=KEYS, columns="space", values=["hit_1", "hit_2p5"])
        for candidate, reference in (("local_marked", "main"), ("local_marked", "v4_marked")):
            for budget in ("hit_1", "hit_2p5"):
                hits = spatial[budget][candidate] - spatial[budget][reference]
                if hits.notna().all():
                    hit_records.append({"site": site, "candidate": candidate, "reference": reference,
                                        "budget": budget, "n_events": len(hits), "gained": int(hits.gt(0).sum()),
                                        "lost": int(hits.lt(0).sum())})
    return pd.DataFrame(records), pd.DataFrame(hit_records)


def zero_window(site, state):
    manifest = pd.read_csv(COHORTS / "days.csv", dtype={"site": str}).set_index(["site", "date"]).loc[site.name]
    days = manifest[manifest.zero_stress.eq(1)]
    if len(days) != 57 or days.zero_stress_double_reconciled.sum() != 56 or not days.sos_cd_count.eq(0).all():
        raise ValueError("Zero event day support differs from the prior audit")
    source = pd.read_csv(STRESS / "daily_inputs.csv")
    audited = source[source["scope"].eq("zero_stress")].set_index("date")
    if not audited.index.is_unique or set(audited.index) != set(days.index):
        raise ValueError("Stress input archive does not align with joint benchmark")
    np.testing.assert_array_equal(audited.loc[days.index, "n_cd"], 0)
    if not audited.daily_advance_direct_m.eq(0).all():
        raise ValueError("Stress window has nonzero progress")
    holdout_hm = pd.read_csv(ADAPTIVE / "daily_scores.csv", dtype={"site": str})
    if holdout_hm[holdout_hm.site.eq("1208")].date.isin(days.index).any():
        raise ValueError("Revisit which HM forecast is eligible for the zero window")
    by_model = {"independent": replay_rates(site, state, days.index),
                "history9": audited.history9_unfloored_cd_mean + 1e-6}
    comparison = pd.read_csv(STRESS / "daily_predictions.csv")
    rows = comparison[comparison.scope.eq("zero_stress") & comparison.arm.eq("h0_1208_frozen")]
    if rows.duplicated("date").any() or set(rows.date) != set(days.index):
        raise ValueError("Frozen 1208 local H0 is missing stress dates")
    by_model["local_H0"] = rows.set_index("date").mu
    outputs = []
    for method, rates in by_model.items():
        scored = scored_rates(site.name, days.assign(target_cd_count=0), method, rates)
        scored["double_reconciled"] = scored.date.map(days.zero_stress_double_reconciled).astype(int)
        outputs.append(scored)
    return pd.concat(outputs, ignore_index=True)


def evaluate():
    lock = read_json(RESULTS / "selection.json")
    if input_digests() != lock["files"]:
        raise ValueError("Frozen baseline or selection inputs differ")
    for name, expected in lock["state_sha256"].items():
        if digest(RESULTS / name) != expected:
            raise ValueError(f"Frozen state changed: {name}")
    daily_out, events_out, audit = [], [], {}
    release_daily = pd.read_csv(ADAPTIVE / "daily_scores.csv", dtype={"site": str})
    for name in SITES:
        state = read_json(RESULTS / f"{name}_forecast_state.json")
        site = load_site(name)
        rates, error = check_count_replay(site, state)
        days = shared_cohort(name, "evaluation")
        forecast, correction = space_archive(name, days)
        hm = release_daily[release_daily.site.eq(name) & release_daily.method.eq(MAIN[name])].set_index("date").mu_cd
        daily_out.append(crossed_daily(name, days, forecast, correction, hm, rates))
        events_out.append(forecast)
        audit[name] = {"model": state["count"]["method"], "max_rate_replay_difference": error,
                       "days": len(days), "events": int(days.target_cd_count.sum())}
        if name == "1208":
            pressure = zero_window(site, state)
    days = pd.concat(daily_out, ignore_index=True)
    events = pd.concat(events_out, ignore_index=True)
    pairs, hit_pairs = compare_sites(days, events)
    summary = days.groupby(["site", "count", "space"], as_index=False).agg(
        days=("date", "size"), observed=("n_cd", "sum"), predicted=("mu_cd", "sum"),
        count_nll=("count_nll", "mean"), spatial_mass_nll=("spatial_mass_nll", "mean"),
        joint_nll=("joint_nll", "mean"), brier_any=("brier_ge1", "mean"),
        brier_multiple=("brier_ge2", "mean"), brier_012plus=("brier_012plus", "mean"),
    )
    space_summary = events.groupby(["site", "space"], as_index=False).agg(
        events=("event_id", "size"), density_nll=("density_nll", "mean"),
        hits_1=("hit_1", lambda values: values.sum(min_count=1)),
        hits_2p5=("hit_2p5", lambda values: values.sum(min_count=1)),
    )
    pressure_summary = pd.concat([
        group.groupby("method", as_index=False).agg(days=("date", "size"), total_mu=("mu_cd", "sum"),
                                                      nll=("log_score", "mean"), brier=("brier_ge1", "mean")).assign(scope=scope)
        for scope, group in (("all_57", pressure), ("double_56", pressure[pressure.double_reconciled.eq(1)]))
    ])
    tables = {"daily": days, "events": events, "summary": summary, "pairs": pairs, "space_summary": space_summary,
              "hit_pairs": hit_pairs, "zero_window": pressure, "zero_window_summary": pressure_summary}
    for name, table in tables.items():
        table.fillna("").to_csv(RESULTS / f"{name}.csv", index=False)
    dump(RESULTS / "evaluation_audit.json", audit)
    print("Both sites passed common dates, events, count replay and exact factorial checks", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "evaluate"))
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "freeze":
        freeze()
    else:
        evaluate()


if __name__ == "__main__":
    main()
