"""Audit forward transfer without modifying any archived inputs or scoring files."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import gaussian_filter
from scipy.special import softmax
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
MAIN = ROOT / "dongtan_mainline_review_20261205" / "transfer"
MATCH = ROOT / "dongtan_validation_optimization_20261205" / "cross"
sys.path[:0] = [str(MAIN), str(MATCH)]

from run_adaptive_transfer import (
    DESIGN_6307, FAMILIES, GRID, MINING_ORDER, POLICIES, REGISTERED_DRAWING,
    THRESHOLDS, _read, _sha, _top_hits, _write, evaluate, fit_offset,
    front_factors, inputs, mapped_events, mass_for, ratio, receiver_grid,
    register_plan, restrict, select,
)
from run_fixed_cohort_transfer import Replay


def assigned_inventory(replay, originals):
    rows = []
    for face in MINING_ORDER:
        source = originals[face]
        common = replay.events[face]
        points = shapely.points(common[["u_m", "v_m"]].to_numpy())
        previous = MINING_ORDER[:MINING_ORDER.index(face)]
        on_face = shapely.covers(replay.polygons[face], points)
        on_prior_goaf = np.zeros(len(common), dtype=bool)
        if previous:
            on_prior_goaf = shapely.covers(shapely.union_all([replay.polygons[f] for f in previous]), points)
        has_source_tags = "place" in common.columns and "remark" in common.columns
        pattern = f"{face}|63上{face[-2:]}"
        tags_location = common["place"].str.contains(pattern, na=False) if has_source_tags else None
        tags_remark = common["remark"].str.contains(pattern, na=False) if has_source_tags else None
        for threshold, event_filter in {"all": 0, **THRESHOLDS}.items():
            # Valid catalog intake already excludes energies at or below zero.
            keep = common["energy_j"].ge(event_filter)
            seen = common.loc[keep]
            rows.append({
                "face": face, "threshold": threshold, "source_total": int(source["energy_j"].ge(event_filter).sum()),
                "common_total": len(seen), "inside_actual_outline": int((keep & on_face).sum()),
                "inside_earlier_face_outline": int((keep & ~on_face & on_prior_goaf).sum()),
                "overlap_of_own_and_earlier": int((keep & on_face & on_prior_goaf).sum()),
                "inside_other_100m_buffer": int((keep & ~on_face & ~on_prior_goaf).sum()),
                "location_tag": int((keep & tags_location).sum()) if has_source_tags else None,
                "remark_only": int((keep & ~tags_location & tags_remark).sum()) if has_source_tags else None,
                "earliest": str(seen["day"].min().date()), "latest": str(seen["day"].max().date()),
            })
            if has_source_tags:
                assert (tags_location | tags_remark).all()
    return pd.DataFrame(rows)


def lagged_history(times, cells, day, geometry, lag):
    age = (np.datetime64(day, "D") - times).astype("timedelta64[D]").astype(int)
    eligible = age >= lag
    recent = eligible & (age <= 90)
    n_recent = int(recent.sum())
    if not n_recent:
        return int(eligible.sum()), 0, None
    weights = np.exp(-(age[recent] - 2) / 30.0)
    matrix = np.bincount(cells[recent], weights, minlength=len(geometry["support"])).reshape(geometry["shape"])
    smoothed = gaussian_filter(matrix, sigma=12, mode="constant").ravel()[geometry["support"]]
    return int(eligible.sum()), n_recent, smoothed / smoothed.sum()


def check_receiver(replay, out):
    """Hold outcomes fixed and delay release of local catalog observations only."""
    receiver, donors = MINING_ORDER[-1], MINING_ORDER[:-1]
    choices_file = MATCH / "results" / "frozen_choices.csv"
    choice = pd.read_csv(choices_file, dtype={"face": str}).query("face == '6306' and policy == 'fading'")
    setting = {(x.threshold, x.family): (x.alpha, x.half) for x in choice.itertuples()
               if x.timing in ("end0", "static")}
    geometry = replay.geometry[100][receiver]
    history_dates, history_cells = replay.history_rows(receiver)
    all_outcomes = replay.events[receiver].query("energy_j >= 10000")
    transfers = {t: replay.transfer(receiver, donors, 100, t) for t in THRESHOLDS}
    scores = []
    for day, events in all_outcomes.groupby("day", sort=True):
        primary_front = replay.base(receiver, 100, "lagged_front", "end0", day)
        if primary_front is None:
            family = "static"
            base = replay.base(receiver, 100, "static", "static", day)[0]
        else:
            family = "lagged_front"
            base = primary_front[0]
        reference_count = replay.state(receiver, 100, day)[0]
        for lag in (2, 3, 4, 7):
            prior, recent, history = lagged_history(history_dates, history_cells, day, geometry, lag)
            if lag == 2:
                existing = replay.state(receiver, 100, day)
                assert (prior, recent) == existing[:2]
                if recent:
                    np.testing.assert_allclose(history, existing[2], rtol=0, atol=1e-14)
            for threshold, j in THRESHOLDS.items():
                observed = events.loc[events["energy_j"].ge(j)]
                if observed.empty:
                    continue
                cells = geometry["support_index"][observed["cell"].to_numpy()]
                alpha, half = setting[(threshold, family)]
                standard, _ = mass_for(base, transfers[threshold], history, prior, recent, 0, 0)
                adjusted, weight = mass_for(base, transfers[threshold], history, prior, recent, alpha, half)
                for mass in (standard, adjusted):
                    np.testing.assert_allclose(mass.sum(), 1, atol=1e-12, rtol=0)
                scores.append(observed[["event_id", "day", "energy_j"]].assign(
                    threshold=threshold, assumed_catalog_lag_days=lag, reference_prior_cd=reference_count,
                    available_prior_cd=prior, available_recent_cd=recent, plane_input=family,
                    effective_weight=weight, baseline_nll=-np.log(standard[cells]),
                    donor_nll=-np.log(adjusted[cells]), baseline_hits=_top_hits(standard, cells, .20),
                    donor_hits=_top_hits(adjusted, cells, .20),
                ))
    scored = pd.concat(scores, ignore_index=True)
    assert not scored.duplicated(["threshold", "event_id", "assumed_catalog_lag_days"]).any()
    scored["delta_nll"] = scored["donor_nll"] - scored["baseline_nll"]
    old = pd.read_csv(MATCH / "results" / "event_scores.csv", dtype={"face": str})
    old = old.query("face == '6306' and buffer_m == 100 and policy == 'fading'")
    archived = old.query("(family == 'lagged_front' and timing == 'end0') or family == 'static'")
    d2 = scored.query("assumed_catalog_lag_days == 2")
    left = d2.merge(archived, left_on=["event_id", "threshold", "plane_input"],
                    right_on=["event_id", "threshold", "family"], validate="one_to_one")
    assert len(left) == len(d2)
    np.testing.assert_allclose(left["donor_nll"], left["nll"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(left["delta_nll"], left["delta"], atol=1e-10, rtol=0)
    subsets = {"known_front": scored.query("plane_input == 'lagged_front'"), "with_static_fallback": scored}
    parts = []
    for available, data in subsets.items():
        parts.extend([
            data.assign(front_rule=available, phase="all"),
            data.query("reference_prior_cd < 10").assign(front_rule=available, phase="D2_fixed_early"),
            data.query("reference_prior_cd >= 10").assign(front_rule=available, phase="D2_fixed_mature"),
        ])
    summary = pd.concat(parts).groupby(["front_rule", "phase", "threshold", "assumed_catalog_lag_days"],
                                     as_index=False).agg(
        events=("event_id", "size"), counted_dates=("day", "nunique"), baseline_nll=("baseline_nll", "mean"),
        donor_nll=("donor_nll", "mean"), delta_nll=("delta_nll", "mean"),
        weight=("effective_weight", "mean"), baseline_hits=("baseline_hits", "sum"), donor_hits=("donor_hits", "sum"),
    )
    scored.to_csv(out / "strict_6306_scores.csv", index=False)
    summary.to_csv(out / "strict_6306_summary.csv", index=False)
    return {"archived_events_reproduced": len(left), "events_without_causal_front": {
        t: int(d2.query("plane_input == 'static'")["threshold"].eq(t).sum()) for t in THRESHOLDS},
        "candidate_source": str(choices_file), "event_release_lags_calendar_days": [2, 3, 4, 7],
        "controls": "frozen gain rule, held target cohort, shared front, same local history in donor and baseline",
        "early_window": "frozen count as of D−2, delay is applied to the candidate and baseline inputs only"}


def candidate_scores(geometry, archives, monthly, daily):
    return pd.concat([
        evaluate(face, MINING_ORDER[:index], threshold, geometry, archives, family, monthly, daily, GRID, scores=False)
        for index, face in enumerate(MINING_ORDER[1:], 1) for family in FAMILIES for threshold in THRESHOLDS
    ], ignore_index=True)


def check_design(source, replay, registration, out):
    design = _read(DESIGN_6307)
    assert _sha(ROOT / design["source"]["file"]) == design["source"]["sha256"]
    assert _sha(REGISTERED_DRAWING) == registration["original_dxf_sha256"]
    snapshot = pd.Timestamp(design["source"]["native_last_save_local"])
    cutoff_day = snapshot.tz_localize(None).normalize()
    plan, neighbors, alignment = register_plan(design, registration, replay.polygons)
    earlier_only = MINING_ORDER[1:-1]
    results, choices = [], []
    descriptors = [
        ("strict_snapshot", False, False), ("pre_6306_selection", False, True),
        ("strict_snapshot_common_100m_selection_and_donors", True, False),
    ]
    shared_tuning = None
    for radius in (100, 250):
        geometry = replay.geometry[radius]
        original = {f: mapped_events(source[f], geometry[f]) for f in MINING_ORDER}
        trimmed = {f: d.loc[d["day"].lt(cutoff_day)].copy() for f, d in original.items()}
        assert all(len(trimmed[f]) == len(original[f]) for f in MINING_ORDER)
        candidate = candidate_scores(geometry, trimmed, replay.monthly, replay.daily)
        assert candidate["day"].lt(cutoff_day).all()
        if radius == 100:
            shared_tuning = select(candidate)[0]
        plan_geom = restrict(receiver_grid(plan, list(neighbors.values()), 5), plan, radius)
        active = plan_geom["support"]
        archive_npz = MAIN / "results" / f"6307_scenarios_{radius}m.npz"
        with np.load(archive_npz) as data:
            np.testing.assert_array_equal(data["support"].ravel(), active)
            for case, for_common, prior_only in descriptors:
                pool = candidate.loc[candidate["face"].isin(earlier_only)] if prior_only else candidate
                settings = shared_tuning if for_common else select(pool)[0]
                fit_archives = replay.events if for_common else trimmed
                assert all(rows["day"].lt(cutoff_day).all() for rows in fit_archives.values())
                for threshold in THRESHOLDS:
                    donor_ratio = ratio(plan_geom, fit_offset(MINING_ORDER, threshold, geometry, fit_archives))
                    for stage in ("static", "100", "200", "400"):
                        family = "static" if stage == "static" else "lagged_front"
                        base = plan_geom["log_base"][active].copy()
                        if stage != "static":
                            lower, upper = plan.bounds[1], plan.bounds[3]
                            factors = front_factors(plan_geom, float(stage), float(stage), lower, upper)[0][active]
                            base += np.log(factors)
                        baseline = softmax(base)
                        for policy in POLICIES:
                            alpha, half = settings[(threshold, family, policy)]
                            mass, _ = mass_for(base, donor_ratio, None, 0, 0, alpha, half)
                            old = data[f"{threshold}_{stage}_{policy}"].ravel()[active]
                            if case == "strict_snapshot":
                                np.testing.assert_allclose(mass, old, rtol=0, atol=1e-12)
                            results.append({
                                "case": case, "radius_m": radius, "threshold": threshold, "stage": stage,
                                "policy": policy, "initial_weight": alpha, "half_life_events": half,
                                "tv_from_geometry": np.abs(mass - baseline).sum() / 2,
                                "tv_from_original": np.abs(mass - old).sum() / 2,
                            })
                dates = pool.groupby("face")["day"].agg(["min", "max"]).astype(str)
                if for_common and radius != 100:
                    dates = candidate.groupby("face")["day"].agg(["min", "max"]).astype(str)
                choices.append({"radius": radius, "case": case, "selection_dates": dates.to_dict("index"),
                                "donor_maximum_dates": {f: str(d["day"].max()) for f, d in fit_archives.items()}})
    table = pd.DataFrame(results)
    assert len(table.query("case == 'strict_snapshot'")) == 48
    table.to_csv(out / "6307_chronological_sensitivity.csv", index=False)
    return {
        "design_snapshot": str(snapshot), "conservative_archive_cutoff": str(cutoff_day),
        "exact_reproduction_maps": 48, "conditions": "one event already assumed, no recipient seismic input",
        "design_orientation_degrees": alignment["advance_degrees_from_common_u"],
        "nearest_goaf_distance_m": min(alignment["neighbor_polygon_distance_m"].values()),
        "neighbor_distances_m": alignment["neighbor_polygon_distance_m"], "provenance": choices,
    }


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    _, originals, _, registration, _, _, _ = inputs()
    replay = Replay()
    inventory = assigned_inventory(replay, originals)
    inventory.to_csv(out / "common_domain_attribution.csv", index=False)
    print("Donor attribution inventory complete", flush=True)
    receiver_check = check_receiver(replay, out)
    print("Archived target scores and delayed release sensitivity complete", flush=True)
    design_check = check_design(originals, replay, registration, out)
    print("Plan snapshot and receiver-independent selection complete", flush=True)
    _write(out / "verification.json", {
        "receiver": receiver_check, "scenario": design_check,
        "runner_sha256": _sha(Path(__file__)),
        "files": {path.name: _sha(path) for path in sorted(out.glob("*.csv"))},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args().out.resolve())
