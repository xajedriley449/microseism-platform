"""Join matched whole-face maps, held-out events, engineering states and spatial zones."""

import argparse
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from engineering_scenarios import scenario_masks, scenario_table, spatial_zones
from scenario_rate import forecast_rates, observed_counts, poisson_nll
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, compare
from faces import load_all
from fixed_protocol import threshold_for
from geometry_data import load_geometry


ROOT = Path(__file__).resolve().parent / "next_experiments" / "engineering_scenarios"
IDENTITY = ["date", "event_id", "ix", "iy"]
PAIR_METRICS = ("mass_nll", "hit_5", "hit_10")
ZONE_METRICS = ("inside_design_panel", "outside_design_panel", "ahead_of_front", "behind_front",
                "low_y_side", "high_y_side", "within_front_width", "near_finite_front", "near_mapped_fault", "near_mapped_goaf")


@dataclasses.dataclass
class Archive:
    matches: pd.DataFrame
    arm_events: pd.DataFrame
    summary: pd.DataFrame
    daily_maps: dict
    days: np.ndarray
    expected: np.ndarray


def load_archive(root, target, families):
    days = np.flatnonzero(target.eligible)
    shape = (len(days), *(len(axis) - 1 for axis in target.edges))
    summaries, events, arrays = [], [], {}
    expected = reference = None
    for family in families:
        fold = root / family / target.name
        with np.load(fold / "daily_index.npz", allow_pickle=False) as index:
            np.testing.assert_array_equal(index["dates"], target.dates[days])
            np.testing.assert_array_equal(index["x_edges"], target.edges[0])
            np.testing.assert_array_equal(index["y_edges"], target.edges[1])
            if int(index["threshold_j"]) != threshold_for(target):
                raise ValueError(f"Threshold mismatch for {fold}")
            if expected is None:
                expected = index["expected_count"]
            np.testing.assert_allclose(index["expected_count"], expected, rtol=1e-10, atol=1e-10)
        by_family = pd.read_csv(fold / "event_scores.csv", dtype={"site": str, "event_id": str})
        summary = pd.read_csv(fold / "summary.csv", dtype={"site": str})
        if not summary.threshold_j.eq(threshold_for(target)).all() or not summary.test_days.eq(len(days)).all():
            raise ValueError(f"Mismatch in scoring contract for {fold}")
        summaries.append(summary)
        for arm, arm_events in by_family.groupby("model"):
            arm_events = arm_events.sort_values(IDENTITY).reset_index(drop=True)
            keys = arm_events[IDENTITY]
            if reference is None:
                reference = keys
            pd.testing.assert_frame_equal(reference, keys)
            field = np.load(fold / f"daily_{arm}.npy", mmap_mode="r", allow_pickle=False)
            if arm in arrays or field.dtype != np.float32 or field.shape != shape:
                raise ValueError(f"Unexpected native-grid archive for {fold}, {arm}, {field.shape}")
            arrays[arm] = field
            events.append(arm_events)
    if reference is None or expected is None:
        raise ValueError(f"No matched archive for {target.name}")
    return Archive(reference, pd.concat(events, ignore_index=True), pd.concat(summaries, ignore_index=True), arrays, days, expected)


def spatial_diagnostics(target, table, archive):
    geometry = load_geometry(target)
    dx, dy = (np.diff(axis) for axis in target.edges)
    area = dx[:, None] * dy[None, :]
    groups = archive.matches.groupby("date", sort=False).indices
    by_arm = {name: np.empty((len(archive.matches), 3), dtype=bool) for name in archive.daily_maps}
    rows = []
    for i, day in enumerate(archive.days):
        date = str(target.dates[day])
        indices = groups.get(date, np.array([], dtype=int))
        cells = archive.matches.loc[indices, ["ix", "iy"]].to_numpy(dtype=int)
        x, y = cells.T
        flat = np.ravel_multi_index((y, x), area.shape[::-1])
        zone_masks = spatial_zones(target, day, table, geometry)
        zone_names = list(zone_masks)
        zones = np.stack(list(zone_masks.values())).reshape(len(zone_names), -1)
        observed = np.array([zone[x, y].sum() for zone in zone_masks.values()])
        covered_area = zones @ area.ravel()
        for arm, fields in archive.daily_maps.items():
            field = fields[i]
            total = np.sum(field, dtype=np.float64)
            if np.any(~np.isfinite(field)) or np.any(field < 0) or abs(total - 1) > 2e-6:
                raise ValueError(f"Unnormalized field at {target.name}/{date}/{arm}")
            if len(cells):
                mass = field.T.ravel().astype(np.float64) / total
                order = np.argsort(-(mass / area.T.ravel()), kind="stable")
                prior = np.empty(len(order))
                prior[order] = np.r_[0., np.cumsum(mass[order[:-1]])]
                by_arm[arm][indices] = prior[flat, None] < np.array([.5, .8, .9])[None]
            weight = zones @ field.ravel().astype(np.float64) / total
            rows.extend((target.name, date, arm, zone, a, len(cells), obs, p, archive.expected[i] * p)
                        for zone, a, obs, p in zip(zone_names, covered_area, observed, weight, strict=True))
    augmented = []
    for name, arm in archive.arm_events.groupby("model"):
        arm = arm.sort_values(IDENTITY).reset_index(drop=True).copy()
        arm[["hdr50", "hdr80", "hdr90"]] = by_arm[name]
        augmented.append(arm)
    columns = ("site", "date", "model", "zone", "area_m2", "actual_all", "actual_zone", "conditional_mass", "expected_zone_count")
    return pd.concat(augmented, ignore_index=True), pd.DataFrame(rows, columns=columns)


def paired_metrics(archived, event_days, anchors):
    matrices = {field: archived.pivot(index=IDENTITY, columns="model", values=field) for field in PAIR_METRICS}
    models = list(matrices["mass_nll"])
    if "gaussian" not in models:
        return []
    pair_names = [("gaussian", arm) for arm in models if arm != "gaussian"]
    if {"unet_core", "unet_engineering"} <= set(models):
        pair_names.append(("unet_core", "unet_engineering"))
    if {"engineering_blend", "loglinear_additive"} <= set(models):
        pair_names.append(("loglinear_additive", "engineering_blend"))
    if not len(matrices["mass_nll"]):
        return []
    date = matrices["mass_nll"].index.get_level_values("date")
    days = (pd.to_datetime(date) - anchors).days.to_numpy() // BLOCK_LENGTH
    length = int((pd.to_datetime(event_days).max() - anchors).days // BLOCK_LENGTH) + 1
    samples = np.random.default_rng(BOOTSTRAP_SEED).integers(length, size=(BOOTSTRAP_DRAWS, length))
    return [compare(ref, arm, metric, rows[ref], rows[arm], days, samples, min_blocks=4, min_records=10)
            for ref, arm in pair_names for metric, rows in matrices.items()]


def conditional_location_metrics(target, table, archive, events, zones):
    main = archive.summary.set_index("model")
    nll = observed_counts(target)
    rate = np.full(len(target.dates), np.nan)
    rate[archive.days] = archive.expected
    anchor = pd.Timestamp(str(target.dates[archive.days[0]]))
    result, differences, spatial_regions = [], [], []
    for (family, state), mask in scenario_masks(table).items():
        if not mask.any():
            continue
        dates = np.asarray(target.dates)[mask]
        identity = {"site": target.name, "threshold_j": threshold_for(target), "family": family, "state": state}
        rows = events.loc[events.date.isin(dates)]
        actual, estimate = nll[mask], rate[mask]
        event_block = (pd.to_datetime(dates[actual > 0]) - anchor).days.to_numpy() // BLOCK_LENGTH
        num_blocks = len(np.unique(event_block))
        for model, item in main.iterrows():
            scored = rows.loc[rows.model.eq(model)]
            if len(scored) != actual.sum():
                raise AssertionError(f"Event alignment lost at {target.name}, {family}, {state}")
            acres = np.sort(scored.area_through_m2.to_numpy())
            area80 = acres[int(np.ceil(.8 * len(acres))) - 1] / item.area_m2 if len(acres) else np.nan
            result.append({**identity, "model": model, "days": int(mask.sum()), "events": int(len(scored)),
                           "event_days": int((actual > 0).sum()), "event_blocks_14d": num_blocks,
                           "mass_nll": scored.mass_nll.mean(), "hit_5": int(scored.hit_5.sum()),
                           "hit_10": int(scored.hit_10.sum()), "hit_5_pct": 100 * scored.hit_5.mean(),
                           "hit_10_pct": 100 * scored.hit_10.mean(), "area_for_80pct_events_pct": 100 * area80,
                           "hdr50_observed_pct": 100 * scored.hdr50.mean(), "hdr80_observed_pct": 100 * scored.hdr80.mean(),
                           "hdr90_observed_pct": 100 * scored.hdr90.mean(), "expected_events": estimate.sum(),
                           "actual_any_days": int((actual > 0).sum()), "mean_forecast_prob_any": (-np.expm1(-estimate)).mean()})
        differences.extend({**identity, **record} for record in paired_metrics(rows, dates, anchor))
        region = zones.loc[zones.date.isin(dates)]
        for (model, name), selected in region.groupby(["model", "zone"]):
            total = selected.actual_all.sum()
            spatial_regions.append({**identity, "model": model, "zone": name, "zone_available_days": len(selected),
                                    "zone_area_mean_m2": selected.area_m2.mean(), "target_events_on_available_days": total,
                                    "observed_zone_events": selected.actual_zone.sum(),
                                    "observed_zone_fraction": selected.actual_zone.sum() / total if total else np.nan,
                                    "mean_conditional_zone_mass": selected.conditional_mass.mean(),
                                    "expected_zone_events": selected.expected_zone_count.sum()})
    return tuple(pd.DataFrame(frame) for frame in (result, differences, spatial_regions))


def count_diagnostics(target, donors, tables, archived):
    rates = forecast_rates(target, donors, tables)
    np.testing.assert_allclose(rates.expected[archived.days], archived.expected, rtol=1e-10, atol=1e-10)
    observed = observed_counts(target)[archived.days]
    truth = observed > 0
    date = target.dates[archived.days]
    frames = []
    for name, vector in rates.alternatives.items():
        mu = vector[archived.days]
        probability = -np.expm1(-mu)
        frames.append(pd.DataFrame({"site": target.name, "threshold_j": threshold_for(target), "variant": name,
                                    "source_chosen": name == rates.manifest["chosen_variant"], "date": date,
                                    "observed_count": observed, "expected_count": mu, "observed_any": truth,
                                    "prob_any_poisson": probability, "brier": (probability - truth) ** 2,
                                    "count_nll": poisson_nll(mu, observed)}))
    return pd.concat(frames, ignore_index=True)


def run(root, families):
    output = root / "evaluation"
    output.mkdir(parents=True, exist_ok=True)
    sites = load_all()
    tables = {name: scenario_table(site) for name, site in sites.items()}
    appended = {name: [] for name in ("whole_face_scores", "scenario_scores", "scenario_paired_14d", "zone_scores",
                                     "zone_daily", "daily_rate_diagnostics")}
    for name, target in sites.items():
        archive = load_archive(root, target, families)
        events, zone_days = spatial_diagnostics(target, tables[name], archive)
        scores, paired, zones = conditional_location_metrics(target, tables[name], archive, events, zone_days)
        donors = [site for key, site in sites.items() if key != name]
        rate_data = count_diagnostics(target, donors, tables, archive)
        for key, frame in zip(appended, (archive.summary, scores, paired, zones, zone_days, rate_data), strict=True):
            appended[key].append(frame)
        print(f"{name}: matched {len(archive.days)} days, {len(archive.daily_maps)} maps/issue, {len(scores)} scenario-model rows", flush=True)
    accepted = {name: pd.concat(frames, ignore_index=True) for name, frames in appended.items()}
    evidence = pd.read_csv(root / "design" / "transfer_opportunities.csv", dtype={"target": str})
    evidence = evidence[evidence.protocol.eq("whole_face_loo")].rename(columns={"target": "site"})
    attrs = ["site", "family", "state", "target_location_status", "same_state_donor_faces", "same_state_donor_events",
             "target_joint_near_donor_days", "target_joint_near_donor_events"]
    accepted["scenario_scores"] = accepted["scenario_scores"].merge(evidence[attrs], on=attrs[:3], how="left", validate="many_to_one")
    for name, frame in accepted.items():
        frame.to_csv(output / f"{name}.csv", index=False)
    daily = accepted["daily_rate_diagnostics"]
    rate_summary = daily.groupby(["site", "threshold_j", "variant", "source_chosen"], as_index=False).agg(
        days=("date", "size"), expected_events=("expected_count", "sum"), observed_events=("observed_count", "sum"),
        mean_forecast_prob_any=("prob_any_poisson", "mean"), observed_any_rate=("observed_any", "mean"),
        count_nll=("count_nll", "mean"), brier=("brier", "mean"))
    rate_summary.to_csv(output / "rate_summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--families", nargs="+", default=["neural", "additive", "blend"])
    args = parser.parse_args()
    run(args.root, args.families)
