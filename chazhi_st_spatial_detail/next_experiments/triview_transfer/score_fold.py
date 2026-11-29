"""Verify the held-out 7304 XYZ scoring keys and compare frozen forecast arms."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
PRIMARY_ARMS = ("reference", "xy_refinement", "triview_refinement")
AREA_BUDGETS = {"hit_1": 1.0, "hit_2p5": 2.5, "hit_5": 5.0, "hit_10": 10.0}
METRICS = ("mass_nll", *AREA_BUDGETS)
LAGS = np.arange(8, 1, -1, dtype=int)
BOOTSTRAP_DAYS = 14
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 63061208
LEADS = ("001-030", "031-090", "091-180", "181+")


@dataclass
class Target:
    dates: np.ndarray
    edges: tuple
    days: pd.DataFrame
    events: pd.DataFrame


def read_settings(fit):
    for name in ("fit.json", "manifest.json", "protocol.json"):
        path = fit / name
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8-sig")), path
    return {}, None


def archive_values(archive, *keys):
    name = next((key for key in keys if key in archive), None)
    if name is None:
        raise KeyError(f"Expected {' or '.join(keys)} in target input archive")
    return archive[name]


def normalize(frame):
    mapping = {"model": ("arm",), "mass_nll": ("event_nll", "location_nll", "nll"),
               "history_known_days": ("history_known", "h7_known_days"),
               "history_full": ("history_fully_known", "h7_full"),
               "area_through_pct": ("volume_through_pct", "volume_to_event_pct"),
               "area_before_pct": ("volume_before_pct",), "events": ("observed_events", "n_events")}
    rename = {}
    for name, aliases in mapping.items():
        alias = next((option for option in aliases if option in frame), None)
        if name not in frame and alias:
            rename[alias] = name
    return frame.rename(columns=rename)


def optional_setting(settings, *keys):
    for key in keys:
        value = settings.get(key)
        if value is not None and value != "":
            return value
    return None


def cell_indices(xyz, edges):
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
        raise ValueError("Expected finite measured XYZ event rows")
    inside = np.logical_and.reduce([np.logical_and(d >= edge[0], d <= edge[-1])
                                    for d, edge in zip(xyz.T, edges, strict=True)])
    return np.column_stack([np.searchsorted(edge, d, side="right").clip(1, len(edge) - 1) - 1
                            for d, edge in zip(xyz.T, edges, strict=True)]), inside


def read_target(path, settings, threshold_j, start, stop):
    with np.load(path, allow_pickle=False) as data:
        dates = np.asarray(archive_values(data, "dates"), dtype="datetime64[D]")
        eligible = np.asarray(archive_values(data, "eligible"), dtype=bool)
        known = np.asarray(archive_values(data, "known"), dtype=bool)
        edges = tuple(np.asarray(archive_values(data, f"edges_{axis}", f"{axis}_edges"), dtype=float) for axis in "xyz")
        events = np.asarray(archive_values(data, "event_day"), dtype=int)
        energy = np.asarray(archive_values(data, "event_energy", "energy_j"), dtype=float)
        event_id = np.asarray(archive_values(data, "event_id", "event_ids"), dtype=str)
        cells, inside = cell_indices(archive_values(data, "event_xyz"), edges)
    if dates.ndim != 1 or eligible.shape != dates.shape or np.isnat(dates).any() or (np.diff(dates) <= np.timedelta64(0, "D")).any():
        raise ValueError("Invalid target issue calendar")
    if known.ndim != 2 or known.shape[0] != len(dates) or not known.shape[1]:
        raise ValueError("History observation flags must have shape [calendar day, band]")
    if not all(np.isfinite(edge).all() and len(edge) >= 2 and (np.diff(edge) > 0).all() for edge in edges):
        raise ValueError("XYZ needs strictly increasing finite metre edges")
    if not (len(events) == len(event_id) == len(cells) == len(energy)) or (events < 0).any() or (events >= len(dates)).any():
        raise ValueError("Target event rows disagree")
    requested = dates[:, None] - LAGS.astype("timedelta64[D]")[None]
    positions = np.searchsorted(dates, requested).clip(max=len(dates) - 1)
    lag_known = known[positions] & (dates[positions] == requested)[..., None]
    history_start = optional_setting(settings, "history_launch", "history_not_before", "target_history_not_before", "history_guard")
    if isinstance(history_start, dict):
        history_start = history_start.get("7304")
    if history_start is not None:
        lag_known &= (requested >= np.datetime64(history_start, "D"))[..., None]
    latest_days_known = lag_known.any(axis=(1, 2))
    score = eligible & latest_days_known
    if start:
        score &= dates >= np.datetime64(start, "D")
    if stop:
        score &= dates <= np.datetime64(stop, "D")
    if not score.any():
        raise ValueError("No held-out target issues with D-8..D-2 history fall in the declared score window")
    qualifies = np.isfinite(energy) & (energy >= threshold_j)
    event_mask = qualifies & score[events]
    if not inside[event_mask].all():
        raise ValueError("A qualifying target event falls outside the declared scoring grid; audit before scoring")
    scored_events = pd.DataFrame({"date": dates[events[event_mask]].astype(str), "event_id": event_id[event_mask],
                                  "ix": cells[event_mask, 0], "iy": cells[event_mask, 1], "iz": cells[event_mask, 2]})
    if scored_events.duplicated(["date", "event_id"]).any():
        raise ValueError("Repeated target event IDs on a single date")
    scored_dates = dates[score].astype(str)
    counts = scored_events.groupby("date").event_id.size().reindex(scored_dates, fill_value=0)
    days = pd.DataFrame({"date": scored_dates, "events": counts.to_numpy(),
                         "history_known_days": lag_known[score].any(axis=2).sum(axis=1),
                         "history_known_marks": lag_known[score].sum(axis=(1, 2)),
                         "history_full": lag_known[score].all(axis=(1, 2))})
    return Target(dates, edges, days, scored_events)


def keys_equal(first, second, keys, message):
    pd.testing.assert_frame_equal(first[keys].sort_values(keys, ignore_index=True),
                                  second[keys].sort_values(keys, ignore_index=True), check_dtype=False, obj=message)


def check_precomputed(target, fit, budget_convention):
    days = normalize(pd.read_csv(fit / "day_scores.csv", dtype={"date": str, "model": str, "arm": str}))
    events = normalize(pd.read_csv(fit / "event_scores.csv", dtype={"date": str, "event_id": str, "model": str, "arm": str}))
    required_days = {"model", "date", "events"}
    required_events = {"model", "date", "event_id", "mass_nll", *AREA_BUDGETS}
    if not required_days.issubset(days) or not required_events.issubset(events):
        raise ValueError("Precomputed output does not have complete day and event scoring columns")
    if days.duplicated(["model", "date"]).any() or events.duplicated(["model", "date", "event_id"]).any():
        raise ValueError("Repeated scoring output keys")
    arms = tuple(dict.fromkeys(days.model))
    if not set(PRIMARY_ARMS).issubset(arms) or set(events.model) != set(arms):
        raise ValueError(f"Expected every primary arm with equivalent event support, found {arms}")
    if events.mass_nll.isna().any() or events.mass_nll.lt(-1e-8).any():
        raise ValueError("Location negative log probability must be nonnegative")
    for metric in AREA_BUDGETS:
        if not events[metric].isin([0, 1]).all():
            raise ValueError(f"Invalid value in {metric}")
    if np.any(np.diff(events[list(AREA_BUDGETS)].to_numpy(int), axis=1) < 0):
        raise ValueError("Volume hits must be nested as the budget expands")
    for arm in arms:
        subset = days.loc[days.model.eq(arm)]
        keys = ["date", "events"]
        for name in ("history_known_days", "history_known_marks", "history_full"):
            if name in subset:
                keys.append(name)
        keys_equal(subset, target.days, keys, f"Independent eligible-date/H7 support for {arm}")
        found = events.loc[events.model.eq(arm)]
        available = [key for key in ("ix", "iy", "iz") if key in found]
        keys_equal(found, target.events, ["date", "event_id", *available], f"Independent XYZ event keys for {arm}")
        if "mass_nll_sum" in subset:
            location_total = found.groupby("date").mass_nll.sum().reindex(subset.date, fill_value=0)
            np.testing.assert_allclose(subset.mass_nll_sum, location_total, rtol=0, atol=2e-6)
        if {"count_nll", "expected_count"}.issubset(subset):
            mean = subset.expected_count.to_numpy(float)
            count = subset.events.to_numpy(float)
            if not np.isfinite(mean).all() or (mean <= 0).any():
                raise ValueError(f"Invalid count probabilities in {arm}")
            np.testing.assert_allclose(subset.count_nll, mean - count * np.log(mean) + gammaln(count + 1),
                                       rtol=0, atol=2e-10)
    if "expected_count" in days:
        count_reference = days.loc[days.model.eq("reference"), ["date", "expected_count"]]
        for arm in PRIMARY_ARMS[1:]:
            keys_equal(count_reference, days.loc[days.model.eq(arm)], ["date", "expected_count"],
                       f"Common frozen count forecasts for {arm}")

    area_verified = False
    if "area_through_pct" in events:
        values = events.area_through_pct.to_numpy(float, copy=True)
        if not np.all(np.isfinite(values) & (values > 0) & (values <= 100 + 1e-8)):
            raise ValueError("Ranked-through volume percentages must be in (0, 100]")
        if budget_convention == "crossing_cell":
            xyz = events[["date", "event_id"]].merge(target.events, on=["date", "event_id"], validate="many_to_one")
            fractions = [np.diff(edge)[xyz[index]] / np.ptp(edge)
                         for edge, index in zip(target.edges, ("ix", "iy", "iz"), strict=True)]
            values -= 100 * np.prod(fractions, axis=0)
        for metric, limit in AREA_BUDGETS.items():
            keep = (values < limit) if budget_convention == "crossing_cell" else (values <= limit)
            if not np.array_equal(keep, events[metric].to_numpy(bool)):
                mismatch = np.flatnonzero(keep != events[metric].to_numpy(bool))
                if not np.all(np.abs(values[mismatch] - limit) < 1e-9):
                    raise ValueError(f"Volume rank disagrees with {metric} for non-tied scores")
        area_verified = True
    return days, events, arms, area_verified


def independent_pair(rows, other, metric, first, last, unit):
    a = rows[metric].to_numpy(float)
    b = other[metric].to_numpy(float)
    offsets = (pd.to_datetime(rows.date) - first).dt.days.to_numpy() // BOOTSTRAP_DAYS
    extent = (last - first).days // BOOTSTRAP_DAYS + 1
    supports = len(np.unique(offsets))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        delta = b.mean() - a.mean() if not (np.isinf(b.mean()) and np.isinf(a.mean())) else np.nan
        return delta, np.nan, np.nan, supports, "nonfinite"
    values = b - a
    if supports < 4 or (unit == "event" and len(values) < 10):
        return values.mean(), np.nan, np.nan, supports, "sparse"
    counts = np.bincount(offsets, minlength=extent)
    totals = np.bincount(offsets, weights=values, minlength=extent)
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(extent, size=(BOOTSTRAP_DRAWS, extent))
    sample_sizes = counts[sampled].sum(axis=1)
    usable = sample_sizes > 0
    distribution = totals[sampled[usable]].sum(axis=1) / sample_sizes[usable]
    lo, hi = np.quantile(distribution, [.025, .975])
    return values.mean(), lo, hi, supports, "estimated"


def evaluate(target, days, events, arms, output):
    first, last = pd.Timestamp(target.days.date.iloc[0]), pd.Timestamp(target.days.date.iloc[-1])
    date_rows = target.days.copy()
    date_rows["lead_from_first_score"] = (pd.to_datetime(date_rows.date) - first).dt.days + 1
    groups = pd.cut(date_rows.lead_from_first_score, [0, 30, 90, 180, np.inf], labels=LEADS)
    date_rows["lead_group"] = groups.astype(object)
    captured = []
    macro = events.groupby(["model", "date"], as_index=False)[list(METRICS)].mean()
    paired = []
    phases = {"all": date_rows.date, **{label: date_rows.loc[groups.eq(label), "date"] for label in LEADS}}
    for label, support in phases.items():
        if support.empty:
            continue
        for arm in arms:
            found = events.loc[events.model.eq(arm) & events.date.isin(support)]
            scored = days.loc[days.model.eq(arm) & days.date.isin(support)]
            daily = macro.loc[macro.model.eq(arm) & macro.date.isin(support)]
            captured.append({"lead_group": label, "model": arm, "scored_days": len(scored),
                             "positive_days": len(daily), "events": len(found), "mass_nll": found.mass_nll.mean(),
                             "mass_nll_macro_day": daily.mass_nll.mean(),
                             **{metric: int(found[metric].sum()) for metric in AREA_BUDGETS},
                             **{metric + "_rate": found[metric].mean() for metric in AREA_BUDGETS}})
        if label != "all":
            continue
        ordered = [*PRIMARY_ARMS, *(arm for arm in arms if arm not in PRIMARY_ARMS)]
        for unit, frame, keys in (("event", events, ["date", "event_id"]), ("positive_day", macro, ["date"])):
            for ref, arm in combinations(ordered, 2):
                base = frame.loc[frame.model.eq(ref)].sort_values(keys, ignore_index=True)
                candidate = frame.loc[frame.model.eq(arm)].sort_values(keys, ignore_index=True)
                pd.testing.assert_frame_equal(base[keys], candidate[keys])
                if base.empty:
                    continue
                for metric in METRICS:
                    delta, lo, hi, blocks, status = independent_pair(base, candidate, metric, first, last, unit)
                    paired.append({"unit": unit, "comparison": arm, "reference": ref, "metric": metric,
                                   "n": len(base), "delta": delta, "q025": lo, "q975": hi, "blocks": blocks,
                                   "status": status})
    scores = pd.DataFrame(captured)
    scores.loc[scores.lead_group.eq("all")].drop(columns="lead_group").to_csv(output / "summary.csv", index=False)
    scores.loc[~scores.lead_group.eq("all")].to_csv(output / "chronological_scores_secondary.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_14d.csv", index=False)
    date_rows.to_csv(output / "verified_calendar.csv", index=False)
    return scores.loc[scores.lead_group.eq("all")]


def check_cases(target, fit, events, arms):
    shape = tuple(len(edge) - 1 for edge in target.edges)
    checks = []
    for path in sorted((fit / "cases").glob("*.npz")):
        date = path.stem
        with np.load(path, allow_pickle=False) as packet:
            if "date" in packet:
                date = str(packet["date"].item())
            if "obs_id" in packet:
                np.testing.assert_array_equal(np.sort(np.asarray(packet["obs_id"], dtype=str)),
                                              np.sort(target.events.loc[target.events.date.eq(date), "event_id"].to_numpy(str)))
            for arm in arms:
                field_name = next((key for key in (arm, f"{arm}_mass", f"{arm}_xyz") if key in packet), None)
                if field_name is None:
                    continue
                field = np.asarray(packet[field_name], dtype=float)
                if field.shape != shape:
                    raise ValueError(f"{path.name} {arm} grid is not Nx,Ny,Nz")
                total = field.sum()
                if not np.isclose(total, 1, atol=3e-5, rtol=0) or not np.all(np.isfinite(field) & (field >= 0)):
                    raise ValueError(f"{path.name} {arm} does not contain normalized XYZ probability mass")
                observed = target.events.loc[target.events.date.eq(date)]
                expected = events.loc[events.date.eq(date) & events.model.eq(arm), ["event_id", "mass_nll"]]
                observed = observed.merge(expected, on="event_id", validate="one_to_one")
                rows = tuple(observed[["ix", "iy", "iz"]].to_numpy(int).T)
                with np.errstate(divide="ignore"):
                    values = -np.log(field[rows] / total)
                np.testing.assert_allclose(values, observed.mass_nll, atol=6e-6, rtol=0,
                                           err_msg=f"{path.name} {arm} independently extracted masses")
                checks.append({"date": date, "file": path.name, "model": arm, "mass_sum": total,
                               "scored_events": len(observed), "case_event_nll_checked": True})
    return pd.DataFrame(checks, columns=["date", "file", "model", "mass_sum", "scored_events", "case_event_nll_checked"])


def verify_donor(settings, inputs, target):
    training = settings.get("source_train_dates")
    validation = settings.get("source_validation_dates")
    if not training or not validation or not settings.get("donor"):
        return {}
    donor = inputs.with_name(str(settings["donor"]) + ".npz")
    if not donor.is_file():
        raise FileNotFoundError(f"Missing recorded donor input {donor}")
    expected = read_target(donor, {}, float(settings["threshold_j"]), None, None)
    all_dates = expected.days.date.to_numpy(dtype="datetime64[D]")
    val = all_dates[int(len(all_dates) * .70):]
    fit = all_dates[all_dates < (val[0] - np.timedelta64(8, "D"))]
    np.testing.assert_array_equal(np.asarray(validation, dtype="datetime64[D]"), val)
    np.testing.assert_array_equal(np.asarray(training, dtype="datetime64[D]"), fit)
    if expected.dates[-1] >= target.dates[0]:
        raise ValueError("Donor and target input archives overlap in calendar order")
    return {"source_donor": settings["donor"], "source_train_days": len(fit), "source_validation_days": len(val),
            "last_source_train": str(fit[-1]), "first_source_validation": str(val[0]),
            "last_source_archive": str(expected.dates[-1]), "first_target_archive": str(target.dates[0]),
            "source_calendar_and_embargo_verified": True}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs" / "7304.npz")
    parser.add_argument("--fit", type=Path, default=HERE / "fits" / "7303_to_7304")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--threshold-j", type=float)
    parser.add_argument("--start")
    parser.add_argument("--stop")
    parser.add_argument("--budget-convention", choices=("crossing_cell", "full_cells_only"), default="crossing_cell")
    args = parser.parse_args()
    output = args.output or args.fit / "assessment"
    settings, settings_path = read_settings(args.fit)
    threshold = args.threshold_j if args.threshold_j is not None else optional_setting(
        settings, "threshold_j", "target_threshold_j", "energy_threshold_j")
    threshold = 5_000.0 if threshold is None else float(threshold)
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("Target threshold must be finite and nonnegative")
    start = args.start or optional_setting(settings, "test_start", "scoring_start", "test_start_inclusive", "score_start")
    stop = args.stop or optional_setting(settings, "test_end", "scoring_end", "test_end_inclusive", "score_end")
    target = read_target(args.inputs, settings, float(threshold), start, stop)
    donor = verify_donor(settings, args.inputs, target)
    days, events, arms, area_verified = check_precomputed(target, args.fit, args.budget_convention)
    output.mkdir(parents=True, exist_ok=True)
    results = evaluate(target, days, events, arms, output)
    cases = check_cases(target, args.fit, events, arms)
    cases.to_csv(output / "case_checks.csv", index=False)
    summary = {"target_inputs": str(args.inputs.resolve()), "fit_settings": str(settings_path.resolve()) if settings_path else None,
               "target_threshold_j": float(threshold), "eligible_day_support": len(target.days), "events": len(target.events),
               "first_scored_day": target.days.date.iloc[0], "last_scored_day": target.days.date.iloc[-1],
               "h7_support": "calendar D-8..D-2, at least one admissible lag-band flag, on eligible evaluation dates",
               "hit_volume_policy": args.budget_convention, "hit_rank_independently_verified": area_verified,
               "full_xyz_cases_checked": len(cases), "metric_scope": "Conditional XYZ position only given a qualifying target event",
               "comparison": "Paired fixed 14-calendar-day blocks starting from the first evaluated day. No holdout model selection.",
               "secondary": "Macro per positive day and lead bins from first scored day are sensitivity breakdowns.", **donor}
    (output / "assessment_protocol.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
