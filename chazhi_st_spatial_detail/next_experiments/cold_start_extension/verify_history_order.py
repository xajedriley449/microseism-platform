"""Independent date, coverage, fallback and scoring audit for rolling H7 experiments."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FOLD_NAMES = {"whole_face": {"6306", "1208", "7303", "7304"},
              "strict_forward": {"1208", "7303", "7304"}}
MAIN_ARMS = ("engineering", "h7_summary", "h7_unordered", "h7_ordered")
OUTAGE_ARMS = ("h7_recent3_missing", "h7_only_recent3", "h7_all_missing")
COHORTS = ("all_eligible", "h7_full", "h7_partial", "h7_none", "h7_full_interruptions")
LAGS = tuple(range(8, 1, -1))
BLOCK_DAYS = 14
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 63071127
METRICS = ("count_nll", "count_brier", "count_mae", "joint_nll")
SPATIAL_METRICS = ("mass_nll", "hit_1", "hit_2p5", "hit_5", "hit_10")


@dataclass
class Fold:
    mode: str
    target: str
    folder: Path
    inputs: pd.DataFrame
    days: pd.DataFrame
    events: pd.DataFrame
    scores: pd.DataFrame
    fit: dict


def read_csv(path):
    return pd.read_csv(path, dtype={"date": str, "event_id": str, "site": str})


def scores_by_cohort(folder, name):
    if (folder / name).is_file():
        direct = read_csv(folder / name)
        if "cohort" in direct and direct.cohort.nunique() > 1:
            return direct
    parts = []
    for cohort in COHORTS:
        path = folder / cohort / name
        if path.is_file():
            data = read_csv(path)
            parts.append(data if "cohort" in data else data.assign(cohort=cohort))
    if parts:
        return pd.concat(parts, ignore_index=True)
    if (folder / name).is_file():
        return direct if "cohort" in direct else direct.assign(cohort="all_eligible")
    raise FileNotFoundError(f"Missing {name} in {folder}")


def load_fold(mode, folder):
    inputs = read_csv(folder / "history_inputs.csv")
    days, events, scores = (scores_by_cohort(folder, name) for name in ("daily_scores.csv", "event_scores.csv", "summary.csv"))
    fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    for frame in (days, events, scores):
        if "model" not in frame and "arm" in frame:
            frame.rename(columns={"arm": "model"}, inplace=True)
    if inputs.date.duplicated().any():
        raise ValueError(f"Repeated input date for {mode} {folder.name}")
    if days.duplicated(["cohort", "model", "date"]).any():
        raise ValueError(f"Repeated day-score key for {mode} {folder.name}")
    if events.duplicated(["cohort", "model", "date", "event_id"]).any():
        raise ValueError(f"Repeated event-score key for {mode} {folder.name}")
    return Fold(mode, folder.name, folder, inputs, days, events, scores, fit)


def truthy(series):
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin({"true", "1", "1.0", "yes"})


def first_column(frame, candidates):
    return next((key for key in candidates if key in frame), None)


def first_setting(fit, candidates):
    for key in candidates:
        if key in fit and fit[key] is not None and fit[key] != "":
            return fit[key]
    return None


def strict_cutoff(fold):
    start = fold.days.loc[fold.days.cohort.eq("all_eligible"), "date"].min()
    if fold.mode != "strict_forward":
        return start, None
    expected = str((pd.Timestamp(start) - pd.Timedelta(days=14)).date())
    reported = first_setting(fold.fit, ("training_exclusive_cutoff", "exclusive_cutoff", "train_before", "source_cutoff_exclusive"))
    if reported != expected:
        raise ValueError(f"Forward cutoff differs from first scored day minus 14 days for {fold.target}: {reported} != {expected}")
    return start, expected


def audit_roles(fold, source_sites, daily_support):
    start, cutoff = strict_cutoff(fold)
    path = fold.folder / "issue_masks.csv"
    if not path.is_file():
        return {"first_scored": start, "exclusive_cutoff": cutoff, "source_issue_keys_audited": False}
    rows = read_csv(path)
    source = rows.loc[rows.role.isin({"source_train", "train", "donor_train", "source"})]
    target = rows.loc[rows.role.isin({"target_test", "test", "target"})]
    if source.empty or target.empty or source.site.eq(fold.target).any() or not target.site.eq(fold.target).all():
        raise ValueError(f"Target/source roles overlap or are missing for {fold.mode}/{fold.target}")
    if source.duplicated(["site", "date"]).any() or target.date.duplicated().any():
        raise ValueError(f"Duplicate source or target issue keys in {path}")
    if cutoff is not None and not source.date.lt(cutoff).all():
        raise ValueError(f"Donor turn available at or after {cutoff} in {path}")
    for name, own in source.groupby("site", sort=False):
        site = source_sites[name]
        dates = np.asarray(site.dates, dtype=str)
        expect = site.eligible & (dates < cutoff) if cutoff else site.eligible
        if set(own.date) != set(dates[expect]):
            raise ValueError(f"Source eligibility mismatch for {fold.mode}/{fold.target} donor {name}")
        rebuild_h7(fold, name, own, site, daily_support[name])
    scored = fold.days.loc[fold.days.cohort.eq("all_eligible") & fold.days.model.eq("engineering"), "date"]
    if set(target.date) != set(scored):
        raise ValueError(f"Exported held dates do not equal primary paired dates for {fold.mode}/{fold.target}")
    return {"first_scored": start, "exclusive_cutoff": cutoff, "source_issue_keys_audited": True,
            "source_faces": ",".join(sorted(source.site.unique())), "source_issues": len(source),
            "latest_source_issue": source.date.max()}


def history_state(inputs):
    field = first_column(inputs, ("history_state", "h7_state", "availability_state", "h7_status"))
    if field:
        state = inputs[field].astype(str).str.lower().str.removeprefix("h7_")
        if set(state.unique()) <= {"full", "partial", "none"}:
            return state
    full = first_column(inputs, ("h7_full", "history_full"))
    any_known = first_column(inputs, ("h7_any", "h7_any_known", "history_any", "history_any_known"))
    if full and any_known:
        return pd.Series(np.select([truthy(inputs[full]), truthy(inputs[any_known])], ["full", "partial"], default="none"),
                         index=inputs.index)
    counts = first_column(inputs, ("known_history_day_marks", "known_marks", "h7_known_marks", "h7_known_band_days"))
    if counts:
        values = pd.to_numeric(inputs[counts], errors="raise")
        return pd.Series(np.select([values.eq(14), values.gt(0)], ["full", "partial"], default="none"), index=inputs.index)
    raise ValueError(f"Missing explicit full/partial/none H7 state in {list(inputs.columns)}")


def lag_columns(inputs):
    framed = []
    for age in LAGS:
        pair = []
        for bands in (("low", "ab"), ("high", "primary", "cd")):
            names = [name for band in bands for name in (f"d{age}_{band}", f"lag{age}_{band}",
                     f"{band}_d{age}", f"h7_d{age}_{band}", f"d{age}_{band}_count", f"d{age}_{band}_events")]
            pair.append(first_column(inputs, names))
        framed.append(pair)
    flat = [name for pair in framed for name in pair]
    return flat if all(flat) else None


def rebuild_h7(fold, name, frame, site, counts):
    state = history_state(frame)
    inputs = frame.assign(state=state).set_index("date", verify_integrity=True)
    dates = np.asarray(inputs.index, dtype="datetime64[D]")
    calendar = np.asarray(site.dates, dtype="datetime64[D]")
    requested = dates[:, None] - np.asarray(LAGS, dtype="timedelta64[D]")[None]
    pos = np.searchsorted(calendar, requested).clip(max=len(calendar) - 1)
    expected = np.where((calendar[pos] == requested)[..., None], counts[pos], np.nan)
    guard = fold.fit.get("cold_start_guards", {"6306": "2020-02-14", "7304": "2024-06-19"}).get(name)
    if guard:
        expected[requested < np.datetime64(guard, "D")] = np.nan
    names = lag_columns(inputs)
    if names:
        tracked = inputs[names].to_numpy(dtype=float).reshape(-1, 7, 2)
        np.testing.assert_allclose(tracked, expected, rtol=0, atol=0, equal_nan=True,
                                   err_msg=f"H7 cutoff or report mask mismatch for {fold.mode}/{fold.target}/{name}")
    date_keys = [f"d{lag}_date" for lag in LAGS]
    if all(key in inputs for key in date_keys):
        np.testing.assert_array_equal(inputs[date_keys].to_numpy(dtype="datetime64[D]"), requested)
    observed = np.isfinite(expected)
    independent_state = np.select([observed.all(axis=(1, 2)), observed.any(axis=(1, 2))], ["full", "partial"], default="none")
    np.testing.assert_array_equal(inputs.state.to_numpy(), independent_state,
                                  err_msg=f"H7 availability differs from archived records for {fold.mode}/{fold.target}/{name}")
    return inputs, expected, names, guard


def audit_histories(fold, source_sites, daily_support):
    site = source_sites[fold.target]
    inputs, windows, names, guard = rebuild_h7(fold, fold.target, fold.inputs, site, daily_support[fold.target])
    day_scores = fold.days.loc[fold.days.model.eq("engineering")].copy()
    if not day_scores.date.isin(inputs.index).all():
        raise ValueError(f"Scored day without H7 input row in {fold.folder}")
    day_scores["state"] = day_scores.date.map(inputs.state)
    all_dates = day_scores.loc[day_scores.cohort.eq("all_eligible")]
    if set(all_dates.date) != set(np.asarray(site.dates, dtype=str)[site.eligible]):
        raise ValueError(f"Rolling paired date coverage differs from target eligibility for {fold.mode}/{fold.target}")
    minimum = float(fold.fit["threshold_j"])
    tally = np.bincount(site.event_day[site.event_energy >= minimum], minlength=len(site.dates))
    actual = pd.Series(tally, index=site.dates).reindex(all_dates.date)
    np.testing.assert_array_equal(all_dates.events.to_numpy(), actual.to_numpy())
    for support in ("full", "partial", "none"):
        expected_dates = set(all_dates.loc[all_dates.state.eq(support), "date"])
        recorded = set(day_scores.loc[day_scores.cohort.eq("h7_" + support), "date"])
        if expected_dates != recorded:
            raise ValueError(f"H7_{support} support mask does not reproduce primary dates for {fold.mode}/{fold.target}")
    complete = set(day_scores.loc[day_scores.cohort.eq("h7_full_interruptions"), "date"])
    if complete and complete != set(all_dates.loc[all_dates.state.eq("full"), "date"]):
        raise ValueError(f"Interruption experiment selected from target outcomes in {fold.mode}/{fold.target}")
    result = {"history_lag_values_exported": bool(names), "exact_h7_input_rows": len(inputs),
              "history_guard": guard, "actual_none_days": int(all_dates.state.eq("none").sum()),
              "actual_partial_days": int(all_dates.state.eq("partial").sum()), "actual_full_days": int(all_dates.state.eq("full").sum())}
    return inputs, pd.Series(list(windows), index=inputs.index), result


def panel_mass(packet, arm):
    for key in (arm + "_xy", arm + "_mass_xy"):
        if key in packet:
            return packet[key]
    return None


def exact_outage(fold, windows):
    checks = (("h7_none", MAIN_ARMS[1:]), ("h7_full_interruptions", ("h7_all_missing",)))
    daily_fields = ("expected_count", "prob_any", "prob_any_cd", "count_nll", "count_brier", "count_mae", "joint_nll")
    event_fields = ("mass", "mass_nll", "area_before_m2", *SPATIAL_METRICS[1:])
    total = 0
    for cohort, arms in checks:
        for frame, keys, metrics in ((fold.days, ["date"], daily_fields),
                                     (fold.events, ["date", "event_id"], event_fields)):
            chosen = frame.loc[frame.cohort.eq(cohort)]
            base = chosen.loc[chosen.model.eq("engineering")].set_index(keys).sort_index()
            columns = [name for name in metrics if name in base]
            for arm in arms:
                other = chosen.loc[chosen.model.eq(arm)].set_index(keys).sort_index()
                pd.testing.assert_frame_equal(base[columns], other[columns], check_exact=True)
            if frame is fold.days:
                total += len(base)
    curves = 0
    for path in (fold.folder / "cases").glob("*.npz"):
        with np.load(path, allow_pickle=False) as packet:
            known = np.isfinite(windows[path.stem])
            np.testing.assert_array_equal(packet["history_known_mask"], known)
            np.testing.assert_allclose(packet["history_counts"], windows[path.stem], rtol=0, atol=0, equal_nan=True)
            lags = np.asarray(packet["history_dates"], dtype="datetime64[D]")
            np.testing.assert_array_equal(lags, np.datetime64(path.stem, "D") - np.asarray(LAGS, dtype="timedelta64[D]"))
            unordered = packet["unordered_lag_indices"]
            np.testing.assert_array_equal(np.sort(unordered[:4]), np.arange(4))
            np.testing.assert_array_equal(np.sort(unordered[4:]), 4 + np.arange(3))
            base = panel_mass(packet, "engineering")
            absent = panel_mass(packet, "h7_all_missing")
            if base is None:
                raise ValueError(f"No no-history comparison in case {path}")
            if absent is not None:
                np.testing.assert_array_equal(absent, base, err_msg=f"Forced all-missing field changed in {path}")
                for suffix in ("_expected_count", "_prob_any_xy"):
                    a, b = "engineering" + suffix, "h7_all_missing" + suffix
                    if a in packet and b in packet:
                        np.testing.assert_array_equal(packet[a], packet[b])
                curves += 1
            if not known.any():
                for arm in MAIN_ARMS[1:]:
                    np.testing.assert_array_equal(panel_mass(packet, arm), base)
                    np.testing.assert_array_equal(packet[arm + "_expected_count"], packet["engineering_expected_count"])
    return {"fallback_paired_outage_days": total, "forced_outage_case_maps_checked": curves}


def availability_summary(fold, inputs):
    own = fold.days.loc[fold.days.model.eq("engineering") & fold.days.cohort.eq("all_eligible")].copy()
    own["history_state"] = own.date.map(inputs.state)
    start = pd.Timestamp(own.date.min())
    own["elapsed_from_first_score"] = (pd.to_datetime(own.date) - start).dt.days + 1
    first = pd.cut(own.elapsed_from_first_score, [0, 30, 90, np.inf], labels=["001-030", "031-090", "091+"])
    layers = {"all": own, **{str(label): own.loc[first.eq(label)] for label in first.cat.categories}}
    rows = []
    for band, group in layers.items():
        for state in ("none", "partial", "full"):
            selected = group.loc[group.history_state.eq(state)]
            rows.append({"protocol": fold.mode, "site": fold.target, "after_first_score": band, "history_state": state,
                         "available_scoring_days": len(group), "state_scoring_days": len(selected),
                         "threshold_events": selected.events.sum(), "positive_days": int(selected.events.gt(0).sum()),
                         "first_scored_date": selected.date.min(), "last_scored_date": selected.date.max()})
    return rows


def paired_change(fold, *, cohort_calendar=True):
    pairs = (("engineering", "h7_ordered"), ("h7_summary", "h7_ordered"), ("h7_unordered", "h7_ordered"),
             *[("h7_ordered", model) for model in OUTAGE_ARMS], *[("engineering", model) for model in OUTAGE_ARMS])
    date0 = pd.Timestamp(fold.days.loc[fold.days.cohort.eq("all_eligible"), "date"].min())
    settings = json.loads((fold.folder / "scoring_protocol.json").read_text(encoding="utf-8"))["bootstrap"]
    seed = int(settings["seed"]) if cohort_calendar else BOOTSTRAP_SEED
    rows = []
    for unit, frame, metrics in (("day", fold.days, METRICS), ("event", fold.events, SPATIAL_METRICS)):
        keys = ["date"] if unit == "day" else ["date", "event_id"]
        present = [metric for metric in metrics if metric in frame]
        for cohort, part in frame.groupby("cohort", sort=False):
            daily = fold.days.loc[fold.days.cohort.eq(cohort) & fold.days.model.eq("engineering")]
            origin = pd.Timestamp(daily.date.min()) if cohort_calendar else date0
            block_count = (pd.Timestamp(daily.date.max()) - origin).days // BLOCK_DAYS + 1
            arms = {name: group.set_index(keys)[present].sort_index() for name, group in part.groupby("model", sort=False)}
            for reference, comparison in pairs:
                if reference not in arms or comparison not in arms:
                    continue
                a, b = arms[reference], arms[comparison]
                pd.testing.assert_index_equal(a.index, b.index)
                for metric in present:
                    delta = b[metric].to_numpy(float) - a[metric].to_numpy(float)
                    dates = b.reset_index().date
                    offsets = (pd.to_datetime(dates) - origin).dt.days.to_numpy() // BLOCK_DAYS
                    good = np.isfinite(delta)
                    if not good.any():
                        continue
                    used = len(np.unique(offsets[good]))
                    enough = used >= 4 and (unit == "day" or good.sum() >= 10)
                    lo = hi = np.nan
                    if enough:
                        if cohort_calendar:
                            groups, size = offsets[good], block_count
                        else:
                            values, groups = np.unique(offsets[good], return_inverse=True)
                            size = len(values)
                        weights = np.bincount(groups, minlength=size)
                        totals = np.bincount(groups, weights=delta[good], minlength=size)
                        resample = np.random.default_rng(seed).integers(size, size=(BOOTSTRAP_DRAWS, size))
                        sample_weights = weights[resample].sum(axis=1)
                        valid_draw = sample_weights > 0
                        draw = totals[resample[valid_draw]].sum(axis=1) / sample_weights[valid_draw]
                        lo, hi = np.quantile(draw, [.025, .975])
                    rows.append({"protocol": fold.mode, "site": fold.target, "cohort": cohort, "unit": unit,
                                 "reference": reference, "comparison": comparison, "metric": metric,
                                 "matched": int(good.sum()), "delta": delta[good].mean(), "q025": lo, "q975": hi,
                                 "blocks": used, "status": "estimated" if enough else "sparse"})
    if cohort_calendar:
        formal = read_csv(fold.folder / "paired_14d.csv").set_index(["cohort", "reference", "comparison", "metric"], verify_integrity=True)
        for row in rows:
            current = (row["cohort"], row["reference"], row["comparison"], row["metric"])
            reverse = (row["cohort"], row["comparison"], row["reference"], row["metric"])
            if current in formal.index:
                expected = formal.loc[current, ["delta", "q025", "q975"]].to_numpy(float)
            elif reverse in formal.index:
                expected = -formal.loc[reverse, ["delta", "q975", "q025"]].to_numpy(float)
            else:
                raise ValueError(f"Missing formal comparison {current} for {fold.mode}/{fold.target}")
            np.testing.assert_allclose([row["delta"], row["q025"], row["q975"]], expected, rtol=0, atol=2e-12,
                                       equal_nan=True, err_msg=f"Formal bootstrap mismatch for {fold.mode}/{fold.target}: {current}")
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "history_order")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--partial", action="store_true", help="Allow assessment while independent folds are still running")
    args = parser.parse_args()
    output = args.output or args.root / "assessment"
    sys.path.insert(0, str(PROJECT))
    from temporal_design import event_daily, load_all

    sites = load_all()
    daily_support = {name: event_daily(site)[0] for name, site in sites.items()}
    ready = [(mode, args.root / mode / target) for mode, names in FOLD_NAMES.items() for target in sorted(names)
             if (args.root / mode / target / "summary.csv").is_file()]
    if not ready or (not args.partial and len(ready) != sum(map(len, FOLD_NAMES.values()))):
        raise FileNotFoundError(f"Expected all seven completed rolling folds under {args.root}, found {len(ready)}")
    audits, counts, deltas, sensitivity = [], [], [], []
    output.mkdir(parents=True, exist_ok=True)
    for mode, path in ready:
        fold = load_fold(mode, path)
        inputs, windows, masks = audit_histories(fold, sites, daily_support)
        audits.append({"protocol": mode, "site": fold.target, **audit_roles(fold, sites, daily_support),
                       **masks, **exact_outage(fold, windows)})
        counts.extend(availability_summary(fold, inputs))
        deltas.extend(paired_change(fold))
        sensitivity.extend(paired_change(fold, cohort_calendar=False))
    pd.DataFrame(audits).to_csv(output / "history_integrity.csv", index=False)
    pd.DataFrame(counts).to_csv(output / "history_availability.csv", index=False)
    pd.DataFrame(deltas).to_csv(output / "history_paired_14d.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(output / "history_paired_calendar_sensitivity.csv", index=False)
    print(f"Independently audited {len(ready)} rolling folds in {output}")


if __name__ == "__main__":
    main()
