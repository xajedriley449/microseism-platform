"""Assess frozen-plan cold starts and matched realized-engineering controls."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
FOLD_MODES = ("whole_face", "strict_forward")
LEAD_EDGES = (0, 30, 90, 180, 365, np.inf)
LEAD_LABELS = ("001–030", "031–090", "091–180", "181–365", "366+")
PROGRESS_EDGES = (-np.inf, 0.25, 0.5, 0.75, 1.0, np.inf)
PROGRESS_LABELS = ("<25%", "25–50%", "50–75%", "75–100%", ">100%")
FOCUS_PAIRS = (("static_layout", "plan_nominal"), ("plan_nominal", "plan_mix"),
               ("plan_nominal", "observed_front"), ("plan_nominal", "observed_engineering"),
               ("observed_front", "observed_engineering"))
BOOTSTRAP_SEED = 63071127
BOOTSTRAP_DRAWS = 5000
COUNT_METRICS = ("count_nll", "count_brier", "count_mae", "joint_nll", "hurdle_count_nll_exact", "hurdle_any_brier")
LOCATION_METRICS = ("mass_nll", "hit_1", "hit_2p5", "hit_5", "hit_10", "hit_80")
FORECAST_ARMS = ("plan_nominal", "plan_slow", "plan_fast", "plan_stop", "plan_mix")
ARCHIVE_ARMS = {"static_layout", *FORECAST_ARMS, "observed_front", "observed_engineering"}


@dataclass
class Fold:
    mode: str
    face: str
    folder: Path
    forecast: pd.DataFrame
    daily: pd.DataFrame
    events: pd.DataFrame
    summary: pd.DataFrame
    threshold_j: float


def canonical(frame):
    aliases = {
        "model": ("arm",),
        "expected_count": ("forecast_rate", "rate", "expected_cd"),
        "prob_any_cd": ("prob_any", "p_any_cd", "p_any", "occurrence_probability"),
        "events": ("observed_count", "observed_cd", "n_cd"),
        "planned_front_x_m": ("front_x", "plan_front_x_m", "front_x_m"),
        "actual_front_x_m": ("observed_front_x_m", "realized_front_x_m"),
        "mass_nll": ("location_nll",),
        "count_brier": ("brier_any", "brier_ge1"),
        "hit_80": ("hit80", "in_80_mass", "within_80_mass"),
        "area80_m2": ("region80_area_m2", "area_80_m2", "region_80_area_m2", "mass80_area_m2"),
        "forecast_center_x_m": ("centroid_x_m", "center_x_m", "mean_x_m"),
        "forecast_center_y_m": ("centroid_y_m", "mean_y_m"),
    }
    renames = {}
    for name, candidates in aliases.items():
        if name not in frame:
            match = next((candidate for candidate in candidates if candidate in frame), None)
            if match is not None:
                renames[match] = name
    return frame.rename(columns=renames)


def read_by_cohort(folder, name):
    candidates = (folder / name, folder / "all_eligible" / name, folder / "matched_front" / name,
                  folder / "with_front" / name)
    parts = []
    for path in candidates:
        if not path.is_file():
            continue
        expected = "matched_front" if path.parent.name in {"matched_front", "with_front"} else "all_eligible"
        try:
            data = canonical(pd.read_csv(path, dtype={"site": str, "face": str, "event_id": str}))
        except pd.errors.EmptyDataError:
            continue
        if "cohort" not in data:
            data["cohort"] = expected
        parts.append(data)
    if not parts:
        raise FileNotFoundError(f"No {name} in {folder}")
    return pd.concat(parts, ignore_index=True).drop_duplicates().reset_index(drop=True)


def read_fold(mode, folder):
    truth = read_by_cohort(folder, "daily_scores.csv")
    event = read_by_cohort(folder, "event_scores.csv")
    summary = read_by_cohort(folder, "summary.csv")
    thresholds = summary.threshold_j.dropna().unique() if "threshold_j" in summary else [10_000.0]
    if len(thresholds) != 1:
        raise ValueError(f"Assess folds at a single declared primary energy threshold: {folder}")
    forecast = canonical(pd.read_csv(folder / "forecast_daily.csv"))
    for frame in (forecast, truth, event):
        frame["date"] = pd.to_datetime(frame["date"]).dt.strftime("%Y-%m-%d")
    if forecast.duplicated(["model", "date"]).any():
        raise ValueError(f"Duplicate model/date forecasts in {folder}")
    if truth.duplicated(["cohort", "model", "date"]).any():
        raise ValueError(f"Duplicate model/date day scores in {folder}")
    if event.duplicated(["cohort", "model", "date", "event_id"]).any():
        raise ValueError(f"Duplicate model/event scores in {folder}")
    if "count_nll_exact" in forecast:
        extra = [name for name in ("hurdle_count_nll_exact", "hurdle_any_brier", "hurdle_expected_count") if name in forecast]
        law = forecast[["model", "date", "count_nll_exact", "prob_any_cd", *extra]].rename(
            columns={"prob_any_cd": "law_prob_any_cd"})
        truth = truth.merge(law, on=["model", "date"], how="left", validate="many_to_one")
        truth["count_nll_poisson"] = truth.count_nll
        truth["count_brier_poisson"] = truth.count_brier
        truth["count_nll"] = truth.count_nll_exact.where(truth.count_nll_exact.notna(), truth.count_nll)
        exact_brier = np.square(truth.law_prob_any_cd - truth.events.gt(0).astype(float))
        truth["count_brier"] = exact_brier.where(exact_brier.notna(), truth.count_brier)
        by_model = truth.groupby(["cohort", "model"], sort=False)[["count_nll", "count_brier", *extra]].mean()
        summary = summary.rename(columns={"count_nll": "count_nll_poisson", "count_brier": "count_brier_poisson"})
        summary = summary.merge(by_model.reset_index(), on=["cohort", "model"], how="left", validate="one_to_one")
    return Fold(mode, folder.name, folder, forecast, truth, event, summary, float(thresholds[0]))


def nominal_calendar(fold):
    nominal = fold.forecast.loc[fold.forecast.model.eq("plan_nominal")].sort_values("date").copy()
    if nominal.empty:
        raise ValueError(f"No nominal plan forecast in {fold.folder}")
    dates = pd.to_datetime(nominal.date)
    if "lead_day" not in nominal:
        nominal["lead_day"] = (dates - dates.iloc[0]).dt.days + 1
    nominal = nominal.loc[nominal.lead_day.ge(1)].copy()
    if nominal.empty or not nominal.lead_day.is_monotonic_increasing:
        raise ValueError(f"Noncausal or unordered plan lead indices in {fold.folder}")
    nominal["lead_bin"] = pd.cut(nominal.lead_day, LEAD_EDGES, labels=LEAD_LABELS)
    if "panel_progress" in nominal:
        nominal["progress_bin"] = pd.cut(nominal.panel_progress, PROGRESS_EDGES, labels=PROGRESS_LABELS,
                                          right=False)
        nominal.loc[nominal.panel_progress.eq(1), "progress_bin"] = "75–100%"
    if {"planned_front_x_m", "actual_front_x_m"}.issubset(nominal.columns):
        front_error = (nominal.planned_front_x_m - nominal.actual_front_x_m).abs()
        nominal["front_error_bin"] = pd.cut(front_error, [0, 50, 150, np.inf], labels=["0–50 m", "50–150 m", ">150 m"],
                                             include_lowest=True)
    return nominal


def append_context(data, fold):
    return data.assign(mode=fold.mode, target=fold.face, threshold_j=fold.threshold_j)


def support_summary(fold, nominal):
    scored = fold.daily.loc[fold.daily.model.eq("plan_nominal")]
    rows = []
    for cohort, data in scored.groupby("cohort", sort=False):
        missing = len(nominal) - data.date.nunique()
        if missing < 0:
            raise ValueError(f"More scoring dates than nominal issue dates in {fold.folder}")
        rows.append({"cohort": cohort, "plan_first": nominal.date.iloc[0], "plan_last": nominal.date.iloc[-1],
                     "plan_days": len(nominal), "score_first": data.date.min(), "score_last": data.date.max(),
                     "scored_days": len(data), "unscored_plan_days": missing, "score_fraction": len(data) / len(nominal),
                     "positive_days": int(data.events.gt(0).sum()), "threshold_events": int(data.events.sum())})
    return append_context(pd.DataFrame(rows), fold)


def by_bin(fold, nominal, bin_name):
    if bin_name not in nominal:
        return pd.DataFrame()
    keys = ["cohort", "model", bin_name]
    index = nominal[["date", bin_name]]
    days = fold.daily.merge(index, on="date", how="left", validate="many_to_one")
    events = fold.events.merge(index, on="date", how="left", validate="many_to_one")
    daily_metrics = {name: (name, "mean") for name in COUNT_METRICS if name in days}
    daily_metrics.update(scored_days=("date", "size"), observed_events=("events", "sum"),
                         positive_days=("events", lambda values: int(values.gt(0).sum())))
    if "expected_count" in days:
        daily_metrics["expected_events"] = ("expected_count", "sum")
    event_metrics = {name: (name, "sum" if name.startswith("hit_") else "mean")
                     for name in LOCATION_METRICS if name in events}
    event_metrics["event_count"] = ("event_id", "size")
    summary = days.groupby(keys, observed=True, sort=True).agg(**daily_metrics).reset_index()
    scored_events = events.groupby(keys, observed=True, sort=True).agg(**event_metrics).reset_index()
    summary = summary.merge(scored_events, on=keys, how="left", validate="one_to_one")
    summary["event_count"] = summary.event_count.fillna(0).astype(int)
    if not np.array_equal(summary.event_count, summary.observed_events):
        raise ValueError(f"Daily and event score denominators differ for {fold.folder} {bin_name}")
    return append_context(summary, fold)


def paired_draw(values, dates, date0):
    offsets = (pd.to_datetime(dates) - date0).dt.days.to_numpy() // 14
    valid = np.isfinite(values)
    if not valid.any():
        return np.nan, np.nan, np.nan, 0
    _, groups = np.unique(offsets[valid], return_inverse=True)
    sizes = np.bincount(groups)
    sums = np.bincount(groups, weights=values[valid])
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(sums), size=(BOOTSTRAP_DRAWS, len(sums)))
    statistics = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    lo, hi = np.quantile(statistics, [0.025, 0.975])
    return values[valid].mean(), lo, hi, len(sums)


def focused_pairs(fold, nominal):
    rows = []
    bins = nominal.set_index("date").lead_bin
    date0 = pd.Timestamp(nominal.date.iloc[0])
    for unit, frame, metrics in (("day", fold.daily, COUNT_METRICS), ("event", fold.events, LOCATION_METRICS)):
        keys = ["date"] if unit == "day" else ["date", "event_id"]
        metrics = [metric for metric in metrics if metric in frame]
        for cohort, data in frame.groupby("cohort", sort=False):
            arms = {name: group.set_index(keys)[metrics] for name, group in data.groupby("model", sort=False)}
            for left, right in FOCUS_PAIRS:
                if left not in arms or right not in arms:
                    continue
                aligned = arms[left].join(arms[right], how="inner", validate="one_to_one", lsuffix="_base", rsuffix="_other")
                if len(aligned) != len(arms[left]) or len(aligned) != len(arms[right]):
                    raise ValueError(f"Mismatched paired keys for {fold.folder} {cohort} {left}/{right}")
                paired = aligned.reset_index()
                lead_bins = paired.date.map(bins).astype(object)
                slices = {"all": np.ones(len(paired), dtype=bool),
                          **{label: lead_bins.eq(label).to_numpy() for label in LEAD_LABELS}}
                for label, mask in slices.items():
                    if not mask.any():
                        continue
                    for metric in metrics:
                        values = paired.loc[mask, f"{metric}_other"].to_numpy(float) - paired.loc[mask, f"{metric}_base"].to_numpy(float)
                        delta, lo, hi, blocks = paired_draw(values, paired.loc[mask, "date"], date0)
                        rows.append({"cohort": cohort, "lead_bin": label, "unit": unit, "reference": left,
                                     "comparison": right, "metric": metric, "matched": len(values), "delta": delta,
                                     "q025": lo, "q975": hi, "blocks": blocks})
    return append_context(pd.DataFrame(rows), fold)


def matched_nominal(fold, nominal):
    if "actual_front_x_m" not in nominal:
        return nominal.iloc[0:0].copy()
    return nominal.loc[nominal.actual_front_x_m.notna() & nominal.planned_front_x_m.notna()].copy()


def geometry_stress(fold, nominal):
    pairs = matched_nominal(fold, nominal)
    if pairs.empty:
        return pd.DataFrame()
    groups = [("all", pairs), *pairs.groupby("lead_bin", observed=True, sort=True)]
    rows = []
    for tag, days in groups:
        delta = days.planned_front_x_m - days.actual_front_x_m
        absolute = delta.abs()
        rows.append({"lead_bin": tag, "matched_front_days": len(days), "bias_x_m": delta.mean(),
                     "mae_x_m": absolute.mean(), "median_x_m": absolute.median(),
                     "rmse_x_m": np.sqrt(np.square(delta).mean()), "p90_x_m": absolute.quantile(.9),
                     "max_x_m": absolute.max(), "share_within_50m": absolute.le(50).mean()})
    return append_context(pd.DataFrame(rows), fold)


def plan_stress(fold, nominal):
    plan = fold.forecast.loc[fold.forecast.model.isin(FORECAST_ARMS)]
    metrics = [col for col in ("expected_count", "prob_any_cd", "planned_front_x_m", "area80_m2",
                               "forecast_center_x_m", "forecast_center_y_m") if col in plan]
    rows = []
    for tag, dates in [("all", nominal.date), *((key, group.date) for key, group in nominal.groupby("lead_bin", observed=True, sort=True))]:
        support = plan.loc[plan.date.isin(dates)]
        for arm, days in support.groupby("model", sort=False):
            result = {"lead_bin": tag, "model": arm, "plan_days": len(days),
                      **{f"{metric}_mean": days[metric].mean() for metric in metrics}}
            if "expected_count" in days:
                result["expected_count_sum"] = days.expected_count.sum(min_count=1)
            if "planned_front_x_m" in days:
                result["planned_front_final_m"] = days.loc[days.date.eq(days.date.max()), "planned_front_x_m"].iloc[0]
            rows.append(result)
        scenarios = support.loc[~support.model.eq("plan_mix")]
        gaps = {f"{metric}_spread_mean": (scenarios.groupby("date")[metric].max() -
                                         scenarios.groupby("date")[metric].min()).mean() for metric in metrics}
        rows.append({"lead_bin": tag, "model": "scenario_spread", "plan_days": scenarios.date.nunique(), **gaps})
    return append_context(pd.DataFrame(rows), fold)


def risk_persistence(fold):
    if "prob_any_cd" not in fold.forecast:
        return pd.DataFrame()
    forecasts = fold.forecast.loc[fold.forecast.model.isin(ARCHIVE_ARMS - {"observed_front", "observed_engineering"})]
    if "lead_day" in forecasts:
        forecasts = forecasts.loc[forecasts.lead_day.ge(1)]
    rows = []
    for arm, group in forecasts.sort_values("date").groupby("model", sort=False):
        p = group.prob_any_cd
        if p.isna().any() or not p.between(0, 1).all():
            raise ValueError(f"Missing or invalid P(any C+D) in {fold.folder} {arm}")
        for threshold in (.25, .50):
            high = group.loc[p.ge(threshold), "date"]
            if len(high):
                block = pd.to_datetime(high).diff().ne(pd.Timedelta(days=1)).cumsum()
                longest = int(high.groupby(block).size().max())
            else:
                longest = 0
            rows.append({"model": arm, "threshold": threshold, "plan_days": len(group),
                         "days_at_or_above": len(high), "longest_consecutive_days": longest,
                         "mean_probability": p.mean(), "max_probability": p.max()})
    return append_context(pd.DataFrame(rows), fold)


def read_case(path):
    with np.load(path, allow_pickle=False) as packet:
        x, y = packet["x_edges"], packet["y_edges"]
        marks = next((packet[key] for key in ("observed_xy", "obs_xy") if key in packet), np.empty((0, 2)))
        date = str(packet["date"].item()) if "date" in packet else path.stem
        fields = {name[:-3]: packet[name] for name in packet.files if name.endswith("_xy") and name[:-3] in ARCHIVE_ARMS}
        segments = {name.removesuffix("_front_segments"): packet[name] for name in packet.files if name.endswith("_front_segments")}
        actual_segments = next((packet[key] for key in ("actual_front_segments", "observed_segments", "observed_front_segments")
                                if key in packet), np.empty((0, 2, 2)))
    if marks.size == 0:
        marks = np.empty((0, 2))
    if marks.shape != (len(marks), 2):
        raise ValueError(f"Invalid observed XY points in {path}")
    shape = (len(x) - 1, len(y) - 1)
    for arm, field in fields.items():
        if field.shape != shape and field.shape == shape[::-1]:
            field = field.T
            fields[arm] = field
        if field.shape != shape or not np.isfinite(field).all() or (field < 0).any():
            raise ValueError(f"Invalid XY mass for {arm} in {path}")
        np.testing.assert_allclose(field.sum(dtype=float), 1, rtol=0, atol=2e-5)
    return date, x, y, marks, fields, segments, actual_segments


def summarize_cases(fold):
    rows = []
    for path in sorted((fold.folder / "cases").glob("*.npz")):
        date, x, y, marks, fields, _, _ = read_case(path)
        area = np.outer(np.diff(x), np.diff(y))
        for name, field in fields.items():
            _, region_area, _ = case_regions(field, area, [0.5, 0.8, 0.9])
            rows.append({"date": date, "model": name, "observed_events": len(marks),
                         "area50_m2": region_area[0], "area80_m2": region_area[1], "area90_m2": region_area[2],
                         "forecast_center_x_m": field.sum(axis=1) @ ((x[:-1] + x[1:]) / 2),
                         "forecast_center_y_m": field.sum(axis=0) @ ((y[:-1] + y[1:]) / 2)})
    return append_context(pd.DataFrame(rows), fold)


def case_regions(field, area, limits):
    density = field / area
    ordering = np.argsort(-density.ravel(), kind="stable")
    cumulative = np.cumsum(field.ravel()[ordering])
    cuts = np.searchsorted(cumulative, limits, side="left")
    region_area = np.cumsum(area.ravel()[ordering])[cuts]
    levels = density.ravel()[ordering[cuts]]
    return density, region_area, levels


def write_table(output, name, frames):
    ready = [frame for frame in frames if not frame.empty]
    table = pd.concat(ready, ignore_index=True) if ready else pd.DataFrame()
    table.to_csv(output / name, index=False)


def complete_fold(folder):
    if not folder.is_dir() or not (folder / "forecast_daily.csv").is_file():
        return False
    locations = (folder, folder / "all_eligible")
    required = ("daily_scores.csv", "event_scores.csv", "summary.csv")
    return all(any((path / name).is_file() for path in locations) for name in required)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tables-only", action="store_true")
    args = parser.parse_args()
    output = args.output or args.root / "assessment"
    output.mkdir(parents=True, exist_ok=True)
    folds = [read_fold(mode, folder) for mode in FOLD_MODES for folder in sorted((args.root / mode).glob("*"))
             if complete_fold(folder)]
    if not folds:
        raise FileNotFoundError(f"No finished cold-start results under {args.root}")
    nominal = [nominal_calendar(fold) for fold in folds]
    write_table(output, "score_comparison.csv", [append_context(fold.summary, fold) for fold in folds])
    write_table(output, "coverage.csv", [support_summary(fold, dates) for fold, dates in zip(folds, nominal, strict=True)])
    for feature in ("lead_bin", "progress_bin", "front_error_bin"):
        write_table(output, feature + "_scores.csv", [by_bin(fold, dates, feature) for fold, dates in zip(folds, nominal, strict=True)])
    for filename, measure in (("paired_14d_focus.csv", focused_pairs), ("geometry_stress.csv", geometry_stress),
                              ("plan_sensitivity.csv", plan_stress)):
        write_table(output, filename, [measure(fold, dates) for fold, dates in zip(folds, nominal, strict=True)])
    write_table(output, "case_shape.csv", [summarize_cases(fold) for fold in folds])
    write_table(output, "risk_persistence.csv", [risk_persistence(fold) for fold in folds])
    if not args.tables_only:
        from plot_cold_start import render
        render(folds, nominal, output)
    notes = {"folds": [{"mode": fold.mode, "target": fold.face, "threshold_j": fold.threshold_j} for fold in folds],
             "lead_bins": ["1–30", "31–90", "91–180", "181–365", "366+"],
             "forecast_calendar": "Lead indexes <= 0 are pre-launch setup days, excluded from forecast duration and plan-coverage denominators.",
             "progress_groups": "All arms use the nominal schedule's physical progress group for each issue date.",
             "paired_uncertainty": "Same target keys compare each arm. Fixed 14-calendar-day blocks within each fold and reporting subset; interval assesses within-face replay variation.",
             "count_and_joint": "Count summaries prefer exact emitted predictive-law log scores and probabilities. joint_nll retains the upstream Poisson-grid score as a secondary diagnostic.",
             "case_selection": "All archived cases are assessed. If more than three are provided in a fold, visualization uses chronological first, middle and last candidate dates independent of event outcomes.",
             "case_area": "Area sums through the cell crossing the 50%, 80%, or 90% mass threshold after sorting by physical probability density.",
             "risk_persistence": "Descriptive duration at fixed event-probability levels of 0.25 and 0.50, across all emitted plan dates, including dates without test targets. These are benchmark levels."}
    (output / "assessment_protocol.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Assessed {len(folds)} cold-start folds in {output}")


if __name__ == "__main__":
    main()
