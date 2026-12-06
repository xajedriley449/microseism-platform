"""Check the report's early-advance hypothesis separately from the late holdout."""

from pathlib import Path

import numpy as np
import pandas as pd


CUTOFF_M = 400
REPORT_END = pd.Timestamp("2020-03-31")
SPEED_BINS_M = (0.0, 1.0, 2.0, 3.0, 4.0, np.inf)


def _rate(rows: pd.DataFrame) -> dict:
    n = len(rows)
    events = int(rows["strong_events"].sum())
    return {
        "days": n,
        "events": events,
        "events_per_100_days": 100 * events / n if n else None,
    }


def _rates_for_cutoff(days: pd.DataFrame, cutoff: float) -> dict:
    return {
        stage: {
            "all_eligible_calendar_days": _rate(rows),
            "advancing_days": _rate(rows[rows["advance_m"].gt(0)]),
            "zero_advance_days": _rate(rows[rows["advance_m"].eq(0)]),
        }
        for stage, rows in (("early", days[days["cumulative_m"].le(cutoff)]),
                            ("later", days[days["cumulative_m"].gt(cutoff)]))
    }


def _sample_advancing_day_rates(rows: pd.DataFrame, seed: int) -> np.ndarray:
    dates = pd.date_range(rows.index.min(), rows.index.max(), freq="D")
    advanced = rows["advance_m"].gt(0)
    calendar = pd.DataFrame({"exposure": advanced.astype(int),
                             "events": rows["strong_events"].where(advanced, 0)})
    values = calendar.reindex(dates, fill_value=0).to_numpy()
    rng = np.random.default_rng(seed)
    block = min(14, len(values))
    starts = rng.integers(0, len(values) - block + 1,
                          size=(4000, int(np.ceil(len(values) / block))))
    indices = (starts[:, :, None] + np.arange(block)).reshape(4000, -1)[:, :len(values)]
    sample = values[indices].sum(axis=1)
    return np.divide(100 * sample[:, 1], sample[:, 0],
                     out=np.full(len(sample), np.nan), where=sample[:, 0] > 0)


def score_early_advance(data, output: Path) -> dict:
    days = data.days.loc[data.days.index > REPORT_END].copy()
    high = data.events[data.events["energy_j"].gt(100_000)].groupby("day").size()
    days["strong_events"] = high.reindex(days.index, fill_value=0)
    eligible = (days["advance_valid"].eq(1) & days["chainage_valid"].eq(1)
                & days["monitor_reported_normal"].eq(True)
                & days["cumulative_m"].notna() & days["advance_m"].ge(0))
    days["eligible_for_phase_comparison"] = eligible
    days["phase_400m"] = np.where(days["cumulative_m"].le(CUTOFF_M), "early", "later")
    days["known_monitor_activity"] = days["catalog_count"].gt(0)
    included = days[eligible]
    early = included[included["phase_400m"].eq("early")]
    later = included[included["phase_400m"].eq("later")]
    rate_draw_difference = _sample_advancing_day_rates(early, 6306) - _sample_advancing_day_rates(later, 6307)
    interval = np.nanquantile(rate_draw_difference, [0.025, 0.975]).tolist()

    advancing = included[included["advance_m"].gt(0)].copy()
    advancing["speed_bin"] = np.searchsorted(SPEED_BINS_M, advancing["advance_m"], side="left") - 1
    speed_rows = []
    for index, (lo, hi) in enumerate(zip(SPEED_BINS_M[:-1], SPEED_BINS_M[1:])):
        group = advancing[advancing["speed_bin"].eq(index)]
        early_stats = _rate(group[group["phase_400m"].eq("early")])
        later_stats = _rate(group[group["phase_400m"].eq("later")])
        speed_rows.append({
            "speed_lower_exclusive_m": lo,
            "speed_upper_inclusive_m": hi if np.isfinite(hi) else None,
            "early_days": early_stats["days"],
            "early_events": early_stats["events"],
            "later_days": later_stats["days"],
            "later_events": later_stats["events"],
            "early_rate_per_100_days": early_stats["events_per_100_days"],
            "later_rate_per_100_days": later_stats["events_per_100_days"],
            "used_in_standardized_rate": min(early_stats["days"], later_stats["days"]) >= 5,
        })
    overlap = [row for row in speed_rows if row["used_in_standardized_rate"]]
    group_weights = [row["early_days"] + row["later_days"] for row in overlap]
    standardized = {
        f"{stage}_events_per_100_days": float(np.average(
            [row[f"{stage}_rate_per_100_days"] for row in overlap], weights=group_weights))
        for stage in ("early", "later")
    } if overlap else {}
    output_columns = [
        "strong_events", "advance_m", "cumulative_m", "monitor_reported_normal",
        "eligible_for_phase_comparison", "phase_400m", "known_monitor_activity",
    ]
    day_export = days[output_columns].astype(object)
    day_export.where(day_export.notna(), "").to_csv(output / "early_advance_daily.csv", index_label="day")
    strata_export = pd.DataFrame(speed_rows).astype(object)
    strata_export.where(strata_export.notna(), "").to_csv(output / "early_advance_speed_strata.csv", index=False)
    return {
        "report_cutoff": str(REPORT_END.date()),
        "hypothesis": "The report highlights the first 400 m of 6306 cumulative advance.",
        "target": "Catalogue events strictly above 100000 J within the original 6306 XYZ domain.",
        "eligibility": "Valid retrospective daily advance and chainage, reported normal monitoring.",
        "excluded_days": int((~eligible.fillna(False)).sum()),
        "main_400m": _rates_for_cutoff(included, CUTOFF_M),
        "activity_proxy_400m": _rates_for_cutoff(included[included["known_monitor_activity"]], CUTOFF_M),
        "cutoff_sensitivity": {str(cutoff): _rates_for_cutoff(included, cutoff) for cutoff in (350, 450)},
        "advancing_day_rate_difference_per_100_days_95_block_interval": interval,
        "speed_standardization": {"pooled_days_weights": group_weights, **standardized},
        "scope": "Retrospective phase association. Advance speeds, operational regimes and detection can vary with phase; monitoring reports are not independently confirmed.",
    }
