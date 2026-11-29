"""Forecast the local six-hour bin of a C+D event in the next calendar day."""

from __future__ import annotations

import numpy as np
import pandas as pd


TIME_BINS = ("00:00–06:00", "06:00–12:00", "12:00–18:00", "18:00–24:00")
MODELS = ("uniform", "clock_histogram", "weekday_clock", "recent_cd_clock", "recent_low_clock")
C_D_MIN_J = 10_000.0
LOOKBACK_DAYS = 9
RECENCY_HALF_LIFE_DAYS = 3.0
WEEKDAY_PRIOR_EVENTS = 24.0
RECENT_CD_PRIOR_EVENTS = 8.0
RECENT_LOW_PRIOR_EVENTS = 24.0


def _event_data(events):
    """Normalize already available catalog records without dropping clock precision."""
    timestamps = pd.to_datetime(events["event_time"])
    if timestamps.dt.tz is not None:
        timestamps = timestamps.dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
    if timestamps.isna().any():
        raise ValueError("Event time is required for each catalog row")
    event_day = timestamps.dt.normalize()
    if "date" in events and not (pd.to_datetime(events["date"]) == event_day).all():
        raise ValueError("Catalog date does not match Beijing event time")
    energy = pd.to_numeric(events["energy_j"]).to_numpy(dtype=float)
    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("Event energy must be finite and nonnegative")
    result = pd.DataFrame({
        "timestamp": timestamps.to_numpy(),
        "date": event_day.to_numpy(),
        "bin": (timestamps.dt.hour // 6).to_numpy(),
        "cd": energy >= C_D_MIN_J,
        "blast": events["explicit_blast"].to_numpy() == 1 if "explicit_blast" in events else False,
    })
    return result.sort_values("timestamp", ignore_index=True)


def _counts(bins, weights=None):
    return np.bincount(np.asarray(bins, dtype=np.int64), weights=weights, minlength=4)


def _recent_counts(events, issue):
    if events.empty:
        return np.zeros(4), np.zeros(4)
    timestamps = events["timestamp"].to_numpy()
    start = issue - pd.Timedelta(days=LOOKBACK_DAYS)
    first, stop = timestamps.searchsorted([start.to_datetime64(), issue.to_datetime64()])
    recent = events.iloc[first:stop]
    recent = recent.loc[~recent["blast"]]
    age_days = (issue - recent["timestamp"]).dt.total_seconds().to_numpy() / 86_400
    # Give all four bins within a historical day the same weight. Otherwise a
    # fixed midnight issue would mechanically favor each previous evening.
    recency = 2.0 ** (-np.ceil(age_days) / RECENCY_HALF_LIFE_DAYS)
    cd = recent["cd"].to_numpy()
    bins = recent["bin"].to_numpy()
    return _counts(bins[cd], recency[cd]), _counts(bins[~cd], recency[~cd])


def _distribution(state, issue, model, recent_cd, recent_low):
    if model == "uniform":
        return np.full(4, 0.25)
    clock = np.asarray(state["clock_histogram"], dtype=float)
    if model == "clock_histogram":
        return clock
    if model == "weekday_clock":
        return np.asarray(state["weekday_clock"], dtype=float)[issue.dayofweek]
    if model == "recent_cd_clock":
        counts = recent_cd + state["recent_cd_prior_events"] * clock
        return counts / counts.sum()
    if model == "recent_low_clock":
        low_reference = np.asarray(state["low_energy_clock_histogram"], dtype=float)
        counts = recent_low + state["recent_low_prior_events"] * low_reference
        # A low-energy shift relative to its own training distribution tilts
        # the C+D baseline while retaining its learned diurnal differences.
        adjusted = clock * np.sqrt((counts / counts.sum()) / low_reference)
        return adjusted / adjusted.sum()
    raise ValueError(f"Unknown time-bin model {model!r}")


def fit(events, days, site):
    """Fit clocks on eligible training targets and choose a clock on validation."""
    day_dates = pd.to_datetime(days["date"])
    if day_dates.isna().any() or day_dates.duplicated().any() or not (day_dates == day_dates.dt.normalize()).all():
        raise ValueError("Expected one unique midnight date per site and day")
    eligibility = days["eligible"]
    if not eligibility.isin([True, False]).all():
        raise ValueError("Expected boolean day eligibility")
    training = days["split"].eq("train")
    validation = days["split"].eq("validation")
    train_days = day_dates[training & eligibility]
    validation_days = day_dates[validation & eligibility].sort_values()
    if train_days.empty or validation_days.empty:
        raise ValueError(f"{site} requires eligible train and validation days")
    if day_dates[training].max() >= day_dates[validation].min():
        raise ValueError("Training days must precede all validation days")

    event_dates = pd.to_datetime(events["date"])
    catalog = _event_data(events.loc[event_dates <= validation_days.iloc[-1]])
    train_targets = catalog.loc[catalog["date"].isin(train_days) & catalog["cd"]]
    if train_targets.empty:
        raise ValueError(f"{site} requires training C+D events for time-bin calibration")
    train_counts = _counts(train_targets["bin"])
    prior = (train_counts + 1.0) / (train_counts.sum() + 4.0)
    weekday_counts = np.stack([
        _counts(train_targets.loc[train_targets["date"].dt.dayofweek == weekday, "bin"])
        for weekday in range(7)
    ])
    weekday_counts = weekday_counts + WEEKDAY_PRIOR_EVENTS * prior
    weekday_probabilities = weekday_counts / weekday_counts.sum(axis=1, keepdims=True)
    train_low = catalog.loc[catalog["date"].isin(day_dates[training]) & ~catalog["cd"] & ~catalog["blast"]]
    low_counts = _counts(train_low["bin"])
    low_prior = (low_counts + 1.0) / (low_counts.sum() + 4.0)
    state = {
        "site": str(site),
        "bin_labels": list(TIME_BINS),
        "clock_histogram": prior.tolist(),
        "weekday_clock": weekday_probabilities.tolist(),
        "low_energy_clock_histogram": low_prior.tolist(),
        "recent_cd_prior_events": RECENT_CD_PRIOR_EVENTS,
        "recent_low_prior_events": RECENT_LOW_PRIOR_EVENTS,
        "training_cd_counts": train_counts.tolist(),
        "training_low_counts": low_counts.tolist(),
    }

    validation_targets = catalog.loc[catalog["date"].isin(validation_days) & catalog["cd"]]
    if validation_targets.empty:
        raise ValueError(f"{site} requires validation C+D events for time-bin model selection")
    losses = dict.fromkeys(MODELS, 0.0)
    for issue, targets in validation_targets.groupby("date"):
        target_counts = _counts(targets["bin"])
        recent_cd, recent_low = _recent_counts(catalog, issue)
        for model in MODELS:
            probabilities = _distribution(state, issue, model, recent_cd, recent_low)
            losses[model] -= float(target_counts @ np.log(probabilities))

    state["selected"] = min(MODELS, key=losses.__getitem__)
    summary = [
        {
            "site": str(site),
            "model": model,
            "mean_nll": loss / len(validation_targets),
            "n_events": len(validation_targets),
            "n_days": len(validation_days),
            "n_event_days": int(validation_targets["date"].nunique()),
            "selected": model == state["selected"],
        }
        for model, loss in losses.items()
    ]
    return state, summary


def predict(state, history, issue_at, model=None):
    """Return four probabilities from records strictly before Beijing midnight."""
    issue = pd.Timestamp(issue_at)
    if issue.tz is not None:
        issue = issue.tz_convert("Asia/Shanghai").tz_localize(None)
    if pd.isna(issue) or issue != issue.normalize():
        raise ValueError("Time-bin forecasts must issue at Beijing midnight")
    chosen = state["selected"] if model is None else model
    if chosen in ("recent_cd_clock", "recent_low_clock") and not history.empty:
        recent_cd, recent_low = _recent_counts(_event_data(history), issue)
    else:
        recent_cd, recent_low = np.zeros(4), np.zeros(4)
    return _distribution(state, issue, chosen, recent_cd, recent_low)
