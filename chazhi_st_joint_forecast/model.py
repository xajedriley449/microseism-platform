"""Shared clocks, bands, and factorized forecast calculations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
RESULTS = PROJECT / "results"
COHORTS = WORKSPACE / "chazhi_st_release_benchmark" / "cohorts"
INDEPENDENT = WORKSPACE / "chazhi_st_independent_forecast"
SITES = ("6306", "1208")
BEIJING = ZoneInfo("Asia/Shanghai")
TIME_BINS = ("00:00–06:00", "06:00–12:00", "12:00–18:00", "18:00–24:00")
ENERGY_EDGES = np.array([10_000, 30_000, 50_000, 100_000], dtype=int)
CUTOFFS = {"6306": "2022-12-31", "1208": "2023-03-31"}
HISTORY = pd.Timedelta(days=9)


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def localize_events(events):
    """Parse an explicit +08 clock into the naive Beijing clock used by the heads."""
    if not events.timestamp.str.endswith("+08:00").all():
        raise ValueError("The source event clock must include the Beijing offset +08:00")
    events = events.copy()
    events["event_time"] = pd.to_datetime(events.timestamp, utc=True, format="mixed").dt.tz_convert(BEIJING).dt.tz_localize(None)
    events["timestamp"] = events.event_time
    if events.event_time.isna().any() or not np.isfinite(events.energy_j).all():
        raise ValueError("Nonfinite energy or invalid event timestamp")
    return events


def load_cohorts():
    days = pd.read_csv(COHORTS / "days.csv", dtype={"site": str}, parse_dates=["date"])
    raw = pd.read_csv(COHORTS / "events.csv", dtype={"site": str}, parse_dates=["date"])
    events = localize_events(raw)
    if days.duplicated(["site", "date"]).any() or events.duplicated(["site", "date", "event_id"]).any():
        raise ValueError("Nonunique cohort keys")
    if not events.event_time.dt.normalize().eq(events.date).all():
        raise ValueError("Source event date disagrees with the Beijing clock")
    if not np.array_equal(events.is_cd.eq(1), events.energy_j.ge(ENERGY_EDGES[0])):
        raise ValueError("C+D event labels differ from the raw joule threshold")
    days["eligible"] = days.event_process_strict.eq(1)
    events = events.sort_values("event_time").reset_index(drop=True)
    return days, events


def before_issue(events, issue_at):
    start = events.event_time.searchsorted(issue_at - HISTORY)
    stop = events.event_time.searchsorted(issue_at)
    return events.iloc[start:stop]


def energy_bin(energy):
    return np.searchsorted(ENERGY_EDGES, energy, side="right") - 1


def checked_probabilities(values, size):
    p = np.asarray(values, dtype=float)
    if p.shape != (size,) or np.any(~np.isfinite(p)) or np.any(p <= 0) or abs(float(p.sum()) - 1) > 1e-9:
        raise ValueError(f"Expected {size} positive, normalized probabilities, got {p}")
    return p


def p_any(mu):
    return -np.expm1(-mu)


def time_and_energy(mu, p_time, p_energy):
    """Intensity thinning gives unconditional probabilities including zero-event days."""
    p_time = checked_probabilities(p_time, len(TIME_BINS))
    p_energy = checked_probabilities(p_energy, len(ENERGY_EDGES))
    time_rate = mu * p_time
    tail = np.cumsum(p_energy[::-1])[::-1]
    first = np.exp(-np.r_[0.0, np.cumsum(time_rate)[:-1]]) * p_any(time_rate)
    return {
        "time_mass": p_time.tolist(),
        "time_expected_count": time_rate.tolist(),
        "time_p_at_least_one": p_any(time_rate).tolist(),
        "time_first_unconditional": first.tolist(),
        "energy_band_mass_given_event": p_energy.tolist(),
        "energy_p_event_exceeds": tail.tolist(),
        "energy_p_day_has_exceedance": p_any(mu * tail).tolist(),
        "time_x_energy_expected_count": (mu * np.outer(p_time, p_energy)).tolist(),
    }
