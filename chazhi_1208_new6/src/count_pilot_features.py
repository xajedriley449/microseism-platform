"""Causal daily count features on the frozen 1208 spatial pilot cohort."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from math import exp, isfinite
from pathlib import Path

import numpy as np

from catalog import ROOT, read_csv, sha256
from spatial_pilot_data import MINING_CHANNELS, SpatialPilotData


HISTORY = slice(0, 18)
MINING = slice(18, 28)
MEMORY = slice(28, 29)
TAU_DAYS = 60.0
NAMES = (
    *(f"log1p_{band}_D-{lag}" for lag in range(9, 0, -1) for band in ("AB", "CD")),
    *(f"advance_{name}" for name in MINING_CHANNELS),
    "log1p_CD_tau60_rate",
)
KNOWN_STATUSES = {"catalog_has_records", "report_confirmed_zero"}


@dataclass(frozen=True)
class MemoryDay:
    date: str
    lag_count: int
    calendar_lags: int
    coverage: float
    effective_weight: float
    event_weight: float
    rate: float
    last_known_date: str | None


@dataclass(frozen=True)
class CountFeatures:
    dates: tuple[str, ...]
    design: np.ndarray
    raw: np.ndarray
    targets: np.ndarray
    splits: dict[str, np.ndarray]
    names: tuple[str, ...]
    memory: tuple[MemoryDay, ...]
    mean: np.ndarray
    std: np.ndarray
    constant: np.ndarray
    metadata: dict


def causal_memory(
    dates: Sequence[str], daily_cd: Sequence[int | None], tau_days: float = TAU_DAYS,
) -> tuple[MemoryDay, ...]:
    """Return pre-update states over a calendar. None denotes unobserved C+D."""
    if not isfinite(tau_days) or tau_days <= 0:
        raise ValueError("The memory decay scale must be finite and positive")
    decay = exp(-1.0 / tau_days)
    weight = event_weight = possible_weight = 0.0
    lag_count = 0
    last_known = None
    previous = None
    states = []
    for calendar_lags, (day, observed) in enumerate(zip(dates, daily_cd, strict=True)):
        current = date.fromisoformat(day)
        if previous is not None and current != previous + timedelta(days=1):
            raise ValueError("Memory requires consecutive dates, including unknown dates")
        if observed is not None and (not isinstance(observed, (int, np.integer)) or observed < 0):
            raise ValueError(f"Invalid C+D count on {day}: {observed!r}")
        states.append(MemoryDay(
            day, lag_count, calendar_lags, weight / possible_weight if possible_weight else 0.0,
            weight, event_weight, event_weight / weight if weight else 0.0, last_known,
        ))
        possible_weight = decay * possible_weight + 1.0
        weight *= decay
        event_weight *= decay
        if observed is not None:
            weight += 1.0
            event_weight += int(observed)
            lag_count += 1
            last_known = day
        previous = current
    return tuple(states)


def observed_counts(data: SpatialPilotData, source: Path):
    """Return observed AB/CD totals and explicit None for unknown ledger days."""
    rows = read_csv(source)
    calendar = tuple(row["date"] for row in rows)
    if len(set(calendar)) != len(calendar) or set(calendar) != set(data.catalog_days):
        raise ValueError("Count ledger and spatial catalogue dates differ")
    observed = {}
    for row in rows:
        day = row["date"]
        if row["catalog_status"] not in KNOWN_STATUSES:
            observed[day] = None
            continue
        event = data.catalog_days[day]
        cd = int(np.count_nonzero(event.bands >= 2))
        ab = len(event.event_ids) - cd
        if row["n_cd"] == "" or cd != int(row["n_cd"]) or (
                row["catalog_status"] == "report_confirmed_zero" and ab + cd != 0):
            raise ValueError(f"Known count ledger disagrees with source catalogue on {day}")
        observed[day] = (ab, cd)
    return calendar, observed


def build_count_features(data: SpatialPilotData, project: Path | None = None) -> CountFeatures:
    """Build one train-standardized matrix shared by all matched count arms."""
    root = ROOT if project is None else Path(project)
    ledger = root / "data/source/daily_catalog.csv"
    ledger_hash = sha256(ledger)
    if ledger_hash != data.checks["source_sha256"]["daily_catalog.csv"]:
        raise ValueError("Count features require the same frozen ledger as the spatial pilot")
    calendar, observed = observed_counts(data, ledger)
    cd_calendar = [None if observed[day] is None else observed[day][1] for day in calendar]
    memory = {state.date: state for state in causal_memory(calendar, cd_calendar)}
    dates = tuple(sorted(data.days))
    date_index = {day: index for index, day in enumerate(dates)}
    split_indices = {key: np.array([date_index[day] for day in days], dtype=np.int32)
                     for key, days in data.splits.items()}
    if sum(map(len, split_indices.values())) != len(dates) or len(set().union(*split_indices.values())) != len(dates):
        raise ValueError("Count model splits must partition the frozen cohort")
    raw = np.empty((len(dates), len(NAMES)), dtype=np.float64)
    targets = np.empty(len(dates), dtype=np.int32)
    for i, day in enumerate(dates):
        pilot = data.days[day]
        history = [observed[prior] for prior in pilot.history_days]
        if len(history) != 9 or any(counts is None for counts in history):
            raise ValueError(f"Unknown nine-day history in the frozen count cohort on {day}")
        raw[i, HISTORY] = np.log1p(np.asarray(history, dtype=np.float64).ravel())
        advance = data.mining(day)
        if advance.shape != (10,) or not np.isfinite(advance).all():
            raise ValueError(f"Invalid lagged-advance feature vector on {day}")
        raw[i, MINING] = advance
        raw[i, MEMORY] = np.log1p(memory[day].rate)
        targets[i] = pilot.n_cd

    train = raw[split_indices["train"]]
    mean, std = train.mean(axis=0), train.std(axis=0)
    constant = np.ptp(train, axis=0) == 0.0
    std[constant] = 0.0
    design = np.zeros(raw.shape, dtype=np.float32)
    varying = ~constant
    design[:, varying] = (raw[:, varying] - mean[varying]) / std[varying]
    if not np.isfinite(design).all():
        raise ValueError("Nonfinite values in the count feature design")
    metadata = {
        "ledger_sha256": ledger_hash,
        "design_columns": list(NAMES),
        "slot_ranges": {"history": [0, 18], "mining": [18, 28], "memory": [28, 29]},
        "history_order": "D-9 through D-1, AB first and CD second within each day; log1p counts",
        "advance_lags_days": list(range(8, 1, -1)),
        "advance_q95_train_m": data.mining_q95_m,
        "memory_tau_days": TAU_DAYS,
        "memory_order": "Predict D before consuming D. Calendar weight decays daily; sources only through D-1.",
        "memory_rate": "log1p(S/W), where S sums past weighted CD counts and W past known-date weights",
        "memory_known_days": "Catalogue-record or report-confirmed zero dates; unknown dates add neither CD nor weight",
        "memory_coverage": "W divided by the available-calendar weight including all dates since ledger start",
        "normalization_fitted_on": "All frozen training targets, including confirmed zeros",
        "normalization_fit_days": len(train),
        "constant_slots_zeroed": [name for name, is_constant in zip(NAMES, constant, strict=True) if is_constant],
    }
    return CountFeatures(dates, design, raw, targets, split_indices, NAMES, tuple(memory[day] for day in dates),
                         mean, std, constant, metadata)
