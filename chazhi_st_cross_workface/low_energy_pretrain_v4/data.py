"""Read bounded catalogue partitions and reproduce the locked SOS cohorts."""

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from cd_transfer.catalog import advance_1208, date_range, read_json, sha256


VERSION = Path(__file__).resolve().parent
WORKSPACE = VERSION.parent.parent
SOURCE = WORKSPACE / "chazhi_6306_new6"
TARGET = WORKSPACE / "chazhi_1208_new6"
TARGET_EVENTS = TARGET / "data/source/events_local.csv"
TARGET_LEDGER = TARGET / "data/source/daily_catalog.csv"
TARGET_PILOT = TARGET / "config/spatial_pilot.json"
FROZEN_COHORT = TARGET / "results/new6_spatial_pilot_v1/cohort.csv"
SOURCE_EVENTS = SOURCE / "data/source/events_local.csv"
SOURCE_DOMAIN = SOURCE / "config/domain.json"
TARGET_DOMAIN = TARGET / "config/domain.json"
SOURCE_END = date(2021, 12, 31)
TRAIN_END = date(2023, 2, 28)
VAL_END = date(2023, 3, 31)
EVAL_END = date(2023, 7, 31)
STRESS_START = date(2023, 8, 1)
STRESS_END = date(2023, 9, 26)
STRICT_EXCLUDED = date(2023, 9, 18)
BUDGETS = (14, 30, 241)
EDGES = (1000, 10000, 100000)
HISTORY_FLOOR = 0.05
HISTORY_LAGS = tuple(range(9, 0, -1))
ADVANCE_LAGS = tuple(range(8, 1, -1))
SPLITS = {
    "train": (date(2022, 1, 16), TRAIN_END),
    "validation": (TRAIN_END + timedelta(days=1), VAL_END),
    "evaluation": (VAL_END + timedelta(days=1), EVAL_END),
}


@dataclass(frozen=True)
class WindowBatch:
    """Each date is the last observation of a pretraining window."""

    dates: tuple[date, ...]
    history: np.ndarray


@dataclass(frozen=True)
class Cohort:
    """Each date is a forecast day; each history ends at D-1."""

    dates: tuple[date, ...]
    history: np.ndarray
    y: np.ndarray
    history9: np.ndarray | None


@dataclass(frozen=True)
class Dataset:
    pretrain: dict[str, WindowBatch]
    cohorts: dict[str, Cohort]
    budgets: dict[int, np.ndarray]
    audit: dict


def lag_dates(day, lags=HISTORY_LAGS):
    return tuple(day - timedelta(days=lag) for lag in lags)


def read_through(path, end):
    """Do not materialize data rows from after the stage cutoff."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = row["date"] if "date" in row else row["timestamp"][:10]
            day = date.fromisoformat(text)
            if day <= end:
                yield day, row


def bounded_counts(path, bounds_xyz, end, low_only=False):
    counts = defaultdict(lambda: np.zeros(2 if low_only else 4, dtype=np.int64))
    ids = set()
    for day, row in read_through(path, end):
        energy = float(row["energy_j"])
        if not math.isfinite(energy) or energy < 0:
            raise ValueError(f"Invalid energy on {day} in {path}")
        if low_only and energy >= EDGES[1]:
            continue
        coords = (float(row["local_x_m"]), float(row["local_y_m"]), float(row["z_m"]))
        if not all(math.isfinite(value) for value in coords):
            raise ValueError(f"Invalid XYZ on {day} in {path}")
        if not all(lo <= value <= hi for value, (lo, hi) in zip(coords, bounds_xyz, strict=True)):
            if low_only:
                continue
            raise ValueError(f"1208 event outside the frozen descriptive XYZ domain on {day}")
        stamp = datetime.fromisoformat(row["timestamp"])
        if stamp.date() != day or stamp.utcoffset() != timedelta(hours=8):
            raise ValueError(f"Expected the archived +08:00 origin on {day} in {path}")
        band = sum(energy >= edge for edge in EDGES)
        if band != int(row["energy_band"]) or row["event_id"] in ids:
            raise ValueError(f"Archived band or event key disagreement on {day} in {path}")
        counts[day][band] += 1
        ids.add(row["event_id"])
    return dict(counts)


def target_daily(end, target_bounds):
    rows = list(read_through(TARGET_LEDGER, end))
    ledger = dict(rows)
    if len(rows) != len(ledger):
        raise ValueError("Duplicate archived SOS ledger date")
    target_start = SPLITS["train"][0]
    if tuple(ledger) != tuple(date_range(target_start, end)):
        raise ValueError("1208 ledger calendar differs from the frozen stage")
    amounts = bounded_counts(TARGET_EVENTS, target_bounds, end)
    if set(amounts) - set(ledger):
        raise ValueError("A 1208 event has no ledger date")
    zeros = np.zeros(4, dtype=np.int64)
    known = {}
    low_observed = {}
    for day, row in ledger.items():
        band = amounts.get(day, zeros)
        if int(row["n_catalog"]) != band.sum():
            raise ValueError(f"Catalogue total differs from the ledger on {day}")
        status = row["catalog_status"]
        if status == "report_confirmed_zero":
            if (band.any() or row["sos_report_events"] != "0"
                    or int(row["sos_full_day_report_count"]) < 1 or not row["sos_report_source"]):
                raise ValueError(f"Archived zero is not backed by a full-day SOS report on {day}")
        if status in ("report_confirmed_zero", "catalog_has_records") and row["n_cd"] != "":
            if list(band) != [int(row[f"n_{letter}"]) for letter in "abcd"]:
                raise ValueError(f"Archived energy breakdown is inconsistent on {day}")
            if int(row["n_cd"]) != band[2:].sum():
                raise ValueError(f"Archived C+D count is inconsistent on {day}")
            known[day] = band
        # Excluding days with only C/D events prevents that fact from gating SSL pretraining.
        if day <= TRAIN_END and (band[:2].any() or status == "report_confirmed_zero"):
            low_observed[day] = band[:2]
    return ledger, known, low_observed


def candidates(low_counts, cutoff):
    return tuple(
        day for day in sorted(low_counts) if day <= cutoff
        and all(d in low_counts for d in lag_dates(day + timedelta(days=1)))
    )


def matched_pretrain(source_bounds, target_low):
    source_low = bounded_counts(SOURCE_EVENTS, source_bounds, SOURCE_END, low_only=True)
    source_days = candidates(source_low, SOURCE_END)
    target_days = candidates(target_low, TRAIN_END)
    n = min(len(source_days), len(target_days))
    if not n:
        raise ValueError("No equal-sized consecutive low-energy window sets are available")
    if max(source_days) >= min(target_low):
        raise ValueError("Source pretraining overlaps target catalogue observation dates")
    result = {}
    audit = {}
    for name, all_days, low_counts, cutoff in (
        ("source", source_days, source_low, SOURCE_END), ("target", target_days, target_low, TRAIN_END)
    ):
        days = all_days[-n:]
        lagged = [lag_dates(day + timedelta(days=1)) for day in days]
        history = np.asarray([[low_counts[d] for d in window] for window in lagged], dtype=np.int64)
        unique = sorted({d for window in lagged for d in window})
        included = np.asarray([low_counts[d] for d in unique])
        result[name] = WindowBatch(days, history)
        audit[name] = {
            "cutoff": cutoff.isoformat(), "all_observed_low_energy_days": len(low_counts),
            "available_windows": len(all_days), "selected_windows": len(days),
            "selected_unique_observation_days": len(unique),
            "selected_unique_AB_counts": included.sum(axis=0).tolist(),
            "selected_all_zero_low_energy_days": int(np.sum(included.sum(axis=1) == 0)),
            "first_observation": unique[0].isoformat(), "last_observation": unique[-1].isoformat(),
            "first_window_end": days[0].isoformat(), "window_end_dates": [d.isoformat() for d in days],
            "window_membership": [[d.isoformat() for d in window] for window in lagged],
            "effective_day_range_note": "Inclusive dates; many of the nine-day windows overlap.",
            "coverage_rule": (
                "At least one in-domain A/B record each day, no filled blanks."
                if name == "source" else
                "At least one A/B catalogue record or full-day SOS-confirmed total zero each day."
            ),
        }
    return result, audit


def target_eligible(day, ledger, known, usable_advance):
    row = ledger[day]
    has_report = (
        row["sos_matches_cd"] == "True" and row["sos_report_cd_events"] != ""
        and int(row["sos_full_day_report_count"]) > 0 and bool(row["sos_report_source"])
    )
    if (not has_report or day not in known or not all(d in known for d in lag_dates(day))
            or not all(d in usable_advance for d in lag_dates(day, ADVANCE_LAGS))):
        return False
    if int(row["sos_report_cd_events"]) != known[day][2:].sum():
        raise ValueError(f"Full-day SOS C+D mismatch on {day}")
    return True


def cohort_batch(days, known, show_baseline):
    lagged = [lag_dates(day) for day in days]
    x = np.asarray([[known[d][:2] for d in history] for history in lagged], dtype=np.int64)
    y = np.asarray([known[day][2:].sum() for day in days], dtype=np.int64)
    history9 = None
    if show_baseline:
        past_cd = np.asarray([[known[d][2:].sum() for d in history] for history in lagged])
        history9 = np.maximum(HISTORY_FLOOR, past_cd.mean(axis=1))
    return Cohort(days, x, y, history9)


def cohort_audit(batch):
    return {
        "n_days": len(batch.dates), "n_positive_days": int(np.count_nonzero(batch.y)), "n_cd_events": int(batch.y.sum()),
        "first_date": batch.dates[0].isoformat(), "last_date": batch.dates[-1].isoformat(),
        "date_cd_pairs": [[d.isoformat(), int(n)] for d, n in zip(batch.dates, batch.y, strict=True)],
    }


def load_data(stage):
    if stage not in ("fit", "score"):
        raise ValueError("stage must be 'fit' or 'score'")
    fitting = stage == "fit"
    end = VAL_END if fitting else STRESS_END
    pilot = read_json(TARGET_PILOT)
    s_domain, t_domain = read_json(SOURCE_DOMAIN), read_json(TARGET_DOMAIN)
    assert tuple(s_domain["energy_edges_j"]) == tuple(t_domain["energy_edges_j"]) == EDGES
    assert date.fromisoformat(s_domain["splits"]["train_end"]) == SOURCE_END
    assert tuple(pilot["cohort"]["history_lags_days"]) == HISTORY_LAGS
    assert tuple(pilot["cohort"]["advance_lags_days"]) == ADVANCE_LAGS
    assert {name: tuple(map(date.fromisoformat, v)) for name, v in pilot["splits"].items()} == SPLITS
    source_bounds = tuple((s_domain[f"{axis}_min_m"], s_domain[f"{axis}_max_m"]) for axis in "xyz")
    target_bounds = pilot["grid"]["bounds_xyz_m"]
    input_paths = [
        SOURCE_EVENTS, SOURCE_DOMAIN, TARGET_EVENTS, TARGET_DOMAIN, TARGET_LEDGER, TARGET_PILOT, FROZEN_COHORT,
        VERSION / "PROTOCOL.md",
    ]
    hashes = {str(path): sha256(path) for path in input_paths}
    assert hashes[str(TARGET_EVENTS)] == pilot["sources"]["events_local.csv"]
    assert hashes[str(TARGET_LEDGER)] == pilot["sources"]["daily_catalog.csv"]
    ledger, known, low = target_daily(end, target_bounds)
    usable_advance = {day for day, row in ledger.items() if advance_1208(row)}
    chosen = ("train", "validation") if fitting else ("evaluation",)
    frozen_rows = defaultdict(dict)
    with FROZEN_COHORT.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row["split"]
            if name in chosen:
                day = date.fromisoformat(row["date"])
                if day in frozen_rows[name]:
                    raise ValueError(f"Duplicate frozen {name} day {day}")
                frozen_rows[name][day] = int(row["n_cd"])
    cohorts = {}
    for name in chosen:
        span = tuple(date_range(*SPLITS[name]))
        cohort_dates = tuple(day for day in span if target_eligible(day, ledger, known, usable_advance))
        actual = {day: int(known[day][2:].sum()) for day in cohort_dates}
        if actual != frozen_rows[name]:
            raise ValueError(f"Reproduced {name} dates or labels differ from the archived cohort")
        expected = pilot["cohort"]["expected"][name]
        if (len(actual), sum(actual.values()), sum(y > 0 for y in actual.values())) != (
            expected["days"], expected["cd_events"], expected["positive_days"]
        ):
            raise ValueError(f"Archived {name} denominator has changed")
        cohorts[name] = cohort_batch(cohort_dates, known, show_baseline=not fitting)
    pretrain, pretrain_audit, budgets, budget_audit = {}, {}, {}, {}
    if fitting:
        pretrain, pretrain_audit = matched_pretrain(source_bounds, low)
        train, validation = cohorts["train"], cohorts["validation"]
        for size in BUDGETS:
            ids = np.arange(len(train.dates) - size, len(train.dates), dtype=np.int64)
            budgets[size] = ids
            subset = Cohort(tuple(train.dates[i] for i in ids), train.history[ids], train.y[ids], None)
            budget_audit[str(size)] = {
                **cohort_audit(subset), "additional_validation_label_days": len(validation.dates),
                "additional_validation_cd_events": int(validation.y.sum()),
                "total_high_energy_supervision_days": size + len(validation.dates),
            }
    else:
        all_stress = tuple(date_range(STRESS_START, STRESS_END))
        strict = []
        for day in all_stress:
            if not target_eligible(day, ledger, known, usable_advance) or known[day][2:].any():
                raise ValueError(f"Stress window does not match prior zero-event bounds on {day}")
            r = ledger[day]
            if r["sos_report_events"] != "" and int(r["sos_report_events"]) == known[day].sum():
                strict.append(day)
        assert len(all_stress) == 57 and set(all_stress) - set(strict) == {STRICT_EXCLUDED}
        cohorts["stress"] = cohort_batch(all_stress, known, show_baseline=True)
        cohorts["stress_strict"] = cohort_batch(tuple(strict), known, show_baseline=True)
    assert hashes == {str(path): sha256(path) for path in input_paths}
    audit = {
        "stage": stage, "last_1208_date_materialized": end.isoformat(), "input_sha256": hashes,
        "calendar_timezone": "Asia/Shanghai", "time_origin": "00:00 local, next 24 hours",
        "source_xyz_m": source_bounds, "target_xyz_m": target_bounds, "energy_edges_j": EDGES,
        "source_train_end": SOURCE_END.isoformat(), "target_train_end": TRAIN_END.isoformat(),
        "target_validation_end": VAL_END.isoformat(), "source_monitoring_coverage": "A/B activity proxy; no certified zero days",
        "target_z_note": "Retain the descriptive local SOS Z domain; cross-mine vertical registration unverified.",
        "history_lags_days": HISTORY_LAGS, "advance_lags_used_for_eligibility_only": ADVANCE_LAGS,
        "pretrain": pretrain_audit, "cohorts": {k: cohort_audit(v) for k, v in cohorts.items()}, "budgets": budget_audit,
        "target_heldout_dates_in_fit_cohorts": 0 if fitting else None,
        "learning_input_channels": ["band_A", "band_B"], "operational_cd_history_floor": HISTORY_FLOOR,
        "stress_strict_excluded": None if fitting else STRICT_EXCLUDED.isoformat(),
    }
    return Dataset(pretrain, cohorts, budgets, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    args = parser.parse_args()
    data = load_data(args.stage)
    print(json.dumps(data.audit, ensure_ascii=False, indent=2))
