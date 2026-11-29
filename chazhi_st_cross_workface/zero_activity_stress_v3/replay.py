"""CPU replay of fixed daily count models on the 1208 report-matched zero window."""

import csv
import json
import math
import platform
from datetime import date, timedelta
from pathlib import Path
from statistics import fmean

import numpy as np

from cd_transfer.catalog import advance_1208, read_csv, read_json, sha256, tabulate_events
from .frozen_h0 import replay_h0


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
TARGET = ROOT.parent / "chazhi_1208_new6"
OLD = ROOT / "cd_transfer" / "results"
START, END = date(2023, 8, 1), date(2023, 9, 26)
MAIN_FIRST, MAIN_LAST = date(2023, 4, 1), date(2023, 7, 31)
FLOOR = 0.05
LOCK = "011754c3b267687bb0dc510b09ce3c6221dd488c22df7059abe90c4fe79c19bf"
FILES = {
    "locked_protocol": HERE / "PROTOCOL.md",
    "ledger": TARGET / "data/source/daily_catalog.csv",
    "catalogue": TARGET / "data/source/events_local.csv",
    "pilot_config": TARGET / "config/spatial_pilot.json",
    "main_cohort": TARGET / "results/new6_spatial_pilot_v1/cohort.csv",
    "v1_weights": OLD / "weights.json",
    "v1_protocol": OLD / "protocol.json",
    "v1_predictions": OLD / "daily_predictions.csv",
    "v2_availability": ROOT / "component_transfer_v2/independent_availability.json",
    "v1_catalog_code": ROOT / "cd_transfer/catalog.py",
    "v1_replay_code": ROOT / "cd_transfer/run.py",
}


def by_day(rows):
    lookup = {date.fromisoformat(r["date"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate ledger date")
    return lookup


def dates_between(start, end):
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def history_dates(day):
    return [day - timedelta(days=i) for i in range(9, 0, -1)]


def reconstruct_counts(ledger, pilot):
    x, y, z = pilot["grid"]["bounds_xyz_m"]
    events = tabulate_events(FILES["catalogue"], "1208", (*x, *y), z)
    assert set(events) <= set(ledger)
    totals = np.zeros(4, dtype=int)
    known = {}
    for day, r in ledger.items():
        ab, cd = events[day]
        bands = np.bincount([event[2] for event in (*ab, *cd)], minlength=4)
        totals += bands
        if len(ab) + len(cd) != int(r["n_catalog"]):
            raise ValueError(f"Catalogue total mismatch on {day}")
        status = r["catalog_status"]
        if status == "report_confirmed_zero":
            if bands.any() or r["sos_report_events"] != "0" or int(r["sos_full_day_report_count"]) < 1:
                raise ValueError(f"Unverifiable known zero on {day}")
        if status in ("report_confirmed_zero", "catalog_has_records") and r["n_cd"]:
            if list(bands) != [int(r[f"n_{key}"]) for key in "abcd"] or len(cd) != int(r["n_cd"]):
                raise ValueError(f"Catalogued energy bands disagree on {day}")
            known[day] = (len(ab), len(cd))
    assert totals.tolist() == pilot["grid"]["expected_catalog_abcd"]
    return known, totals.tolist()


def align_cohorts(ledger, known):
    frozen = by_day([r for r in read_csv(FILES["main_cohort"]) if r["split"] == "evaluation"])
    main = sorted(frozen)
    stress = dates_between(START, END)
    assert len(main) == 120 and set(dates_between(MAIN_FIRST, MAIN_LAST)) - set(main) == {
        date(2023, 4, 25), date(2023, 4, 26)
    }
    inputs = {}
    for day in (*main, *stress):
        r = ledger[day]
        history = history_dates(day)
        is_main = day in frozen
        if day not in known or not all(d in known for d in history) or not all(
            advance_1208(ledger[d]) for d in history[1:-1]
        ):
            raise ValueError(f"Fixed date or its required history is ineligible: {day}")
        ab, cd = known[day]
        expected = int(frozen[day]["n_cd"]) if is_main else 0
        if not (int(r["sos_full_day_report_count"]) > 0 and r["sos_matches_cd"] == "True" and
                r["sos_report_source"] and cd == expected == int(r["sos_report_cd_events"])):
            raise ValueError(f"Fixed target and full-day SOS evidence disagree on {day}")
        total_agrees = r["sos_report_events"] != "" and int(r["sos_report_events"]) == ab + cd
        inputs[day] = {
            "scope": "historical_main" if is_main else "zero_stress",
            "date": day.isoformat(), "n_ab": ab, "n_cd": cd,
            "report_count": int(r["sos_full_day_report_count"]),
            "sos_cd_count": int(r["sos_report_cd_events"]), "sos_total_count": r["sos_report_events"],
            "sos_and_catalogue_total_match": total_agrees,
            "report_status": r["sos_report_status"], "sos_report_source": r["sos_report_source"],
            "catalogue_status": r["catalog_status"], "daily_advance_direct_m": r["direct_report_daily_advance_m"],
            "cumulative_advance_direct_m": r["direct_report_cumulative_m"],
            **{f"lag{lag}_date": d.isoformat() for lag, d in zip(range(9, 0, -1), history, strict=True)},
            **{f"lag{lag}_status": ledger[d]["catalog_status"]
               for lag, d in zip(range(9, 0, -1), history, strict=True)},
            **{f"lag{lag}_ab": n[0] for lag, n in zip(range(9, 0, -1), map(known.get, history), strict=True)},
            **{f"lag{lag}_cd": n[1] for lag, n in zip(range(9, 0, -1), map(known.get, history), strict=True)},
            "history9_unfloored_cd_mean": fmean(known[d][1] for d in history),
        }
    assert len(stress) == 57
    assert {d for d in stress if not inputs[d]["sos_and_catalogue_total_match"]} == {date(2023, 9, 18)}
    assert sum(inputs[d]["n_cd"] for d in main) == 105 and sum(inputs[d]["n_cd"] > 0 for d in main) == 65
    return main, stress, inputs


def replay_poisson_and_history(main, dates, counts, inputs, old):
    features = [
        "bias", "log1p_AB_D1", "log1p_CD_D1", "log1p_AB_mean_D2_D3", "log1p_CD_mean_D2_D3",
        "log1p_AB_mean_D4_D9", "log1p_CD_mean_D4_D9",
    ]
    assert old["features"] == features and old["model"]["history_mean_floor"] == FLOOR
    assert date.fromisoformat(old["splits"]["train_end"]) < MAIN_FIRST
    w = read_json(FILES["v1_weights"])["source_models"]["6306"]["count_beta"]
    beta = np.asarray(w, dtype=float)
    if beta.shape != (len(features),) or not np.isfinite(beta).all():
        raise ValueError("Archived source Poisson coefficients unavailable")
    arms = {"poisson_6306_frozen": {}, "history9_floor_005": {}}
    for day in dates:
        newest_first = np.array([counts[d] for d in reversed(history_dates(day))], dtype=float)
        means = np.concatenate([newest_first[a:b].mean(axis=0) for a, b in ((0, 1), (1, 3), (3, 9))])
        x = np.r_[1.0, np.log1p(means)]
        arms["poisson_6306_frozen"][day.isoformat()] = {"mu": float(np.exp(x @ beta))}
        arms["history9_floor_005"][day.isoformat()] = {"mu": max(inputs[day]["history9_unfloored_cd_mean"], FLOOR)}
    archived = [r for r in read_csv(FILES["v1_predictions"]) if r["face"] == "1208"]
    parity = {}
    for name, label in (("poisson_6306_frozen", "frozen_xy"), ("history9_floor_005", "history9")):
        original = by_day([r for r in archived if r["model"] == label])
        assert set(original) == set(main)
        assert all(int(original[d]["n_cd"]) == inputs[d]["n_cd"] for d in main)
        error = max(abs(float(original[d]["mu"]) - arms[name][d.isoformat()]["mu"]) for d in main)
        if error > 1e-12:
            raise ValueError(f"{name} archive replay differs: {error:g}")
        parity[name] = {"days": len(main), "max_abs_rate_diff": error}
    return arms, {"status": "passed", "features": features, "source_6306_beta": w, "history_floor": FLOOR,
                  "main_period_archive_parity": parity}


def score(dates, inputs, arms):
    daily = []
    for day in dates:
        row = inputs[day]
        cd = row["n_cd"]
        for arm, predictions in arms.items():
            pred = predictions[day.isoformat()]
            mu = float(pred["mu"])
            if not (math.isfinite(mu) and mu > 0):
                raise ValueError(f"Invalid rate in {arm} on {day}")
            p = -math.expm1(-mu)
            daily.append({
                "scope": row["scope"], "date": day.isoformat(), "arm": arm, "n_cd": cd,
                "sos_and_catalogue_total_match": row["sos_and_catalogue_total_match"],
                "mu": mu, "prob_any": p, "poisson_nll": mu - cd * math.log(mu) + math.lgamma(cd + 1),
                "brier_any": (p - int(cd > 0)) ** 2,
                **{f"seed{seed}_mu": pred.get(f"seed{seed}_mu", "") for seed in (42, 43, 44)},
            })
    return daily


def summarize(daily, arms):
    scopes = (
        ("zero_stress_57", "zero_stress", False, 57),
        ("zero_stress_double_reconciled_56", "zero_stress", True, 56),
        ("historical_main_120", "historical_main", False, 120),
    )
    summaries = []
    for sample, scope, strict, size in scopes:
        for arm in arms:
            rows = [r for r in daily if r["scope"] == scope and r["arm"] == arm
                    and (not strict or r["sos_and_catalogue_total_match"])]
            assert len(rows) == size
            positive = [r["prob_any"] for r in rows if r["n_cd"] > 0]
            zero_days = [r["prob_any"] for r in rows if r["n_cd"] == 0]
            nll = fmean(r["poisson_nll"] for r in rows)
            cumulative = math.fsum(r["mu"] for r in rows)
            if scope == "zero_stress":
                assert not positive and math.isclose(nll, cumulative / size, rel_tol=1e-13)
            summaries.append({
                "sample": sample, "arm": arm, "days": size, "observed_cd": sum(r["n_cd"] for r in rows),
                "observed_positive_days": len(positive), "poisson_nll_per_day": nll,
                "brier_any_per_day": fmean(r["brier_any"] for r in rows), "cumulative_predicted_count": cumulative,
                "mean_probability_positive_day": fmean(positive) if positive else "",
                "mean_probability_zero_day": fmean(zero_days) if zero_days else "",
            })
    return summaries


def contrasts(summaries):
    base = {r["sample"]: r for r in summaries if r["arm"] == "history9_floor_005"}
    fields = ("poisson_nll_per_day", "brier_any_per_day", "cumulative_predicted_count")
    return [
        {"sample": r["sample"], "arm": r["arm"], "reference": "history9_floor_005", "days": r["days"],
         **{f"{k}_delta": r[k] - base[r["sample"]][k] for k in fields}}
        for r in summaries if r["sample"].startswith("zero_stress") and r["arm"] != "history9_floor_005"
    ]


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    if sha256(FILES["locked_protocol"]) != LOCK:
        raise ValueError("Pre-score protocol hash does not match")
    hashes = {key: sha256(file) for key, file in FILES.items()}
    old = read_json(FILES["v1_protocol"])
    assert hashes["v1_catalog_code"] == old["code_sha256"]["catalog.py"]
    assert hashes["v1_replay_code"] == old["code_sha256"]["run.py"]
    assert hashes["main_cohort"] == old["sources_sha256"][str(FILES["main_cohort"])]
    pilot = read_json(FILES["pilot_config"])
    assert pilot["sources"]["daily_catalog.csv"] == hashes["ledger"] and pilot["sources"]["events_local.csv"] == hashes["catalogue"]
    earlier = read_json(FILES["v2_availability"])["1208"]
    assert earlier["confirmed_date_first"] == START.isoformat() and earlier["confirmed_date_last"] == END.isoformat()
    ledger = by_day(read_csv(FILES["ledger"]))
    counts, band_totals = reconstruct_counts(ledger, pilot)
    main_dates, stress, inputs = align_cohorts(ledger, counts)
    dates = [*main_dates, *stress]
    arms, poisson_audit = replay_poisson_and_history(main_dates, dates, counts, inputs, old)
    h0, h0_audit = replay_h0(dates, counts)
    assert not set(h0) - {"h0_1208_frozen", "h0_6306_frozen"}
    assert all(set(preds) == {d.isoformat() for d in dates} for preds in h0.values())
    arms.update(h0)
    daily = score(dates, inputs, arms)
    summary = summarize(daily, arms)
    audit = {
        "scope": "Known-zero historical pressure test; CPU only; model and time rules fixed before scoring.",
        "protocol_sha256": LOCK, "code_sha256": {p.name: sha256(p) for p in sorted(HERE.glob("*.py"))},
        "runtime": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs_sha256": {key: {"path": str(FILES[key]), "sha256": value} for key, value in hashes.items()},
        "calendar_timezone": "Asia/Shanghai", "catalogue_abcd": band_totals,
        "dates": {"zero_stress": [str(START), str(END)], "historical_main": [str(MAIN_FIRST), str(MAIN_LAST)],
                  "excluded_from_double_agreement": [str(d) for d in stress if not inputs[d]["sos_and_catalogue_total_match"]],
                  "input_lags_days": list(range(9, 0, -1))},
        "model_arms_executed": list(arms), "archived_poisson_and_history_replay": poisson_audit,
        "frozen_h0": h0_audit, "optimizer_updates": 0, "selection_on_zero_period": 0,
    }
    assert hashes == {key: sha256(file) for key, file in FILES.items()}
    OUT.mkdir(exist_ok=True)
    write_csv("daily_inputs.csv", list(inputs.values()))
    write_csv("daily_predictions.csv", daily)
    write_csv("summary.csv", summary)
    write_csv("versus_history9.csv", contrasts(summary))
    (OUT / "input_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Replayed {len(arms)} arms across 57/56 report-confirmed zero days and 120 historical main dates.")


if __name__ == "__main__":
    main()
