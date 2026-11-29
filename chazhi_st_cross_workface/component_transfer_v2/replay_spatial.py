"""CPU-only replay of the locked spatial contrasts on archived event scores."""

import csv
import hashlib
import json
from collections import Counter
from datetime import date
from math import log
from pathlib import Path

import numpy as np


VERSION = Path(__file__).resolve().parent
ROOT = VERSION.parent
N_RESULTS = ROOT / "existing_6306_xy"
KDE_RESULTS = ROOT / "cd_transfer" / "results"
TARGET = ROOT.parent / "chazhi_1208_new6"
OUT = VERSION / "spatial"
EVAL_START, EVAL_END = date(2023, 4, 1), date(2023, 7, 31)
BLOCK_DAYS, RESAMPLES, SEED = 14, 4000, 20261121
LOCK_SHA256 = "2c3ea54655c5eebce71c0814fab120362082684a23072b20547a5b62dd5720ac"
METRICS = ("mass_nll", "hit_5_pct", "hit_10_pct")

PATHS = {
    "v2_protocol": VERSION / "PROTOCOL.md",
    "v1_frozen_n": N_RESULTS / "event_metrics.csv",
    "v1_frozen_n_protocol": N_RESULTS / "protocol.json",
    "v1_calibrated_n": N_RESULTS / "temperature_calibration/event_metrics.csv",
    "v1_calibrated_n_protocol": N_RESULTS / "temperature_calibration/protocol.json",
    "v1_local_n": N_RESULTS / "local_retrain/event_metrics.csv",
    "v1_local_n_protocol": N_RESULTS / "local_retrain/protocol.json",
    "v1_kde_scores": KDE_RESULTS / "event_metrics.csv",
    "v1_kde_protocol": KDE_RESULTS / "protocol.json",
    "v1_kde_days": KDE_RESULTS / "cohort.csv",
    "v1_kde_weights": KDE_RESULTS / "weights.json",
    "1208_reports_and_catalog_daily": TARGET / "data/source/daily_catalog.csv",
    "1208_events": TARGET / "data/source/events_local.csv",
    "1208_pilot_cohort": TARGET / "results/new6_spatial_pilot_v1/cohort.csv",
    "1208_pilot_config": TARGET / "config/spatial_pilot.json",
}

XY_FILE_ARMS = {
    "n_frozen": ("v1_frozen_n", "6306_N_frozen_ensemble"),
    "n_calibrated": ("v1_calibrated_n", "6306_N_frozen_temperature_calibrated"),
    "n_local": ("v1_local_n", "1208_N_retrained_ensemble"),
}
KDE_MAP = {
    "history9": "history_kde",
    "frozen_relative": "source_relative",
    "frozen_xy": "source_xy",
    "frozen_weights_local_prior": "fixed_weights_local_relative",
}
N_ARMS = (*XY_FILE_ARMS, "history_kde")
RELATIVE_ARMS = ("source_relative", "source_xy", "fixed_weights_local_relative", "history_kde")
N_CONTRASTS = (
    ("n_calibrated", "n_frozen"), ("n_calibrated", "n_local"), ("n_calibrated", "history_kde"),
    ("n_frozen", "n_local"), ("n_frozen", "history_kde"), ("n_local", "history_kde"),
)
PRIOR_CONTRASTS = (
    ("source_relative", "source_xy"), ("source_relative", "fixed_weights_local_relative"),
    ("source_relative", "history_kde"),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(filename, rows):
    with (OUT / filename).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def unique_by(rows, key):
    index = {}
    for row in rows:
        value = key(row)
        if value in index:
            raise ValueError(f"Duplicate key {value}")
        index[value] = row
    return index


def calendar_and_keys(calibration):
    daily = unique_by(read_csv(PATHS["1208_reports_and_catalog_daily"]), lambda r: r["date"])
    cohort = unique_by(read_csv(PATHS["1208_pilot_cohort"]), lambda r: r["date"])
    fronts = unique_by(
        [r for r in read_csv(PATHS["v1_kde_days"]) if r["face"] == "1208"], lambda r: r["date"]
    )
    dates = sorted(day for day, row in cohort.items() if row["split"] == "evaluation")
    assert len(dates) == 120 and dates[0] == str(EVAL_START) and dates[-1] == str(EVAL_END)
    assert {d for d in cohort if str(EVAL_START) <= d <= str(EVAL_END)} == set(dates)
    validation = sorted(day for day, row in cohort.items() if row["split"] == "validation")
    fit_dates = validation[:14]
    assert calibration["fit_days"] == fit_dates and fit_dates[-1] < dates[0]
    assert calibration["fit_events"] == sum(int(cohort[d]["n_cd"]) for d in fit_dates) == 30
    assert calibration["model_weight_updates"] == 0 and calibration["parameters_fit"] == 1
    assert calibration["rank_metrics_unchanged"] and float(calibration["temperature"]) > 0
    assert np.isclose(1 / float(calibration["temperature"]), float(calibration["inverse_temperature"]))
    calendar = []
    for day in dates:
        report = daily[day]
        n = int(cohort[day]["n_cd"])
        assert report["sos_matches_cd"] == "True" and report["sos_report_source"]
        assert int(report["sos_full_day_report_count"]) > 0
        assert n == int(report["n_cd"]) == int(report["sos_report_cd_events"])
        assert fronts[day]["used"] == "True" and int(fronts[day]["cd_events"]) == n
        total_ok = bool(report["sos_report_events"]) and int(report["sos_report_events"]) == int(report["n_catalog"])
        calendar.append({
            "date": day, "cd_events": n, "report_cd_confirmed": True, "report_total_confirmed": total_ok,
            "front_dminus2_available": fronts[day]["front_dminus2_usable"] == "True",
            "report": report["sos_report_source"], "report_status": report["sos_report_status"],
        })
    date_set = set(dates)
    events = unique_by([
        r for r in read_csv(PATHS["1208_events"]) if r["timestamp"][:10] in date_set and float(r["energy_j"]) >= 10000
    ], lambda r: (r["timestamp"][:10], r["event_id"]))
    observed = Counter(day for day, _ in events)
    assert len(events) == 105 and sum(c["cd_events"] > 0 for c in calendar) == 65
    assert all(observed[c["date"]] == c["cd_events"] for c in calendar)
    assert all(r["energy_band"] == "2" for r in events.values())
    return calendar, sorted(events)


def load_scores(keys):
    archived = {}
    for arm, (path_name, label) in XY_FILE_ARMS.items():
        rows = [
            r for r in read_csv(PATHS[path_name]) if r["arm"] == label and r["split"] == "evaluation"
        ]
        lookup = unique_by(rows, lambda r: (r["date"], r["event_id"]))
        assert sorted(lookup) == keys, (arm, "Event key mismatch")
        assert all(r["seed"] == "ensemble" for r in rows)
        assert all(r[hit] in ("True", "False") for r in rows for hit in ("hit_5", "hit_10"))
        archived[arm] = np.array([
            (float(lookup[k]["density_nll"]) - log(25), lookup[k]["hit_5"] == "True", lookup[k]["hit_10"] == "True")
            for k in keys
        ])
    kde = [r for r in read_csv(PATHS["v1_kde_scores"]) if r["face"] == "1208"]
    for source_name, arm in KDE_MAP.items():
        lookup = unique_by([r for r in kde if r["model"] == source_name], lambda r: (r["date"], r["event_id"]))
        assert sorted(lookup) == keys, (arm, "Event key mismatch")
        archived[arm] = np.array([
            (float(lookup[k]["xy_nll"]), int(lookup[k]["hit_5%"]), int(lookup[k]["hit_10%"])) for k in keys
        ])
    assert all(np.isfinite(values).all() and np.isin(values[:, 1:], [0, 1]).all() for values in archived.values())
    assert np.array_equal(archived["n_frozen"][:, 1:], archived["n_calibrated"][:, 1:])
    return archived


def paired_interval(dates, diff):
    day_block = [(date.fromisoformat(d) - EVAL_START).days // BLOCK_DAYS for d in dates]
    _, block = np.unique(day_block, return_inverse=True)
    group_count = np.bincount(block)
    grouped_diff = np.bincount(block, weights=diff)
    n_blocks = len(group_count)
    draw = np.random.default_rng(SEED).integers(n_blocks, size=(RESAMPLES, n_blocks))
    resampled = grouped_diff[draw].sum(axis=1) / group_count[draw].sum(axis=1)
    return (*np.quantile(resampled, [0.025, 0.975]), n_blocks)


def summarize_scope(family, sample, days, keys, scores, arms, contrasts):
    allowed = {d["date"] for d in days}
    mask = np.array([d in allowed for d, _ in keys])
    dates = np.asarray([d for d, _ in keys])[mask]
    assert len(dates) == sum(d["cd_events"] for d in days)
    month_labels = np.array([d[:7] for d in dates])
    by_month = {m: month_labels == m for m in sorted({d["date"][:7] for d in days})}
    base = {"family": family, "sample": sample}
    units = {"days": len(days), "event_days": len(set(dates)), "events": len(dates)}
    summary = [
        {**base, "arm": arm, **units, **dict(zip(METRICS, scores[arm][mask].mean(axis=0), strict=True)),
         "hit_5_n": int(scores[arm][mask, 1].sum()), "hit_10_n": int(scores[arm][mask, 2].sum())}
        for arm in arms
    ]
    paired, monthly = [], []
    for a, b in contrasts:
        for index, metric in enumerate(METRICS):
            diff = scores[a][mask, index] - scores[b][mask, index]
            lo, hi, n_blocks = paired_interval(dates, diff)
            without = [diff[~m].mean() for m in by_month.values() if (~m).any()]
            desc = {**base, "arm_a": a, "arm_b": b, "metric": metric}
            paired.append({
                **desc, **units, "delta_a_minus_b": diff.mean(), "block95_lo": lo, "block95_hi": hi,
                "blocks_with_events": n_blocks, "leave_one_month_min": min(without), "leave_one_month_max": max(without),
            })
            monthly.extend({
                **desc, "month": m, "events_in_month": int(flag.sum()),
                "delta_in_month": diff[flag].mean() if flag.any() else "",
                "events_without_month": int((~flag).sum()),
                "delta_without_month": diff[~flag].mean() if (~flag).any() else "",
            } for m, flag in by_month.items())
    return summary, paired, monthly


def check_archives(signatures, temp):
    archive_pilot = read_json(PATHS["1208_pilot_config"])
    np_file = read_json(PATHS["v1_frozen_n_protocol"])
    local = read_json(PATHS["v1_local_n_protocol"])
    kde = read_json(PATHS["v1_kde_protocol"])
    assert signatures["v1_frozen_n"] == temp["frozen_results_sha256"] == local["frozen_event_metrics_sha256"]
    assert signatures["v1_local_n"] == temp["local_results_sha256"]
    assert signatures["1208_pilot_config"] == np_file["target_cohort"]["config_sha256"]
    assert signatures["1208_events"] == archive_pilot["sources"]["events_local.csv"]
    assert signatures["1208_reports_and_catalog_daily"] == archive_pilot["sources"]["daily_catalog.csv"]
    assert np_file["cell_m"] == kde["model"]["cell_m"] == 5 and kde["model"]["history_sigma_m"] == 40
    assert np_file["budget_area_m2"] == {"0.05": 129050.0, "0.1": 258125.0}
    assert all(sha256(Path(p)) == h for p, h in temp["model_sha256"].items())
    models = read_json(PATHS["v1_kde_weights"])["source_models"]
    return {
        "kde_relative_weights_fixed_for_source_prior_and_local_prior_swap": models["6306"]["relative_weights"],
        "kde_base_weights_for_pure_source_history": models["6306"]["xy_weights"],
        "frozen_checkpoints_sha256_verified": temp["model_sha256"],
    }


def main():
    if sha256(PATHS["v2_protocol"]) != LOCK_SHA256:
        raise ValueError("The pre-score protocol does not match the locked hash")
    hashes = {name: sha256(path) for name, path in PATHS.items()}
    temp = read_json(PATHS["v1_calibrated_n_protocol"])
    archive_check = check_archives(hashes, temp)
    calendar, keys = calendar_and_keys(temp)
    scores = load_scores(keys)
    strict = [d for d in calendar if d["report_total_confirmed"]]
    prior_usable = [d for d in strict if d["front_dminus2_available"]]
    scopes = (
        ("temperature", "cd_report", calendar, N_ARMS, N_CONTRASTS),
        ("temperature", "total_and_cd_report", strict, N_ARMS, N_CONTRASTS),
        ("relative_prior", "cd_report", calendar, RELATIVE_ARMS, PRIOR_CONTRASTS),
        ("relative_prior", "total_and_cd_report_and_front", prior_usable, RELATIVE_ARMS, PRIOR_CONTRASTS),
    )
    pairs, summary, stability = [], [], []
    for scope in scopes:
        s, p, m = summarize_scope(*scope[:3], keys, scores, *scope[3:])
        pairs.extend(p)
        summary.extend(s)
        stability.extend(m)
    audit = {
        "execution": "CPU, no refit, no model inference, no evaluation-phase selection",
        "datasets": {k: {"path": str(PATHS[k]), "sha256": v} for k, v in hashes.items()},
        "script_sha256": sha256(Path(__file__)),
        "temperature": {"value": temp["temperature"], "fit_dates": temp["fit_days"], "fit_events": temp["fit_events"],
                        "num_model_weight_updates": temp["model_weight_updates"], "rank_hit_event_parity": True},
        "archived_sources": archive_check,
        "area_budgets_m2": {"5_percent": 129050, "10_percent": 258125},
        "risk": "Historical 1208 evaluation previously visible; 105 C-level events; no performance claim for D or 3D",
    }
    assert hashes == {name: sha256(path) for name, path in PATHS.items()}
    OUT.mkdir(exist_ok=True)
    write_csv("cohort.csv", calendar)
    write_csv("event_scores.csv", [
        {"date": d, "event_id": key, "arm": arm, **dict(zip(METRICS, scores[arm][i], strict=True))}
        for i, (d, key) in enumerate(keys) for arm in scores
    ])
    write_csv("summary.csv", summary)
    write_csv("paired.csv", pairs)
    write_csv("monthly_stability.csv", stability)
    (OUT / "input_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {len(calendar)} report days and paired {len(keys)} events across {len(scores)} archived arms.")
    print(f"Exact total-and-C+D agreement on {len(strict)} days, of which {len(prior_usable)} also have positions.")


if __name__ == "__main__":
    main()
