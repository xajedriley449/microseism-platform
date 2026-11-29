"""Replay the original 1208 H0 on 1208 and transfer its frozen checkpoints to 6306."""

import csv
from collections import defaultdict
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[1] / "chazhi_1208_new6"
TARGET = OUT.parents[1] / "chazhi_6306_new6"
SOURCE_RESULT = SOURCE / "results/new6_count_heads_v1"
SOURCE_COHORT = SOURCE / "results/new6_spatial_pilot_v1/cohort.csv"
SOURCE_CATALOG = SOURCE / "data/source/events_local.csv"
SOURCE_LEDGER = SOURCE / "data/source/daily_catalog.csv"
TARGET_CATALOG = TARGET / "data/source/events_local.csv"
TARGET_DOMAIN = TARGET / "config/domain.json"
TARGET_EVENT_KEYS = TARGET / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
FIRST, LAST = date(2023, 4, 1), date(2023, 7, 31)
KNOWN_1208 = {"catalog_has_records", "report_confirmed_zero"}

sys.path.insert(0, str(SOURCE / "scripts"))
from run_count_heads import ARMS, CountHead, EPSILON, SEEDS, read_csv, read_json, sha256
from run_factorized_count_baseline import full_count_nll
from run_spatial_pilot import write_csv, write_json


def prior_dates(day):
    return tuple(day - timedelta(days=lag) for lag in range(9, 0, -1))


def band(row):
    energy = float(row["energy_j"])
    result = sum(energy >= edge for edge in (1000, 10000, 100000))
    if result != int(row["energy_band"]) or not math.isfinite(energy) or energy < 0:
        raise ValueError(f"Invalid stored energy class for {row['event_id']}")
    return result


def count_bands(events):
    counts = defaultdict(lambda: np.zeros(4, dtype=np.int64))
    for row in events:
        timestamp = row["timestamp"]
        if not timestamp.endswith("+08:00"):
            raise ValueError(f"Expected Beijing time for {row['event_id']}")
        counts[date.fromisoformat(timestamp[:10])][band(row)] += 1
    return counts


def history_counts(day, observed):
    counts = np.array([observed.get(lag, (0, 0, 0, 0)) for lag in prior_dates(day)])
    return np.stack((counts[:, :2].sum(axis=1), counts[:, 2:].sum(axis=1)), axis=1)


def design(histories, manifest):
    columns = [f"log1p_{group}_D-{lag}" for lag in range(9, 0, -1) for group in ("AB", "CD")]
    width = ARMS["H0"]
    if width != len(columns) or columns != manifest["design_columns"][:width]:
        raise ValueError("The 1208 H0 history slots do not match the feature manifest")
    mean = np.asarray(manifest["mean"][:width])
    std = np.asarray(manifest["std"][:width])
    if np.any(std <= 0) or any(manifest["constant"][:width]):
        raise ValueError("Expected nonconstant 1208 H0 features")
    raw = np.log1p(np.asarray(histories, dtype=np.float64).reshape(-1, width))
    inputs = np.zeros((len(raw), len(manifest["design_columns"])), dtype=np.float32)
    inputs[:, :width] = (raw - mean) / std
    return torch.from_numpy(inputs), raw


def input_in_domain(row, domain):
    coordinates = {"x": "local_x_m", "y": "local_y_m", "z": "z_m"}
    return all(domain[f"{axis}_min_m"] <= float(row[key]) <= domain[f"{axis}_max_m"]
               for axis, key in coordinates.items())


def fit_free_inference(protocol_sha256, source_inputs, target_inputs):
    mu_1208, mu_6306, provenance = {}, {}, {}
    for seed in SEEDS:
        checkpoint = SOURCE_RESULT / "training/checkpoints" / f"H0_seed{seed}_best.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (saved["method"], saved["seed"], saved["protocol_sha256"]) != ("H0", seed, protocol_sha256):
            raise ValueError(f"The checkpoint and source feature manifest differ for seed {seed}")
        with torch.random.fork_rng(devices=[]):
            model = CountHead(1.0)
        model.load_state_dict(saved["model"], strict=True)
        model.eval().requires_grad_(False)
        with torch.inference_mode():
            mu_1208[seed] = model(source_inputs).numpy().astype(np.float64)
            mu_6306[seed] = model(target_inputs).numpy().astype(np.float64)
        provenance[str(seed)] = {
            "path": str(checkpoint),
            "file_sha256": sha256(checkpoint),
            "selected_epoch": saved["epoch"],
            "original_validation_nll": saved["validation_poisson_nll"],
        }
    return mu_1208, mu_6306, provenance


def summarize(name, rows, method, prediction):
    n = np.asarray([row["n_cd"] for row in rows])
    estimates = np.asarray([row[prediction] for row in rows])
    history = np.asarray([row["history9_mu"] for row in rows])
    nll = np.array([full_count_nll(mu, actual) for mu, actual in zip(estimates, n, strict=True)])
    reference = np.array([full_count_nll(mu, actual) for mu, actual in zip(history, n, strict=True)])
    return {
        "cohort": name, "method": method, "days": len(n), "cd_events": int(n.sum()),
        "d_events": sum(row["n_d"] for row in rows), "days_positive": int(np.count_nonzero(n)),
        "days_with_unknown_history": sum(bool(row["blank_catalog_history_days"]) for row in rows),
        "observed_mean": float(n.mean()), "predicted_mean": float(estimates.mean()),
        "poisson_nll": float(nll.mean()), "delta_nll_vs_history9": float((nll - reference).mean()),
        "mae": float(np.abs(estimates - n).mean()), "rmse": float(np.sqrt(np.square(estimates - n).mean())),
    }


def evaluation_cohorts(daily):
    return {
        "apr_jul_all": daily,
        "apr_jul_strict_history": [row for row in daily if not row["blank_catalog_history_days"]],
        "matched_1208_dates": [row for row in daily if row["in_1208_evaluation_cohort"]],
        "matched_1208_dates_strict_history": [row for row in daily if row["in_1208_evaluation_cohort"]
                                             and not row["blank_catalog_history_days"]],
    }


def run():
    torch.set_num_threads(1)
    manifest_path = SOURCE_RESULT / "feature_manifest.json"
    manifest = read_json(manifest_path)
    original_protocol_path = SOURCE_RESULT / "protocol.json"
    original_protocol = read_json(original_protocol_path)
    protocol_sha256 = original_protocol.pop("sha256")
    content = json.dumps(original_protocol, sort_keys=True, ensure_ascii=False).encode()
    if hashlib.sha256(content).hexdigest() != protocol_sha256:
        raise ValueError("The original 1208 training protocol signature is invalid")
    if sha256(SOURCE_CATALOG) != original_protocol["source_sha256"]["data/source/events_local.csv"]:
        raise ValueError("1208 catalogue differs from the catalogue used to fit H0")
    if sha256(SOURCE_LEDGER) != manifest["ledger_sha256"]:
        raise ValueError("1208 status ledger differs from the ledger used to fit H0")
    if sha256(SOURCE_COHORT) != original_protocol["source_sha256"]["results/new6_spatial_pilot_v1/cohort.csv"]:
        raise ValueError("1208 date list differs from the cohort used to fit H0")
    source_counts = count_bands(read_csv(SOURCE_CATALOG))
    source_known = {date.fromisoformat(row["date"]) for row in read_csv(SOURCE_LEDGER)
                    if row["catalog_status"] in KNOWN_1208}
    cohort = read_csv(SOURCE_COHORT)
    source_days = [date.fromisoformat(row["date"]) for row in cohort]
    if any(day not in source_known or not set(prior_dates(day)) <= source_known for day in source_days):
        raise ValueError("Unknown 1208 catalogue day in the source replay cohort")
    for day, row in zip(source_days, cohort, strict=True):
        if source_counts[day][2:].sum() != int(row["n_cd"]):
            raise ValueError(f"1208 count differs from the source cohort on {day}")
    source_inputs, raw = design([history_counts(day, source_counts) for day in source_days], manifest)
    train = raw[[row["split"] == "train" for row in cohort]]
    if len(train) != manifest["normalization_fit_days"]:
        raise ValueError("1208 scaler source training denominator differs")
    np.testing.assert_allclose(train.mean(axis=0), manifest["mean"][:ARMS["H0"]], rtol=0, atol=1e-14)
    np.testing.assert_allclose(train.std(axis=0), manifest["std"][:ARMS["H0"]], rtol=0, atol=1e-14)

    target_events = read_csv(TARGET_CATALOG)
    domain = read_json(TARGET_DOMAIN)
    target_calendar_records = {date.fromisoformat(row["timestamp"][:10]) for row in target_events}
    domain_events = [row for row in target_events if input_in_domain(row, domain)]
    target_counts = count_bands(domain_events)
    target_days = [FIRST + timedelta(days=i) for i in range((LAST - FIRST).days + 1)]
    expected_keys = {row["event_id"] for row in read_csv(TARGET_EVENT_KEYS)
                     if FIRST.isoformat() <= row["date"] <= LAST.isoformat()}
    target_ids = {row["event_id"] for row in domain_events if (
        FIRST.isoformat() <= row["timestamp"][:10] <= LAST.isoformat() and band(row) >= 2
    )}
    if target_ids != expected_keys:
        raise ValueError("Canonical 6306 target events differ from its scored event list")
    histories = [history_counts(day, target_counts) for day in target_days]
    target_inputs, _ = design(histories, manifest)
    source_mu, target_mu, checkpoints = fit_free_inference(protocol_sha256, source_inputs, target_inputs)

    reference_path = SOURCE_RESULT / "daily_predictions.csv"
    reference = {(row["date"], int(row["seed"])): float(row["mu"]) for row in read_csv(reference_path)
                 if row["method"] == "H0"}
    replay_rows = []
    for i, row in enumerate(cohort):
        if row["split"] not in ("validation", "evaluation"):
            continue
        for seed in SEEDS:
            day = row["date"]
            mu = float(source_mu[seed][i])
            saved = reference[(day, seed)]
            replay_rows.append({"date": day, "split": row["split"], "seed": seed, "n_cd": row["n_cd"],
                                "saved_mu": saved, "replayed_mu": mu, "abs_diff": abs(mu - saved)})
    max_error = max(row["abs_diff"] for row in replay_rows)
    if len(replay_rows) != len(reference) or max_error > 1e-6:
        raise ValueError(f"Original 1208 scores failed replay: {len(replay_rows)}, worst difference {max_error}")

    source_eval = {date.fromisoformat(row["date"]) for row in cohort if row["split"] == "evaluation"}
    daily = []
    for i, day in enumerate(target_days):
        missing = [lag.isoformat() for lag in prior_dates(day) if lag not in target_calendar_records]
        observed = target_counts[day]
        predictions = {f"h0_mu_seed{seed}": float(target_mu[seed][i]) for seed in SEEDS}
        ensemble = math.fsum(predictions.values()) / len(predictions)
        history = float(histories[i][:, 1].mean() + EPSILON)
        n = int(observed[2:].sum())
        daily.append({
            "date": day.isoformat(), "n_ab": int(observed[:2].sum()), "n_cd": n, "n_d": int(observed[3]),
            "catalog_has_records": day in target_calendar_records, "blank_catalog_history_days": "|".join(missing),
            "in_1208_evaluation_cohort": day in source_eval,
            "history9_mu": history, **predictions, "h0_mu_ensemble": ensemble,
            "history9_poisson_nll": full_count_nll(history, n), "h0_ensemble_poisson_nll": full_count_nll(ensemble, n),
        })
    if not all(row["catalog_has_records"] for row in daily):
        raise ValueError("6306 target has unverified zero days requiring a new scope decision")

    cohorts = evaluation_cohorts(daily)
    methods = {"history9": "history9_mu", **{f"H0_seed{seed}": f"h0_mu_seed{seed}" for seed in SEEDS},
               "H0_mean_mu_ensemble": "h0_mu_ensemble"}
    metrics = [summarize(name, rows, method, column) for name, rows in cohorts.items()
               for method, column in methods.items()]
    monthly = []
    for name, rows in cohorts.items():
        by_month = defaultdict(list)
        for row in rows:
            by_month[row["date"][:7]].append(row)
        for month, month_rows in by_month.items():
            metric = summarize(name, month_rows, "H0_mean_mu_ensemble", "h0_mu_ensemble")
            monthly.append({"month": month, **metric})
    inputs = (SOURCE_CATALOG, SOURCE_LEDGER, SOURCE_COHORT, manifest_path, original_protocol_path, reference_path,
              TARGET_CATALOG, TARGET_DOMAIN, TARGET_EVENT_KEYS)
    protocol = {
        "transfer": "1208 source H0 to 6306, original three best checkpoints, no target weighting or fitting",
        "forecast_origin": "target date 00:00 Asia/Shanghai; target-face catalogue lags D-9 through D-1 assumed available",
        "source": {
            "train_calendar": ["2022-01-16", "2023-02-28"],
            "train_targets": len(train),
            "validation_calendar": ["2023-03-01", "2023-03-31"],
            "variant_selected": read_json(SOURCE_RESULT / "selection_count.json")["selected"],
            "original_training_protocol_sha256": protocol_sha256,
            "replay_scored_predictions": len(replay_rows),
            "replay_max_abs_difference": max_error,
            "checkpoints": checkpoints,
            "scaler_slots": manifest["design_columns"][:ARMS["H0"]],
            "scaler_mean": manifest["mean"][:ARMS["H0"]],
            "scaler_std": manifest["std"][:ARMS["H0"]],
            "inactive_slots_zeroed": manifest["design_columns"][ARMS["H0"]:],
        },
        "target": {
            "calendar": [FIRST.isoformat(), LAST.isoformat()],
            "domain": domain["domain_id"],
            "domain_selection": "apply XYZ limits explicitly, inclusive; ignore obsolete in_study_domain flag",
            "target_keys_agree_with_existing_canonical_keys": len(target_ids),
            "full_domain_events_all_dates": len(domain_events),
            "energy_classes": "AB energy < 10000 J; C 10000 <= energy < 100000 J; D >= 100000 J",
            "provisional_blank_rule": "full calendar fills blank historical catalogue days with zero, as sensitivity only",
            "strict_blank_rule": "include only dates with a nonempty full catalogue on every prior calendar lag",
            "blank_catalog_history_dates": sorted({lag for row in daily
                                                   for lag in row["blank_catalog_history_days"].split("|") if lag}),
            "target_catalogue_presence_is_not_proof_of_independent_monitoring_completeness": True,
        },
        "comparators": "history9 is past nine target-face CD counts divided by 9 plus 1e-6; ensemble averages rates then scores",
        "inputs_sha256": {str(path): sha256(path) for path in inputs},
        "script_sha256": sha256(Path(__file__)),
        "runtime": {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__, "device": "CPU"},
    }
    write_csv(OUT / "daily_6306.csv", daily)
    write_csv(OUT / "metrics_6306.csv", metrics)
    write_csv(OUT / "monthly_6306.csv", monthly)
    write_csv(OUT / "source_replay_1208.csv", replay_rows)
    write_json(OUT / "protocol.json", protocol)
    for metric in metrics:
        if metric["method"] in ("history9", "H0_mean_mu_ensemble"):
            print(metric["cohort"], metric["method"], metric["days"], metric["cd_events"],
                  f"NLL={metric['poisson_nll']:.8f}", f"delta={metric['delta_nll_vs_history9']:+.8f}")


if __name__ == "__main__":
    run()
