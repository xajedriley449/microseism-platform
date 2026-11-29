"""CPU-only audit and replay of the two preregistered H0 checkpoint archives."""

import hashlib
import importlib.util
import json
import math
import pickle
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "existing_1208_count"
LOCAL = ARCHIVE / "local_h0"
COMPATIBILITY = ROOT / "existing_6306_count/audit.json"
REFERENCE_1208 = ROOT.parent / "chazhi_1208_new6"
REFERENCE_6306 = ROOT.parent / "chazhi_6306_new6"
SEEDS = (42, 43, 44)
SLOTS = [f"log1p_{group}_D-{lag}" for lag in range(9, 0, -1) for group in ("AB", "CD")]
TOLERANCE = 1e-6
LEGACY_SHA256 = "c0eba6b252c365f52967380e6458c736daf01a7cccba9d128a69ee8b1b2d934d"
MODEL_CODE_SHA256 = "66e6ddb8837b4c1875283e7dd459645f5247735e5c14ead2df82677b78999106"
LOCAL_CHECKPOINT_SHA256 = {
    42: "aa05ed4fcd321880656142227c65d8ff4651d4165cf63146a62bcb8851d707ee",
    43: "b7c161d2a352120e0c00c6ad8a667495b8057033305aa6937838993ef47d350c",
    44: "50e5e3a52a9d9ca3f68eadf1717f1a43d3e65f90b9ad0b728652f668b532b9af",
}


class ArchiveBlocked(Exception):
    """The locked source archive cannot be replayed safely."""


def require(condition, detail):
    if not condition:
        raise ArchiveBlocked(detail)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def registered_protocol(reader, path):
    document = reader(path)
    body = {key: value for key, value in document.items() if key != "sha256"}
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    require(hashlib.sha256(encoded).hexdigest() == document["sha256"], f"Invalid protocol signature: {path}")
    return document


def load_legacy():
    legacy_path = ARCHIVE / "run_frozen_h0.py"
    model_path = REFERENCE_1208 / "scripts/run_count_heads.py"
    require(digest(legacy_path) == LEGACY_SHA256, f"Archived input or replay code changed: {legacy_path}")
    require(digest(model_path) == MODEL_CODE_SHA256, f"Archived model code changed: {model_path}")
    spec = importlib.util.spec_from_file_location("_v3_archive_h0_read_only", legacy_path)
    legacy = importlib.util.module_from_spec(spec)
    before = sys.path[:]
    try:
        spec.loader.exec_module(legacy)
    finally:
        sys.path[:] = before
    require(Path(sys.modules[legacy.CountHead.__module__].__file__).resolve() == model_path,
            "Imported H0 network is not the registered archived implementation")
    require(legacy.ARMS["H0"] == len(SLOTS), "Archived H0 width differs")
    return legacy, {str(legacy_path): LEGACY_SHA256, str(model_path): MODEL_CODE_SHA256}


def as_dates(dates):
    return [date.fromisoformat(value) if isinstance(value, str) else value for value in dates]


def target_histories(days, counts):
    count_days = dict(zip(as_dates(counts), counts.values(), strict=True))
    result = []
    for day in days:
        history = []
        for lag in range(9, 0, -1):
            lag_day = day - timedelta(days=lag)
            if lag_day not in count_days:
                raise ValueError(f"Missing verified target history: {day} lag {lag}, {lag_day}")
            pair = np.asarray(count_days[lag_day], dtype=float)
            if pair.shape != (2,) or not np.isfinite(pair).all() or np.any(pair < 0) or np.any(pair != np.floor(pair)):
                raise ValueError(f"AB/CD counts must be nonnegative integers: {lag_day}")
            history.append(pair)
        result.append(history)
    return result


def validate_scaler(legacy, cohort, history, manifest, fitted_days):
    require(manifest["design_columns"][:18] == SLOTS, "The first 18 archived slots are not the nine AB/CD lags")
    require(len(manifest["design_columns"]) == 29, "Archived H0 input is not 29 slots")
    design, raw = legacy.design(history, manifest)
    fit = raw[[row["split"] == "train" for row in cohort]]
    require(len(fit) == fitted_days, "Archived scaler denominator differs")
    np.testing.assert_allclose(fit.mean(axis=0), manifest["mean"][:18], rtol=0, atol=1e-14)
    np.testing.assert_allclose(fit.std(axis=0), manifest["std"][:18], rtol=0, atol=1e-14)
    return design


def one_model(torch, legacy, path, checksum, seed, signature, selected_epoch, selection_nll):
    require(digest(path) == checksum, f"Archived best checkpoint changed: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    require((saved["method"], saved["seed"], saved["protocol_sha256"]) == ("H0", seed, signature),
            f"Checkpoint provenance differs: {path}")
    require(saved["epoch"] == selected_epoch and float(saved["validation_poisson_nll"]) == selection_nll,
            f"Checkpoint selection differs from the archived training run: {path}")
    with torch.random.fork_rng(devices=[]):
        model = legacy.CountHead(1.0).to(device="cpu", dtype=torch.float32)
    model.load_state_dict(saved["model"], strict=True)
    return model.eval().requires_grad_(False)


def replay_seed_series(torch, legacy, signature, archive, source_design, target_design, rows, references):
    validation = [i for i, row in enumerate(rows) if row["split"] == "validation"]
    eval_indices = [(i, row["date"]) for i, row in enumerate(rows) if row["split"] != "train"]
    eval_dates = {day for _, day in eval_indices}
    series, checks = {}, {}
    for seed in SEEDS:
        info = archive[seed]
        model = one_model(torch, legacy, info["path"], info["sha256"], seed, signature, info["epoch"], info["validation_nll"])
        with torch.inference_mode():
            validation_mu = model(source_design[validation]).to(torch.float64)
            val_counts = torch.tensor([int(rows[i]["n_cd"]) for i in validation], dtype=torch.float64, device="cpu")
            val_nll = float((validation_mu - val_counts * validation_mu.log() + (val_counts + 1).lgamma()).mean())
            source_mu = model(source_design).numpy()
            target_mu = model(target_design).numpy().astype(np.float64)
        val_error = abs(val_nll - info["validation_nll"])
        require(val_error <= TOLERANCE, f"Source validation NLL replay failed for seed {seed}")
        scored = references[seed]
        require(scored and scored.keys() <= eval_dates,
                f"Archived prediction dates differ for seed {seed}")
        max_error = max(abs(float(source_mu[i]) - scored[day]) for i, day in eval_indices if day in scored)
        require(max_error <= TOLERANCE, f"Source rate replay failed for seed {seed}, maximum error {max_error}")
        require(np.isfinite(target_mu).all() and np.all(target_mu > 0), f"Nonfinite or nonpositive target rate, seed {seed}")
        series[seed] = target_mu
        checks[str(seed)] = {
            **info, "path": str(info["path"]), "saved_source_rate_replay_rows": len(scored),
            "source_rate_replay_max_abs_error": max_error, "source_validation_nll_replay_max_abs_error": val_error,
        }
    return series, checks


def compare_reference_dates(references, dates):
    required = set(dates)
    require(all(r.keys() == required for r in references.values()), "Scored reference dates are incomplete")


def audit_1208(torch, legacy, target, common_inputs):
    protocol_path = legacy.SOURCE_RESULT / "protocol.json"
    manifest_path = legacy.SOURCE_RESULT / "feature_manifest.json"
    prediction_path = legacy.SOURCE_RESULT / "daily_predictions.csv"
    provenance_path = ARCHIVE / "protocol.json"
    protocol = registered_protocol(legacy.read_json, protocol_path)
    provenance = legacy.read_json(provenance_path)
    manifest = legacy.read_json(manifest_path)
    inputs = {**common_inputs, str(provenance_path): digest(provenance_path)}
    for path, expected in provenance["inputs_sha256"].items():
        if Path(path).is_relative_to(REFERENCE_1208):
            require(digest(Path(path)) == expected, f"1208 frozen archive input changed: {path}")
            inputs[path] = expected
    require(protocol["sha256"] == provenance["source"]["original_training_protocol_sha256"],
            "1208 source identity differs from the already recorded freeze")
    require(manifest["ledger_sha256"] == inputs[str(legacy.SOURCE_LEDGER)], "1208 day ledger differs from the scaler archive")
    require(all(path in inputs for path in map(str, (protocol_path, manifest_path, prediction_path, legacy.SOURCE_COHORT))),
            "1208 freeze provenance is missing its protocol, features, rates or cohort")
    cohort = legacy.read_csv(legacy.SOURCE_COHORT)
    roles = Counter(r["split"] for r in cohort)
    require(roles == {"train": 241, "validation": 31, "evaluation": 120}, "1208 source cohort size changed")
    source_days = as_dates(r["date"] for r in cohort)
    source_counts = legacy.count_bands(legacy.read_csv(legacy.SOURCE_CATALOG))
    source_known = {date.fromisoformat(r["date"]) for r in legacy.read_csv(legacy.SOURCE_LEDGER)
                    if r["catalog_status"] in legacy.KNOWN_1208}
    require(all(d in source_known and set(legacy.prior_dates(d)) <= source_known for d in source_days),
            "1208 historical replay contains unverified catalogue blanks")
    for day, row in zip(source_days, cohort, strict=True):
        require(int(source_counts[day][2:].sum()) == int(row["n_cd"]), f"1208 source target count changed on {day}")
    histories = [legacy.history_counts(d, source_counts) for d in source_days]
    design = validate_scaler(legacy, cohort, histories, manifest, 241)
    target_design, _ = legacy.design(target, manifest)
    references = {seed: {} for seed in SEEDS}
    for row in legacy.read_csv(prediction_path):
        if row["method"] == "H0":
            saved = references[int(row["seed"])]
            require(row["date"] not in saved, "Duplicate row in archived H0 rates")
            saved[row["date"]] = float(row["mu"])
    compare_reference_dates(references, [row["date"] for row in cohort if row["split"] != "train"])
    archive = {}
    for seed in SEEDS:
        saved = provenance["source"]["checkpoints"][str(seed)]
        path = legacy.SOURCE_RESULT / "training/checkpoints" / f"H0_seed{seed}_best.pt"
        require(Path(saved["path"]).resolve() == path.resolve(), f"1208 checkpoint path mismatch: {path}")
        archive[seed] = {"path": path, "sha256": saved["file_sha256"], "epoch": saved["selected_epoch"],
                         "validation_nll": saved["original_validation_nll"]}
    rates, checks = replay_seed_series(torch, legacy, protocol["sha256"], archive, design, target_design, cohort, references)
    return rates, {
        "status": "executed", "source": "1208", "input_sha256": inputs, "protocol_sha256": protocol["sha256"],
        "archived_training_dates": [cohort[0]["date"], max(r["date"] for r in cohort if r["split"] == "train")],
        "archived_train_count": roles["train"], "scaler_slots": SLOTS, "scaler_mean": manifest["mean"][:18],
        "scaler_std": manifest["std"][:18], "checkpoints": checks,
    }


def audit_6306(torch, legacy, target, common_inputs):
    protocol_path = LOCAL / "protocol.json"
    proof_path = LOCAL / "training/runs.csv"
    rates_path = LOCAL / "daily_comparison.csv"
    protocol = registered_protocol(legacy.read_json, protocol_path)
    inputs = {**common_inputs, **{str(p): digest(p) for p in (protocol_path, proof_path, rates_path)}}
    for path, expected in protocol["input_sha256"].items():
        require(digest(Path(path)) == expected, f"6306 original training input changed: {path}")
        inputs[path] = expected
    require(protocol["local_scaler_columns"] == SLOTS, "6306 H0 scaling order differs")
    require(protocol["stratification"]["train"]["end"] == "2021-12-31" and
            protocol["stratification"]["validation"]["start"] == "2022-01-01" and
            protocol["stratification"]["validation"]["end"] == "2022-12-31",
            "6306 H0 original source training or validation period differs")
    manifest_path = legacy.SOURCE_RESULT / "feature_manifest.json"
    inputs[str(manifest_path)] = digest(manifest_path)
    manifest = legacy.read_json(manifest_path)
    manifest.update(mean=protocol["local_scaler_mean"], std=protocol["local_scaler_std"], constant=[False] * 18)
    domain = legacy.read_json(legacy.TARGET_DOMAIN)
    source_events = legacy.read_csv(legacy.TARGET_CATALOG)
    observed = legacy.count_bands(r for r in source_events if legacy.input_in_domain(r, domain))
    original_calendar = {r["timestamp"][:10] for r in source_events}
    cohort, source_days = [], []
    for split in ("train", "validation", "evaluation"):
        saved = protocol["stratification"][split]
        start, end = as_dates((saved["start"], saved["end"]))
        days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        require(len(days) == saved["days"] and sum(int(observed[d][2:].sum()) for d in days) == saved["cd_events"],
                f"6306 source {split} dates or target totals differ")
        require(sum(d.isoformat() not in original_calendar for d in days) == saved["days_no_catalogue_rows"],
                f"6306 source {split} catalogue presence differs")
        require(sum(any(d.isoformat() not in original_calendar for d in legacy.prior_dates(day)) for day in days)
                == saved["days_with_any_blank_history"], f"6306 source {split} historical availability differs")
        cohort.extend({"date": d.isoformat(), "split": split, "n_cd": int(observed[d][2:].sum())} for d in days)
        source_days.extend(days)
    design = validate_scaler(legacy, cohort, [legacy.history_counts(d, observed) for d in source_days], manifest, 678)
    target_design, _ = legacy.design(target, manifest)
    proof = legacy.read_csv(proof_path)
    require(len(proof) == 3 and {int(r["seed"]) for r in proof} == set(SEEDS), "6306 H0 training run register differs")
    archive = {}
    for row in proof:
        seed = int(row["seed"])
        path = LOCAL / "training/checkpoints" / f"H0_seed{seed}_best.pt"
        require(path == LOCAL / row["best_path"] and row["method"] == "H0" and row["complete"] == "True"
                and row["protocol_sha256"] == protocol["sha256"], f"Unverified 6306 training run seed {seed}")
        history_path = LOCAL / f"training/histories/H0_seed{seed}.csv"
        history = legacy.read_csv(history_path)
        inputs[str(history_path)] = digest(history_path)
        require(history[0]["epoch"] == "0" and int(history[-1]["epoch"]) == int(row["last_epoch"]),
                f"6306 H0 validation trace date mismatch seed {seed}")
        require(float(history[int(row["best_epoch"])]["validation_poisson_nll"]) == float(row["validation_poisson_nll"]),
                f"6306 H0 validation trace score mismatch seed {seed}")
        archive[seed] = {"path": path, "sha256": LOCAL_CHECKPOINT_SHA256[seed], "epoch": int(row["best_epoch"]),
                         "validation_nll": float(row["validation_poisson_nll"])}
    references = {seed: {} for seed in SEEDS}
    for row in legacy.read_csv(rates_path):
        day = row["date"]
        require(int(row["n_cd"]) == int(observed[date.fromisoformat(day)][2:].sum()), f"6306 source count changed on {day}")
        for seed in SEEDS:
            require(day not in references[seed], "Duplicate row in archived 6306 H0 rates")
            references[seed][day] = float(row[f"local_h0_mu_seed{seed}"])
    compare_reference_dates(references, [row["date"] for row in cohort if row["split"] == "evaluation"])
    rates, checks = replay_seed_series(torch, legacy, protocol["sha256"], archive, design, target_design, cohort, references)
    return rates, {
        "status": "executed", "source": "6306", "input_sha256": inputs, "protocol_sha256": protocol["sha256"],
        "original_6306_source_evaluation": protocol["stratification"]["evaluation"],
        "archived_training_dates": [protocol["stratification"]["train"]["start"], protocol["stratification"]["train"]["end"]],
        "archived_train_count": protocol["stratification"]["train"]["days"], "scaler_slots": SLOTS,
        "scaler_mean": protocol["local_scaler_mean"], "scaler_std": protocol["local_scaler_std"],
        "source_only_historical_blank_convention": protocol["blank_catalogue_convention"], "checkpoints": checks,
    }


def legacy_blocker():
    if COMPATIBILITY.is_file():
        details = json.loads(COMPATIBILITY.read_text(encoding="utf-8"))
        return {"status": "incompatible_out_of_scope", "reason": "Legacy 6306 H/HM includes target-day mining inputs",
                "target_day_slots": details["h_slots"]["target_day"], "required_audit": str(COMPATIBILITY),
                "audit_sha256": digest(COMPATIBILITY)}
    return {"status": "incompatible_out_of_scope", "reason": "Legacy 6306 H/HM includes target-day mining inputs"}


def replay_h0(target_dates, target_counts):
    """Return per-arm date→rates and per-arm CPU replay or blocking evidence."""
    days = as_dates(target_dates)
    if not days or len(set(days)) != len(days):
        raise ValueError("Target replay needs nonempty unique dates")
    histories = target_histories(days, target_counts)
    arms = {"h0_1208_frozen": audit_1208, "h0_6306_frozen": audit_6306}
    audit, forecasts = {"legacy_6306_H_HM": legacy_blocker()}, {}
    failures = (ArchiveBlocked, OSError, KeyError, ValueError, RuntimeError, AssertionError, ImportError, pickle.UnpicklingError)
    try:
        import torch

        legacy, common_inputs = load_legacy()
    except failures as exc:
        audit.update({name: {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}"} for name in arms})
        return forecasts, audit
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for name, arm in arms.items():
            try:
                seed_rates, checks = arm(torch, legacy, histories, common_inputs)
            except failures as exc:
                audit[name] = {"status": "blocked", "reason": f"{type(exc).__name__}: {exc}", "input_sha256": common_inputs}
                continue
            output = {}
            for i, day in enumerate(days):
                values = {f"seed{seed}_mu": float(seed_rates[seed][i]) for seed in SEEDS}
                output[day.isoformat()] = {"mu": math.fsum(values.values()) / len(values), **values}
            forecasts[name] = output
            audit[name] = {**checks, "device": "cpu", "dtype": "float32", "optimizer_steps": 0,
                           "target_replay_days": len(days), "pytorch": torch.__version__}
    finally:
        torch.set_num_threads(threads)
    return forecasts, audit
