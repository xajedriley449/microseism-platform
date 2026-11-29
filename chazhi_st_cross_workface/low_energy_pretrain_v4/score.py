"""Evaluate only the models and selection rules sealed by the fit stage."""

import json

import numpy as np
import torch

from .baselines import predict_baselines
from .data import load_data
from .evaluation import write_evaluation
from .models import ARMS, BUDGETS, SEEDS, cpu_determinism, predict
from .train import FIT_DIR, FIT_MODULES, HERE, PROTOCOL_SHA256, digest, verify_protocol, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_selection():
    verify_protocol()
    manifest = read_json(FIT_DIR / "manifest.json")
    if manifest["status"] != "fit_and_validation_selection_sealed" or manifest["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("Fit manifest or protocol is not sealed")
    if {name: digest(HERE / name) for name in FIT_MODULES} != manifest["fit_code_sha256"]:
        raise ValueError("Fit code changed after the models were sealed")
    for relative, checksum in manifest["fit_output_sha256"].items():
        if digest(FIT_DIR / relative) != checksum:
            raise ValueError(f"Sealed fit output changed: {relative}")
    return read_json(FIT_DIR / "selection.json")


def selection_rows(selection, histories):
    neural = selection["neural"]
    observed = {(row["budget"], row["arm"], row["seed"]) for row in neural}
    expected = {(b, a, s) for b in BUDGETS for a in ARMS for s in SEEDS}
    if observed != expected or len(neural) != len(expected):
        raise ValueError("Sealed neural grid differs from the pre-defined grid")
    predictions = {}
    for row in neural:
        budget, arm, seed = row["budget"], row["arm"], row["seed"]
        weights = torch.load(FIT_DIR / row["checkpoint"], map_location="cpu", weights_only=True)
        predictions[budget, arm, seed] = predict(weights, histories)
    assert set(selection["statistical"]) == {str(budget) for budget in BUDGETS}
    for budget, saved in selection["statistical"].items():
        candidates = predict_baselines(saved, histories)
        assert set(candidates) == {"matched_ridge", "training_mean"}
        for label, rates in candidates.items():
            predictions[int(budget), label, "ensemble"] = rates
    return predictions


def score_rows(ds, predictions):
    evaluation, stress = ds.cohorts["evaluation"], ds.cohorts["stress"]
    strict = set(ds.cohorts["stress_strict"].dates)
    assert len(strict) == 56 and strict < set(stress.dates)
    index = [
        (phase, day, int(y), phase == "stress" and day in strict)
        for phase, cohort in (("test", evaluation), ("stress", stress))
        for day, y in zip(cohort.dates, cohort.y, strict=True)
    ]
    rows = []
    for (budget, arm, seed), rates in predictions.items():
        if not np.all(np.isfinite(rates) & (rates > 0)):
            raise ValueError(f"Invalid rate from {arm}, budget {budget}, seed {seed}")
        rows.extend({
            "phase": phase, "date": day.isoformat(), "n_cd": count, "double_agreement": double,
            "budget": budget, "arm": arm, "seed": seed, "mu": float(rate),
        } for (phase, day, count, double), rate in zip(index, rates, strict=True))
    return rows


def main():
    selection = verify_selection()
    cpu_determinism()
    ds = load_data("score")
    if set(ds.cohorts) != {"evaluation", "stress", "stress_strict"}:
        raise ValueError("Score stage cohort differs from the fixed historical and zero windows")
    fit_audit = read_json(FIT_DIR / "input_audit.json")
    if ds.audit["input_sha256"] != fit_audit["input_sha256"]:
        raise ValueError("Source data changed between validation selection and scoring")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    evaluation, stress = ds.cohorts["evaluation"], ds.cohorts["stress"]
    histories = np.concatenate((evaluation.history, stress.history))
    pred = selection_rows(selection, histories)
    pred[0, "history9", "ensemble"] = np.concatenate((evaluation.history9, stress.history9))
    gates = write_evaluation(score_rows(ds, pred), out)
    write_json(out / "input_audit.json", {
        "data": ds.audit, "sealed_fit_manifest_sha256": digest(FIT_DIR / "manifest.json"),
        "scoring_code_sha256": {name: digest(HERE / name) for name in ("score.py", "evaluation.py")},
        "device": "cpu", "scoring_optimizer_steps": 0, "selection_during_evaluation": 0,
    })
    print(json.dumps(gates, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
