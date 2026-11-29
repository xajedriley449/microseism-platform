"""Fit the preregistered CPU models and seal validation choices before scoring."""

import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch

from .baselines import fit_baselines
from .data import load_data
from .models import ARMS, BUDGETS, SEEDS, cpu_determinism, fit_supervised, pretrain


HERE = Path(__file__).resolve().parent
FIT_DIR = HERE / "fit"
PROTOCOL_SHA256 = "11c9b7db1cc8a133e252e87c424673a155d99a575417a712fb28d4124b243bd1"
FIT_MODULES = ("data.py", "models.py", "baselines.py", "train.py")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_protocol():
    if digest(HERE / "PROTOCOL.md") != PROTOCOL_SHA256:
        raise ValueError("Experiment protocol changed after the pre-fit lock")


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_pretexts(ds):
    states, trace = {}, []
    (FIT_DIR / "pretrained").mkdir(exist_ok=True)
    assert len(ds.pretrain["source"].dates) == len(ds.pretrain["target"].dates)
    for origin in ("source", "target"):
        counts = ds.pretrain[origin].history
        for seed in SEEDS:
            weights, loss = pretrain(counts, seed)
            states[origin, seed] = weights
            torch.save(weights, FIT_DIR / "pretrained" / f"{origin}_{seed}.pt")
            trace.extend({"origin": origin, "seed": seed, "epoch": epoch, "masked_mse": value}
                         for epoch, value in loss)
        print(f"Finished {origin} low-energy pretraining on {len(counts)} histories x {len(SEEDS)} seeds.", flush=True)
    write_csv(FIT_DIR / "masked_reconstruction.csv", trace)
    return states


def selection_and_training(ds, encoders):
    train = ds.cohorts["train"]
    val = ds.cohorts["validation"]
    selection, trace, counts, base = [], [], [], {}
    for budget in BUDGETS:
        indices = ds.budgets[budget]
        assert list(indices) == list(range(len(train.dates) - budget, len(train.dates)))
        x, y = train.history[indices], train.y[indices]
        counts.append({
            "budget": budget, "train_days": len(y), "train_positive_days": int((y > 0).sum()),
            "train_cd": int(y.sum()), "train_start": str(train.dates[indices[0]]),
            "train_end": str(train.dates[indices[-1]]), "validation_days": len(val.y),
            "validation_positive_days": int((val.y > 0).sum()), "validation_cd": int(val.y.sum()),
        })
        base[str(budget)] = fit_baselines(x, y, val.history, val.y)
        for arm, (origin, frozen) in ARMS.items():
            for seed in SEEDS:
                selected, series = fit_supervised(
                    x, y, val.history, val.y, seed, encoders.get((origin, seed)), frozen
                )
                name = f"models/{budget}_{arm}_{seed}.pt"
                torch.save(selected["weights"], FIT_DIR / name)
                selection.append({
                    "budget": budget, "arm": arm, "seed": seed, "validation_epoch": selected["epoch"],
                    "validation_nll": selected["val_nll"], "checkpoint": name,
                    "encoder_frozen": frozen, "init": origin,
                })
                trace.extend({
                    "budget": budget, "arm": arm, "seed": seed, "epoch": epoch,
                    "validation_daily_nll": loss, "selected": epoch == selected["epoch"],
                } for epoch, loss in series)
            print(f"Selected {arm} at budget {budget} for {len(SEEDS)} seeds.", flush=True)
    write_csv(FIT_DIR / "validation_candidates.csv", trace)
    write_csv(FIT_DIR / "label_budgets.csv", counts)
    write_csv(FIT_DIR / "fit_label_calendar.csv", [
        {"date": str(day), "split": "train", "cd": int(train.y[i]), "in_budget_14": i in ds.budgets[14],
         "in_budget_30": i in ds.budgets[30]}
        for i, day in enumerate(train.dates)
    ] + [
        {"date": str(day), "split": "validation", "cd": int(cd), "in_budget_14": False, "in_budget_30": False}
        for day, cd in zip(val.dates, val.y, strict=True)
    ])
    write_json(FIT_DIR / "selection.json", {"neural": selection, "statistical": base})


def main():
    verify_protocol()
    cpu_determinism()
    ds = load_data("fit")
    if set(ds.cohorts) != {"train", "validation"} or ds.cohorts["train"].history9 is not None:
        raise ValueError("Fit stage must have only A/B inputs and training or validation targets")
    FIT_DIR.mkdir(exist_ok=True)
    (FIT_DIR / "models").mkdir(exist_ok=True)
    pretext = train_pretexts(ds)
    selection_and_training(ds, pretext)
    write_json(FIT_DIR / "input_audit.json", ds.audit)
    files = [
        *sorted((FIT_DIR / "models").glob("*.pt")), *sorted((FIT_DIR / "pretrained").glob("*.pt")),
        *sorted(FIT_DIR.glob("*.csv")), FIT_DIR / "input_audit.json", FIT_DIR / "selection.json",
    ]
    assert len([p for p in files if p.parent == FIT_DIR / "models"]) == 90
    manifest = {
        "status": "fit_and_validation_selection_sealed", "protocol_sha256": PROTOCOL_SHA256,
        "device": "cpu", "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                                      "numpy": np.__version__},
        "fit_code_sha256": {name: digest(HERE / name) for name in FIT_MODULES},
        "fit_output_sha256": {p.relative_to(FIT_DIR).as_posix(): digest(p) for p in files},
    }
    write_json(FIT_DIR / "manifest.json", manifest)
    print("Sealed 90 supervised checkpoints and 10 pretraining encoders; evaluation not loaded.", flush=True)


if __name__ == "__main__":
    main()
