"""Verify the complete frozen experiment using isolated CPU fit workers."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from . import score, train
from .data import load_data
from .models import BUDGETS, SEEDS, cpu_determinism


def worker(work, stage):
    train.verify_protocol()
    cpu_determinism()
    ds = load_data("fit")
    if stage == "pretrain":
        train.FIT_DIR = work
        train.train_pretexts(ds)
        train.write_json(work / "input_audit.json", ds.audit)
        return
    budget = int(stage)
    train.FIT_DIR = work / str(budget)
    train.FIT_DIR.mkdir()
    (train.FIT_DIR / "models").mkdir()
    train.BUDGETS = (budget,)
    encoders = {
        (origin, seed): torch.load(work / "pretrained" / f"{origin}_{seed}.pt", map_location="cpu", weights_only=True)
        for origin in ("source", "target") for seed in SEEDS
    }
    train.selection_and_training(ds, encoders)


def launch(work, stage):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run(
        [sys.executable, "-B", "-m", "low_energy_pretrain_v4.reproduce", str(work), str(stage)],
        cwd=train.HERE.parent, env=env, check=True,
    )


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_fit_replay(work, expected):
    actual = {}
    for name in ("label_budgets.csv", "validation_candidates.csv"):
        packed = [row for budget in BUDGETS for row in read_csv(work / str(budget) / name)]
        train.write_csv(work / name, packed)
    neural, statistical = [], {}
    for budget in BUDGETS:
        fit = work / str(budget)
        selected = json.loads((fit / "selection.json").read_text(encoding="utf-8"))
        neural.extend(selected["neural"])
        statistical.update(selected["statistical"])
        for path in (fit / "models").glob("*.pt"):
            actual[f"models/{path.name}"] = train.digest(path)
        if train.digest(fit / "fit_label_calendar.csv") != expected["fit_label_calendar.csv"]:
            raise ValueError(f"Budget {budget} fit label calendar changed")
    train.write_json(work / "selection.json", {"neural": neural, "statistical": statistical})
    actual["fit_label_calendar.csv"] = train.digest(work / str(BUDGETS[0]) / "fit_label_calendar.csv")
    actual.update({f"pretrained/{p.name}": train.digest(p) for p in (work / "pretrained").glob("*.pt")})
    for name in ("label_budgets.csv", "validation_candidates.csv", "selection.json",
                 "masked_reconstruction.csv", "input_audit.json"):
        actual[name] = train.digest(work / name)
    if actual != expected:
        changed = sorted(k for k in actual.keys() | expected.keys() if actual.get(k) != expected.get(k))
        raise ValueError(f"Fit replay differs for {changed}")
    print(f"Verified {len(expected)} fit outputs byte for byte.", flush=True)


def main():
    if len(sys.argv) == 3:
        work = Path(sys.argv[1]).resolve()
        if work.parent != train.HERE or not work.name.startswith("isolated-replay-"):
            raise ValueError("Replay workers must write inside the version's isolated temporary directory")
        worker(work, sys.argv[2])
        return
    if len(sys.argv) != 1:
        raise ValueError("Invoke the reproducer without arguments")
    score.verify_selection()
    manifest = json.loads((train.FIT_DIR / "manifest.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=train.HERE, prefix="isolated-replay-") as temporary:
        work = Path(temporary)
        launch(work, "pretrain")
        for budget in BUDGETS:
            launch(work, budget)
        verify_fit_replay(work, manifest["fit_output_sha256"])
    results = train.HERE / "results"
    before = {p.name: train.digest(p) for p in results.iterdir() if p.is_file()}
    score.main()
    after = {p.name: train.digest(p) for p in results.iterdir() if p.is_file()}
    if before != after:
        raise ValueError("Scoring did not reproduce the archived bytes")
    print(f"Verified {len(after)} scoring outputs byte for byte.", flush=True)


if __name__ == "__main__":
    main()
