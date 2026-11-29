"""Train paired 1208 daily count heads and join them to a fixed spatial field."""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catalog import read_csv, read_json, sha256
from count_pilot_features import build_count_features
from count_pilot_report import publish_count_report
from spatial_pilot_data import load_spatial_pilot
from run_factorized_count_baseline import EPSILON, OUT as BASELINE, full_count_nll, joint_components, load_frozen_spatial_scores
from run_spatial_pilot import OUT as SPATIAL, exclusive_run, write_atomic, write_csv, write_json


OUT = ROOT / "results/new6_count_heads_v1"
ARMS = {"H0": 18, "H": 28, "HM": 29}
SEEDS = (42, 43, 44)
SPATIAL_ARM = "XYZ"
BATCH = 64
CAP = 100
PATIENCE = 10
MIN_DELTA = 1e-7
LR = 1e-3
DECAY = 1e-4
SCORED = ("validation", "evaluation")


class CountHead(nn.Module):
    def __init__(self, starting_mean):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(29, 32), nn.SiLU(), nn.Linear(32, 1))
        with torch.no_grad():
            self.net[-1].weight.zero_()
            self.net[-1].bias.fill_(math.log(math.expm1(max(starting_mean - EPSILON, EPSILON))))

    def forward(self, inputs):
        return F.softplus(self.net(inputs).squeeze(-1)) + EPSILON


def model_for_seed(train_mean, seed):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return CountHead(train_mean)


def weights_hash(params):
    digest = hashlib.sha256()
    for name, tensor in params.items():
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def validation_score(model, inputs, truth, indices):
    model.eval()
    with torch.no_grad():
        mu = model(inputs[indices]).to(torch.float64)
        n = truth[indices].to(torch.float64)
        value = float((mu - n * mu.log() + (n + 1).lgamma()).mean())
    if not math.isfinite(value):
        raise ValueError("Non-finite validation loss")
    return value


def fit_one(arm, seed, features, train_mean, protocol_hash):
    tag = f"{arm}_seed{seed}"
    inputs = torch.from_numpy(features.design.copy())
    inputs[:, ARMS[arm]:] = 0
    truth = torch.from_numpy(features.targets.astype(np.float32))
    train = features.splits["train"]
    validation = features.splits["validation"]
    model = model_for_seed(train_mean, seed)
    initial = weights_hash(model.state_dict())
    identity = {"method": arm, "seed": seed, "protocol_sha256": protocol_hash, "initial_sha256": initial}
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    best_value = validation_score(model, inputs, truth, validation)
    best_epoch = steps = stale = 0
    best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    history = [{"epoch": 0, "optimization_poisson_core": "", "validation_poisson_nll": best_value, "steps": steps}]
    started = time.perf_counter()
    for epoch in range(1, CAP + 1):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(train)
        train_nll = 0.0
        for offset in range(0, len(order), BATCH):
            idx = order[offset:offset + BATCH]
            optimizer.zero_grad(set_to_none=True)
            mu = model(inputs[idx])
            loss = (mu - truth[idx] * mu.log()).mean()
            if not torch.isfinite(loss).item():
                raise ValueError(f"Non-finite loss in {tag}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            train_nll += float(loss.detach()) * len(idx)
        val = validation_score(model, inputs, truth, validation)
        history.append({"epoch": epoch, "optimization_poisson_core": train_nll / len(train),
                        "validation_poisson_nll": val, "steps": steps})
        if val < best_value - MIN_DELTA:
            best_value, best_epoch = val, epoch
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    elapsed = time.perf_counter() - started
    ck = OUT / "training/checkpoints"
    best_file = ck / f"{tag}_best.pt"
    last_file = ck / f"{tag}_last.pt"
    write_atomic(last_file, lambda path: torch.save(
        {**identity, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, path
    ))
    write_atomic(best_file, lambda path: torch.save(
        {**identity, "epoch": best_epoch, "validation_poisson_nll": best_value, "model": best_state}, path
    ))
    write_csv(OUT / "training/histories" / f"{tag}.csv", history)
    model.load_state_dict(best_state)
    if validation_score(model, inputs, truth, validation) != best_value:
        raise ValueError(f"Checkpoint did not reproduce the selection score for {tag}")
    with torch.no_grad():
        predicted = model(inputs).numpy().astype(np.float64)
    by_day = [
        daily_row(features.dates[i], split, arm, seed, int(features.targets[i]), float(predicted[i]))
        for split in SCORED for i in features.splits[split]
    ]
    report = {
        **identity, "best_epoch": best_epoch, "last_epoch": epoch, "validation_poisson_nll": best_value,
        "optimizer_steps": steps, "elapsed_seconds": elapsed, "complete": True,
        "best_path": best_file.relative_to(OUT).as_posix(), "last_path": last_file.relative_to(OUT).as_posix(),
    }
    print(f"{tag}: best epoch {best_epoch}/{epoch}, validation NLL {best_value:.6f}, {elapsed:.2f}s", flush=True)
    return report, by_day


def daily_row(day, split, method, seed, n, mu):
    if not math.isfinite(mu) or mu <= 0:
        raise ValueError(f"Invalid predicted count for {method}/{day}")
    return {"date": day, "split": split, "method": method, "seed": seed,
            "n_cd": n, "mu": mu, "poisson_nll": full_count_nll(mu, n)}


def baseline_rows(data):
    previous = read_csv(BASELINE / "count_daily.csv")
    observed = {row["date"]: (row["split"], row["n_cd"]) for row in previous}
    expected = {(day, split, data.days[day].n_cd) for split in SCORED for day in data.splits[split]}
    if {(day, split, int(n)) for day, (split, n) in observed.items()} != expected:
        raise ValueError("The existing natural references use different target dates")
    rows = [
        daily_row(row["date"], row["split"], row["method"], "baseline", int(row["n_cd"]), float(row["mu"]))
        for row in previous
    ]
    if len(rows) != 2 * len(expected) or len({(r["date"], r["method"]) for r in rows}) != len(rows):
        raise ValueError("The natural reference table has incomplete or duplicate rows")
    return rows


def frozen_joint(data, daily):
    spatial = load_frozen_spatial_scores(data)
    joint = []
    values = {}
    for row in daily:
        seeds = SEEDS if row["seed"] == "baseline" else (row["seed"],)
        for seed in seeds:
            day, method, mu = row["date"], row["method"], row["mu"]
            nll_p = spatial[(SPATIAL_ARM, seed, day)]
            nll_mu, correction, score = joint_components(mu, data.days[day].cd_zyx, nll_p)
            if row["n_cd"] == 0 and (nll_p != 0.0 or score != mu):
                raise ValueError(f"Zero-day joint likelihood did not reduce to mu on {day}")
            values[(day, method, seed)] = (score, nll_mu)
            joint.append({**row, "spatial_seed": seed, "spatial_arm": SPATIAL_ARM,
                          "count_poisson_nll": nll_mu, "spatial_mass_nll": nll_p,
                          "factorial_correction": correction, "joint_voxel_poisson_nll": score})
    delta_error = 0.0
    for (day, method, seed), (joint_nll, count_nll) in values.items():
        baseline_joint, baseline_count = values[(day, "history9", seed)]
        delta_error = max(delta_error, abs((joint_nll - baseline_joint) - (count_nll - baseline_count)))
    if delta_error > 1e-10 or len(values) != len(joint):
        raise ValueError("Paired joint comparisons failed to retain the same spatial scores")
    return joint, delta_error


def protocol(data, features, fit_mean):
    source_paths = [
        "config/spatial_pilot.json", "data/source/events_local.csv", "data/source/daily_catalog.csv",
        "src/spatial_pilot_data.py", "src/count_pilot_features.py", "src/count_pilot_report.py",
        "scripts/run_count_heads.py", "scripts/run_factorized_count_baseline.py",
        *(path.relative_to(ROOT).as_posix() for path in
          (SPATIAL / "cohort.csv", SPATIAL / "protocol.json", SPATIAL / "evaluation/event_metrics.csv",
           BASELINE / "count_daily.csv", BASELINE / "protocol.json",
           *(SPATIAL / "training/checkpoints" / f"{SPATIAL_ARM}_seed{s}_best.pt" for s in SEEDS))),
    ]
    prior = read_json(SPATIAL / "protocol.json")
    hashes = {path: sha256(ROOT / path) for path in source_paths}
    for raw in ("config/spatial_pilot.json", "data/source/events_local.csv", "data/source/daily_catalog.csv"):
        if hashes[raw] != prior["source_hashes"][raw]:
            raise ValueError(f"The original frozen input was changed: {raw}")
    return {
        "status": "paired_forecast_count_heads", "device": "CPU FP32", "torch": torch.__version__,
        "heads": {"H0": "nine-day AB/CD history", "H": "H0 + lagged advance",
                  "HM": "H + causal, missing-aware 60-day activity memory"},
        "positive_head": "29→32 SiLU→1 softplus plus 1e-6",
        "slot_names": list(features.names), "active_prefix_lengths": ARMS,
        "split_days": {split: len(days) for split, days in data.splits.items()},
        "split_events": {split: sum(data.days[day].n_cd for day in days) for split, days in data.splits.items()},
        "initialization": "identical within seed; zero output weights, train-mean intercept",
        "initial_mu": fit_mean, "seeds": SEEDS, "epoch_zero_included": True,
        "optimization": {"name": "AdamW", "lr": LR, "weight_decay": DECAY,
                         "batch": BATCH, "max_epochs": CAP, "patience": PATIENCE, "min_delta": MIN_DELTA},
        "selection": "March full count Poisson NLL, seed mean; promote only on a strict gain over history9",
        "frozen_spatial_arm": SPATIAL_ARM, "spatial_seed_pairing": "same seed; natural heads score all three",
        "source_sha256": hashes,
    }


def run():
    torch.set_num_threads(1)
    data = load_spatial_pilot()
    features = build_count_features(data)
    fit_mean = float(features.targets[features.splits["train"]].mean(dtype=np.float64))
    fixed = read_json(BASELINE / "protocol.json")
    if not math.isclose(fit_mean, fixed["constant_training_mean"], rel_tol=0, abs_tol=1e-12):
        raise ValueError("The original train cohort mean differs")
    manifest = protocol(data, features, fit_mean)
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    with exclusive_run(OUT):
        saved = OUT / "protocol.json"
        if saved.exists() and read_json(saved)["sha256"] != signature:
            raise ValueError("This output directory already contains a different count training protocol")
        write_json(saved, {**manifest, "sha256": signature})
        write_json(OUT / "feature_manifest.json", {
            **features.metadata, "names": list(features.names),
            "mean": features.mean.tolist(), "std": features.std.tolist(), "constant": features.constant.tolist(),
        })
        write_csv(OUT / "memory_daily.csv", [vars(record) for record in features.memory])
        runs = []
        daily = baseline_rows(data)
        for seed in SEEDS:
            for arm in ARMS:
                result, rows = fit_one(arm, seed, features, fit_mean, signature)
                runs.append(result)
                daily.extend(rows)
                write_csv(OUT / "training/runs.csv", runs)
        for seed in SEEDS:
            if len({row["initial_sha256"] for row in runs if row["seed"] == seed}) != 1:
                raise ValueError(f"Initial parameters differed across arms for seed {seed}")
        joint, error = frozen_joint(data, daily)
        if not all(sha256(ROOT / path) == digest for path, digest in manifest["source_sha256"].items()):
            raise ValueError("A frozen input changed during count-head training")
        write_csv(OUT / "daily_predictions.csv", daily)
        write_csv(OUT / "joint_daily.csv", joint)
        publish_count_report(OUT, daily, joint, runs)
        write_json(OUT / "completion.json", {
            "status": "completed", "formal_runs": len(runs), "optimizer_steps": sum(r["optimizer_steps"] for r in runs),
            "daily_prediction_rows": len(daily), "joint_prediction_rows": len(joint),
            "max_fixed_spatial_delta_error": error, "spatial_optimizer_steps": 0, "protocol_sha256": signature,
        })


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    run()
