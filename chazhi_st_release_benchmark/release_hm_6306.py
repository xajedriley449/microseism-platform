"""Fit and score two matched versions of the archived 6306 HM count head."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "chazhi_6306_new4"
OUT = ROOT / "hm_6306"
FEATURES = OLD / "results/multiview_count_head_v1/input_features.npz"
CATALOG = FEATURES.parent / "daily_catalog.csv"
MEMORY = OLD / "results/height_memory_count_v1/dynamic_daily_state.npz"
STRICT = ROOT.parent / "chazhi_st_event_process/results/v2_recent_rate/date_audit.csv"
UPSTREAM_HEAD = OLD / "src/multiview_count_head.py"

sys.path.insert(0, str(UPSTREAM_HEAD.parent))
from multiview_count_head import CountHead, poisson_core, poisson_full, state_hash

SEEDS = (42, 43, 44)
ACTUAL = "hm_actual_refit"
LAGGED = "hm_d2_refit"
MIN_DELTA = 1e-7
MAX_EPOCHS = 100
PATIENCE = 10
BATCH = 64
TARGET_DAY_SLOTS = slice(114, 124)
ACTIVE_SLOTS = np.r_[0, 96:134]
SCORE_NAMES = ("poisson_nll", "brier_any", "brier_multiple", "brier_012plus")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    rows = read_rows(CATALOG)
    with np.load(FEATURES) as features, np.load(MEMORY) as memory:
        ids = features["ids"]
        all_dates = memory["days"][ids].astype("datetime64[D]")
        archived_h = features["H"]
        raw_memory = np.log1p(memory["M"][ids])
        observed = memory["countsA"][ids].sum(axis=1)
    dates = all_dates.astype(str)
    assert dates.tolist() == [row["date"] for row in rows]
    assert np.array_equal(ids, [int(row["day_index"]) for row in rows])
    assert np.array_equal(observed, [int(row["n_cd"]) for row in rows])
    assert len(ids) == 1426 and np.all(np.diff(all_dates) == np.timedelta64(1, "D"))

    # Archived H is already affinely scaled with parent training statistics.
    # Re-standardizing the selected common training rows prepends no new information.
    actual = np.zeros((len(dates), 134), dtype=np.float64)
    actual[:, 96:] = archived_h
    actual[:, 0] = raw_memory
    lagged = actual[2:].copy()
    assert np.all(all_dates[: len(lagged)] == all_dates[2:] - np.timedelta64(2, "D"))
    lagged[:, TARGET_DAY_SLOTS] = actual[:-2, TARGET_DAY_SLOTS]
    assert np.array_equal(lagged[:, :114], actual[2:, :114])
    assert np.array_equal(lagged[:, 124:], actual[2:, 124:])
    assert [row["split"] for row in rows[:2]] == ["train", "train"]
    assert dates[:2].tolist() == ["2020-02-23", "2020-02-24"]

    splits = np.array([row["split"] for row in rows[2:]])
    y = observed[2:].astype(np.int32)
    days = dates[2:]
    records = [row for row in read_rows(STRICT) if row["site"] == "6306" and row["cohort"] == "strict"]
    strict_counts = {row["date"]: int(row["n_cd"]) for row in records}
    assert len(records) == len(strict_counts) == 254
    strict = np.isin(days, list(strict_counts))
    assert all(strict_counts[day] == n for day, n in zip(days[strict], y[strict], strict=True))
    assert np.all(splits[strict] == "evaluation")
    assert (np.sum(splits == "train"), np.sum(splits == "validation"), np.sum(splits == "evaluation")) == (676, 365, 383)
    assert y[splits == "validation"].sum() == 36 and y[splits == "evaluation"].sum() == 139 and y[strict].sum() == 137
    return days, splits, y, strict, {ACTUAL: actual[2:], LAGGED: lagged}


def standardize(design, train):
    raw = design[:, ACTIVE_SLOTS]
    mean = raw[train].mean(axis=0)
    scale = raw[train].std(axis=0)
    constant = np.ptp(raw[train], axis=0) == 0
    scale[constant] = 1
    transformed = np.zeros_like(design, dtype=np.float32)
    transformed[:, ACTIVE_SLOTS] = (raw - mean) / scale
    transformed[:, ACTIVE_SLOTS[constant]] = 0
    assert np.isfinite(transformed).all() and not transformed[:, 1:96].any()
    return transformed, {"slots": ACTIVE_SLOTS.tolist(), "mean": mean.tolist(), "scale": scale.tolist(),
                         "constant_slots": ACTIVE_SLOTS[constant].tolist()}


def fit(design, observed, train, validation, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = CountHead(observed[train].mean())
    initial_hash = state_hash(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    x = torch.from_numpy(design)
    y = torch.from_numpy(observed.astype(np.float32))
    best_loss, best_epoch, bad = math.inf, -1, 0
    history = []
    for epoch in range(MAX_EPOCHS + 1):
        if epoch:
            model.train()
            order = np.random.default_rng(seed + epoch).permutation(train)
            for batch in range(0, len(order), BATCH):
                idx = order[batch:batch + BATCH]
                optimizer.zero_grad()
                loss = poisson_core(model(x[idx]), y[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                optimizer.step()
        model.eval()
        with torch.inference_mode():
            mu_val = model(x[validation])
            val_loss = float(poisson_core(mu_val, y[validation]))
            full_val_loss = float(poisson_full(mu_val, y[validation]))
        history.append({"epoch": epoch, "validation_core_nll": val_loss, "validation_nll": full_val_loss})
        if val_loss < best_loss - MIN_DELTA:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            bad += 1
        if bad >= PATIENCE:
            break
    assert best_epoch >= 0
    model.load_state_dict(best)
    with torch.inference_mode():
        replayed_val = float(poisson_core(model(x[validation]), y[validation]))
        predictions = model(x).numpy().astype(np.float64)
    assert replayed_val == best_loss
    assert (predictions > 0).all() and np.isfinite(predictions).all()
    return predictions, best, initial_hash, best_epoch, history


def score(mu, observed):
    p0 = np.exp(-mu)
    p1 = mu * p0
    p_any = -np.expm1(-mu)
    p_multi = np.clip(p_any - p1, 0, 1)
    log_factorial = np.array([math.lgamma(n + 1) for n in observed])
    return {
        "poisson_nll": mu - observed * np.log(mu) + log_factorial,
        "brier_any": (p_any - (observed >= 1)) ** 2,
        "brier_multiple": (p_multi - (observed >= 2)) ** 2,
        "brier_012plus": (p0 - (observed == 0)) ** 2 + (p1 - (observed == 1)) ** 2
        + (p_multi - (observed >= 2)) ** 2,
    }, p_any, p_multi


def intervals(dates, delta, selected):
    index = dates[selected]
    delta = delta[selected]
    labels = np.array([day[:7] for day in index])
    months = np.unique(labels)
    sizes = np.array([np.sum(labels == month) for month in months])
    totals = np.array([delta[labels == month].sum() for month in months])
    draw = np.random.default_rng(6306).integers(len(months), size=(10000, len(months)))
    samples = totals[draw].sum(1) / sizes[draw].sum(1)
    return float(delta.mean()), *np.quantile(samples, [.025, .975]).tolist()


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = (Path(__file__), FEATURES, CATALOG, MEMORY, STRICT, UPSTREAM_HEAD)
    hashes = {str(path): sha(path) for path in sources}
    dates, splits, y, strict, designs = prepare()
    train = np.flatnonzero(splits == "train")
    validation = np.flatnonzero(splits == "validation")
    cohorts = {"validation": splits == "validation", "catalog_383": splits == "evaluation", "strict_254": strict}
    OUT.mkdir(exist_ok=True)
    write_json(OUT / "protocol.json", {
        "arms": {ACTUAL: "includes D0 channels 114:124", LAGGED: "D-2 source for channels 114:124"},
        "input_slots": {"0": "pre-update log1p 60-day C+D memory through D-1",
                        "1:96": "unused, zero", "96:114": "lagged D-1 through D-9 AB/CD",
                        "114:124": "geometry/advance/production-state channel means",
                        "124:134": "already lagged D-8 through D-2 mining summaries"},
        "excluded_training_dates": ["2020-02-23", "2020-02-24"],
        "normalization": "Parent H affine training scale is inherited; all active slots are restandardized per arm on identical 676 chronologically prior training dates. Constant columns are set to zero.",
        "seeds": SEEDS, "validation_rule": "minimum Poisson core NLL, epoch zero included and 1e-7 minimum improvement",
        "optimizer": {"type": "AdamW", "lr": 1e-3, "weight_decay": 1e-4, "batch": BATCH,
                      "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "gradient_clip": 5},
        "calibration": "multiply each selected per-seed output by sum validation labels / sum validation predicted means",
        "cohorts": {name: {"days": int(mask.sum()), "events": int(y[mask].sum())} for name, mask in cohorts.items()},
        "limitations": {"clock": "D-2 report availability assumed, not verified",
                        "evaluation": "historical replay, prior viewed dates; 383-day catalogue includes uncertified zeros, strict 254 requires any target-day catalog entry"},
        "source_sha256": hashes,
    })

    predictions, daily, summary, pair, training, traces = {}, [], [], [], [], []
    norms = {}
    initial_hashes = {}
    for arm, design in designs.items():
        scaled, norms[arm] = standardize(design, train)
        for seed in SEEDS:
            mu, state, init, epoch, history = fit(scaled, y, train, validation, seed)
            assert initial_hashes.setdefault(seed, init) == init
            scale = float(y[validation].sum() / mu[validation].sum())
            predictions[arm, "raw", seed] = mu
            predictions[arm, "calibrated", seed] = mu * scale
            torch.save({"model": state, "arm": arm, "seed": seed, "best_epoch": epoch, "validation_scale": scale},
                       OUT / f"{arm}_seed{seed}.pt")
            training.append({"arm": arm, "seed": seed, "best_epoch": epoch, "final_epoch": history[-1]["epoch"],
                             "validation_nll": history[epoch]["validation_nll"], "validation_scale": scale,
                             "initial_state_sha256": init, "selected_state_sha256": state_hash(state)})
            traces.extend({"arm": arm, "seed": seed, **row} for row in history)
        for form in ("raw", "calibrated"):
            predictions[arm, form, "mean_mu"] = np.mean([predictions[arm, form, seed] for seed in SEEDS], axis=0)
    for (arm, form, seed), mu in predictions.items():
        scores, p_any, p_multi = score(mu, y)
        for idx, day in enumerate(dates):
            daily.append({"arm": arm, "form": form, "seed": seed, "date": day, "split": splits[idx],
                          "strict_254": int(strict[idx]), "observed_cd": y[idx], "mu": mu[idx],
                          "p_any": p_any[idx], "p_multi": p_multi[idx],
                          **{name: values[idx] for name, values in scores.items()}})
        for name, mask in cohorts.items():
            summary.append({"arm": arm, "form": form, "seed": seed, "cohort": name,
                            "days": int(mask.sum()), "observed_cd": int(y[mask].sum()),
                            "predicted_cd": float(mu[mask].sum()),
                            **{metric: float(values[mask].mean()) for metric, values in scores.items()}})
    for form in ("raw", "calibrated"):
        for seed in (*SEEDS, "mean_mu"):
            a = score(predictions[ACTUAL, form, seed], y)[0]
            b = score(predictions[LAGGED, form, seed], y)[0]
            for cohort, mask in cohorts.items():
                for name in SCORE_NAMES:
                    delta, low, high = intervals(dates, b[name] - a[name], mask)
                    pair.append({"contrast": f"{LAGGED}-{ACTUAL}", "form": form, "seed": seed, "cohort": cohort,
                                 "metric": name, "days": int(mask.sum()), "delta": delta, "lo95": low, "hi95": high})
    assert hashes == {str(path): sha(path) for path in sources}
    write_json(OUT / "normalization.json", norms)
    write_rows(OUT / "training.csv", training)
    write_rows(OUT / "epoch_history.csv", traces)
    write_rows(OUT / "daily.csv", daily)
    write_rows(OUT / "scores.csv", summary)
    write_rows(OUT / "paired_month_bootstrap.csv", pair)


if __name__ == "__main__":
    run()
