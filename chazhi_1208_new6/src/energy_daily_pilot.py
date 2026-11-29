"""Matched 1208 next-day C+D cumulative energy pilot on the frozen cohort."""

from collections import defaultdict
from collections.abc import Mapping
import csv
from datetime import date, timedelta
from hashlib import sha256 as digest
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from catalog import ROOT, read_csv, read_json, sha256
from spatial_pilot_data import SpatialPilotData


SEEDS = (42, 43, 44)
SCORED = ("validation", "evaluation")
COUNT_PREDICTIONS = ROOT / "results/new6_count_heads_v1/daily_predictions.csv"
COUNT_SELECTION = COUNT_PREDICTIONS.with_name("selection_count.json")
NATURAL = ("constant_energy", "history9_energy")
FACTOR = ("H0_train_mark", "H0_recent9_mark", "H0_recent60_mark")
SENSITIVITY = "H0_train_C_only_mark"
DIRECT = ("direct_mse", "direct_huber")
ELIGIBLE = NATURAL + FACTOR + DIRECT
PRIOR_EVENTS = 20
MAX_EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-4
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 20260301


def write_atomic(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(f"{path.suffix}.tmp")
    emit(pending)
    pending.replace(path)


def write_json(path, value):
    write_atomic(path, lambda pending: pending.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def write_csv(path, rows):
    def emit(pending):
        with pending.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_atomic(path, emit)


def load_energy(data, energy_by_id):
    daily = {}
    for day, events in data.catalog_days.items():
        energy = []
        for event_id, band in zip(events.event_ids, events.bands, strict=True):
            if band >= 2:
                value = float(energy_by_id[event_id])
                if not math.isfinite(value) or value < 10000 or (value >= 100000) != (band == 3):
                    raise ValueError(f"C+D energy inconsistent with frozen energy band: {event_id}")
                energy.append((value, int(band)))
        daily[day] = energy
    for day, record in data.days.items():
        if len(daily[day]) != record.n_cd:
            raise ValueError(f"Frozen C+D event count and energy rows differ on {day}")
    return daily


def selected_count_rates(data):
    if read_json(COUNT_SELECTION)["selected"] != "H0":
        raise ValueError("The energy pilot requires the previously selected H0 count model")
    rates = defaultdict(dict)
    required = {day: split for split in SCORED for day in data.splits[split]}
    for row in read_csv(COUNT_PREDICTIONS):
        if row["method"] != "H0":
            continue
        day, seed, rate = row["date"], int(row["seed"]), float(row["mu"])
        if (day not in required or row["split"] != required[day] or seed in rates[day]
                or not math.isfinite(rate) or rate < 0 or int(row["n_cd"]) != data.days[day].n_cd):
            raise ValueError(f"Invalid saved H0 prediction for {day} seed {seed}")
        rates[day][seed] = rate
    if set(rates) != set(required) or any(set(rows) != set(SEEDS) for rows in rates.values()):
        raise ValueError("The saved H0 predictions do not cover the entire matched cohort")
    return {day: math.fsum(rates[day][seed] for seed in SEEDS) / len(SEEDS) for day in required}


def prior_days(day, length):
    current = date.fromisoformat(day)
    return tuple((current - timedelta(days=k)).isoformat() for k in range(length, 0, -1))


def prepare_daily(data, daily):
    dates = tuple(sorted(data.days))
    lookup = {day: i for i, day in enumerate(dates)}
    splits = {name: np.array([lookup[day] for day in days], dtype=np.intp) for name, days in data.splits.items()}
    total = {day: math.fsum(value for value, _ in marks) for day, marks in daily.items()}
    target = np.array([total[day] for day in dates], dtype=np.float64)
    train = target[splits["train"]]
    scale = float(np.median(train[train > 0]))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("The training cohort must include positive daily energy")
    raw = np.array([[[len(daily[prior]), total[prior] / scale] for prior in data.days[day].history_days]
                    for day in dates], dtype=np.float64).reshape(len(dates), 18)
    log_input = np.log1p(raw)
    fit = log_input[splits["train"]]
    mean, std = fit.mean(axis=0), fit.std(axis=0)
    varying = np.ptp(fit, axis=0) > 0
    design = np.zeros(log_input.shape, dtype=np.float32)
    design[:, varying] = (log_input[:, varying] - mean[varying]) / std[varying]
    return dates, splits, target, total, scale, design, mean, std


class EnergyHead(nn.Module):
    def __init__(self, start_rate):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(18, 32), nn.SiLU(), nn.Linear(32, 1))
        with torch.no_grad():
            self.layers[-1].weight.zero_()
            self.layers[-1].bias.fill_(math.log(math.expm1(start_rate)))

    def forward(self, inputs):
        return F.softplus(self.layers(inputs).squeeze(-1))


def fit_direct(method, seed, inputs, target, splits, scale, folder, protocol_hash):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = EnergyHead(float(target[splits["train"]].mean()) / scale)
    initial = digest(b"".join(value.detach().contiguous().numpy().tobytes()
                                for value in model.state_dict().values())).hexdigest()
    identity = {"method": method, "seed": seed, "protocol_sha256": protocol_hash, "initial_sha256": initial}
    tag = f"{method}_seed{seed}"
    best_file = folder / "checkpoints" / f"{tag}_best.pt"
    last_file = folder / "checkpoints" / f"{tag}_last.pt"
    history_file = folder / "histories" / f"{tag}.csv"
    train, validation = splits["train"], splits["validation"]
    criterion = F.mse_loss if method == "direct_mse" else F.huber_loss
    target_scaled = torch.tensor(target / scale, dtype=torch.float32)

    def forecast():
        model.eval()
        with torch.no_grad():
            return model(inputs).numpy().astype(np.float64) * scale

    def evaluate():
        model.eval()
        with torch.no_grad():
            value = model(inputs[validation]).numpy().astype(np.float64) * scale
        score = float(np.sqrt(np.mean((value - target[validation]) ** 2)))
        if not math.isfinite(score):
            raise ValueError(f"Non-finite validation RMSE in {tag}")
        return score

    if last_file.exists():
        last = torch.load(last_file, map_location="cpu", weights_only=True)
        best = torch.load(best_file, map_location="cpu", weights_only=True)
        if any(last[k] != v or best[k] != v for k, v in identity.items()) or not history_file.is_file():
            raise ValueError(f"Incompatible saved training files for {tag}")
        model.load_state_dict(best["model"])
        if evaluate() != best["validation_RMSE_j"]:
            raise ValueError(f"Saved checkpoint does not reproduce validation RMSE for {tag}")
        return forecast(), last["report"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_value = evaluate()
    best_epoch = stale = steps = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    history = [{"epoch": 0, "scaled_train_loss": "", "validation_RMSE_j": best_value, "optimizer_steps": 0}]
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        order = np.random.default_rng(seed + epoch).permutation(train)
        objective = 0.0
        for offset in range(0, len(order), BATCH_SIZE):
            batch = order[offset:offset + BATCH_SIZE]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs[batch]), target_scaled[batch])
            if not bool(torch.isfinite(loss)):
                raise ValueError(f"Non-finite training objective for {tag}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            objective += float(loss.detach()) * len(batch)
            steps += 1
        value = evaluate()
        history.append({"epoch": epoch, "scaled_train_loss": objective / len(train),
                        "validation_RMSE_j": value, "optimizer_steps": steps})
        if value < best_value - 1e-7:
            best_value, best_epoch, stale = value, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= PATIENCE:
            break

    report = {**identity, "best_epoch": best_epoch, "last_epoch": epoch, "validation_RMSE_j": best_value,
              "optimizer_steps": steps, "best_path": best_file.relative_to(folder).as_posix(),
              "last_path": last_file.relative_to(folder).as_posix()}
    last = {**identity, "epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "report": report}
    write_atomic(best_file, lambda path: torch.save(
        {**identity, "epoch": best_epoch, "model": best_state, "validation_RMSE_j": best_value}, path
    ))
    write_csv(history_file, history)
    write_atomic(last_file, lambda path: torch.save(last, path))
    model.load_state_dict(best_state)
    if evaluate() != best_value:
        raise ValueError(f"Best checkpoint does not reproduce validation RMSE for {tag}")
    return forecast(), report


def summarize(target, prediction, indices):
    observed = target[indices]
    predicted = prediction[indices]
    error = predicted - observed
    return {"days": len(indices), "MAE_j": float(np.mean(np.abs(error))),
            "RMSE_j": float(np.sqrt(np.mean(error ** 2))), "bias_j": float(np.mean(error)),
            "observed_energy_j": float(observed.sum()), "predicted_energy_j": float(predicted.sum())}


def split_masks(dates, splits, target, daily):
    masks, excluded = {}, {}
    for split in SCORED:
        indices = splits[split]
        active = indices[target[indices] > 0]
        by_total = sorted(active, key=lambda i: (-target[i], dates[i]))[:3]
        by_event = sorted(active, key=lambda i: (-max(e for e, _ in daily[dates[i]]), dates[i]))[:3]
        d_days = [i for i in active if any(band == 3 for _, band in daily[dates[i]])]
        removed = {"exclude_top3_daily_energy": by_total, "exclude_top3_single_event_days": by_event,
                   "exclude_D_days": d_days}
        masks[split] = {"all": indices, "active": active, "zero": indices[target[indices] == 0],
                        **{key: indices[~np.isin(indices, subset)] for key, subset in removed.items()}}
        excluded[split] = {key: [dates[i] for i in subset] for key, subset in removed.items()}
    return masks, excluded


def paired_scores(candidates, target, dates, masks):
    rows = []
    for split in SCORED:
        for subset, indices in masks[split].items():
            if not len(indices):
                continue
            months = sorted({dates[i][:7] for i in indices})
            month_ids = np.array([months.index(dates[i][:7]) for i in indices])
            month_sizes = np.bincount(month_ids)
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            draws = rng.integers(len(months), size=(BOOTSTRAP_REPS, len(months)))
            denominators = month_sizes[draws].sum(axis=1)
            for method, pred in candidates.items():
                for reference in NATURAL:
                    if method == reference:
                        continue
                    errors = np.stack([pred[indices], candidates[reference][indices]]) - target[indices]
                    for metric, losses, aggregate in (("MAE_j", np.abs(errors), lambda x: x),
                                                       ("RMSE_j", errors ** 2, np.sqrt)):
                        actual = aggregate(losses.mean(axis=1))
                        low, high = "", ""
                        if len(months) > 1:
                            totals = np.stack([np.bincount(month_ids, weights=loss) for loss in losses])
                            resampled = aggregate(totals[:, draws].sum(axis=2) / denominators)
                            low, high = map(float, np.quantile(resampled[0] - resampled[1], (0.025, 0.975)))
                        rows.append({"split": split, "subset": subset, "method": method, "reference": reference,
                                     "metric": metric, "delta_j": float(actual[0] - actual[1]), "months": len(months),
                                     "q025_j": low, "q975_j": high})
    return rows


def run_daily(data: SpatialPilotData, energy_by_id: Mapping[str, float], folder: Path) -> dict:
    """Run the six CPU fits and causal daily baselines under the supplied output folder."""
    output = Path(folder) / "daily"
    daily = load_energy(data, energy_by_id)
    dates, splits, target, total, scale, design, mean, std = prepare_daily(data, daily)
    rates = selected_count_rates(data)
    train = splits["train"]
    train_marks = [mark for i in train for mark in daily[dates[i]]]
    plain_mark = float(np.mean([value for value, _ in train_marks]))
    c_mark = float(np.mean([value for value, band in train_marks if band == 2]))
    if not all(math.isfinite(v) and v > 0 for v in (plain_mark, c_mark)):
        raise ValueError("Training C and C+D marks must be positive and finite")
    count_paths = (COUNT_PREDICTIONS, COUNT_SELECTION)
    source_hashes = {path.relative_to(ROOT).as_posix(): sha256(path) for path in count_paths}
    source_hashes.update({f"data/source/{name}": value for name, value in data.checks["source_sha256"].items()})
    protocol = {
        "target": "sum of the canonical C+D event energies per day in J, including zero days",
        "frozen_spatial_config_sha256": data.checks["config_sha256"], "source_sha256": source_hashes,
        "energy_input_sha256": digest(json.dumps(daily, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        "module_sha256": sha256(Path(__file__)), "splits": data.checks["cohort"],
        "eligible_order": ELIGIBLE, "sensitivity_only": SENSITIVITY, "seeds": SEEDS,
        "count_source": COUNT_PREDICTIONS.relative_to(ROOT).as_posix(),
        "count_rate": "arithmetic mean of saved validation-selected H0 seeds 42, 43, and 44",
        "prior_events": PRIOR_EVENTS,
        "recent_mark": "(calendar window past energy + 20 × train mean mark) / (past CD events + 20)",
        "train_mark_j": plain_mark, "train_C_mark_j": c_mark, "train_cd_events": len(train_marks),
        "scale_j": scale, "scale_origin": "median positive daily energy on the 241 training days",
        "features": "D-9 through D-1 total C+D count and summed energy, interleaved by date; log1p(E/scale)",
        "feature_mean_train": mean.tolist(), "feature_std_train": std.tolist(),
        "architecture": "18→32→1 SiLU/softplus CPU; identical seeds/initialization between MSE and Huber",
        "training": {"max_epochs": MAX_EPOCHS, "patience": PATIENCE, "batch_days": BATCH_SIZE,
                     "lr": LR, "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW", "clip_norm": 5.0,
                     "huber_delta_scaled": 1.0, "minimum_epoch": 0, "torch_version": str(torch.__version__)},
        "selection": "smallest validation all-day raw J RMSE, first declared rule if tied; direct arm uses seed mean prediction",
        "bootstrap": {"unit": "calendar month", "draws": BOOTSTRAP_REPS, "seed": BOOTSTRAP_SEED},
    }
    protocol_hash = digest(json.dumps(protocol, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    frozen = output / "daily_protocol.json"
    if frozen.is_file() and read_json(frozen)["sha256"] != protocol_hash:
        raise ValueError("Daily energy protocol differs from the existing output")
    write_json(frozen, {**protocol, "sha256": protocol_hash})

    predictions = {NATURAL[0]: np.full(len(dates), float(target[train].mean())),
                   NATURAL[1]: np.array([np.mean([total[prior] for prior in data.days[day].history_days])
                                         for day in dates])}
    mark_values = {method: np.full(len(dates), np.nan) for method in (*FACTOR, SENSITIVITY)}
    for i, day in enumerate(dates):
        if day not in rates:
            continue
        recent = [[e for prior in prior_days(day, length) for e, _ in daily[prior]] for length in (9, 60)]
        estimates = [plain_mark, *((math.fsum(window) + PRIOR_EVENTS * plain_mark) / (len(window) + PRIOR_EVENTS)
                                    for window in recent), c_mark]
        for method, value in zip(mark_values, estimates, strict=True):
            mark_values[method][i] = value
    rate_array = np.array([rates.get(day, np.nan) for day in dates])
    predictions.update({method: rate_array * values for method, values in mark_values.items()})

    report = []
    by_seed = {}
    inputs = torch.from_numpy(design)
    for seed in SEEDS:
        for method in DIRECT:
            result, fit = fit_direct(method, seed, inputs, target, splits, scale, output, protocol_hash)
            by_seed[method, seed] = result
            report.append(fit)
        if report[-2]["initial_sha256"] != report[-1]["initial_sha256"]:
            raise ValueError(f"MSE and Huber did not share the seed-{seed} initialization")
    predictions.update({method: np.mean([by_seed[method, seed] for seed in SEEDS], axis=0) for method in DIRECT})

    validation = splits["validation"]
    scores = {method: summarize(target, predictions[method], validation)["RMSE_j"] for method in ELIGIBLE}
    ranking = sorted(ELIGIBLE, key=scores.__getitem__)
    selection = {"selection_split": "validation", "metric": "RMSE_j", "selected_method": ranking[0],
                 "selected": ranking[0], "validation_rank": ranking, "validation_RMSE_j": scores,
                 "sensitivity_excluded": [SENSITIVITY], "evaluation_used_for_selection": False}
    write_json(output / "daily_selection.json", selection)
    masks, excluded = split_masks(dates, splits, target, daily)
    selection["excluded_dates_for_sensitivity"] = excluded

    prediction_rows, summaries, sensitivity, seed_metrics = [], [], [], []
    forecasts = {(method, "ensemble" if method in DIRECT else "fixed"): values for method, values in predictions.items()}
    forecasts.update(by_seed)
    for split in SCORED:
        for (method, seed), values in forecasts.items():
            for i in splits[split]:
                day = dates[i]
                prediction_rows.append({"date": day, "split": split, "method": method, "seed": seed,
                                        "n_cd": data.days[day].n_cd, "observed_j": float(target[i]),
                                        "predicted_j": float(values[i]), "eligible": method in ELIGIBLE,
                                        "H0_mu": rates[day] if method in mark_values else "",
                                        "mark_j_per_event": float(mark_values[method][i]) if method in mark_values else ""})
            for subset, indices in masks[split].items():
                if not len(indices):
                    continue
                row = {"split": split, "method": method, "seed": seed, "subset": subset,
                       "eligible": method in ELIGIBLE,
                       "validation_rank": ranking.index(method) + 1 if method in ELIGIBLE else "",
                       **summarize(target, values, indices)}
                if isinstance(seed, int):
                    seed_metrics.append(row)
                elif subset == "all":
                    summaries.append(row)
                else:
                    sensitivity.append(row)
    summaries.sort(key=lambda row: (SCORED.index(row["split"]), row["validation_rank"] or len(ranking) + 1))
    paired = paired_scores(predictions, target, dates, masks)
    for name, rows in (("predictions", prediction_rows), ("metrics", summaries), ("sensitivity", sensitivity),
                       ("metrics_by_seed", seed_metrics), ("paired_month_bootstrap", paired), ("runs", report)):
        write_csv(output / f"daily_{name}.csv", rows)
    write_json(output / "daily_selection.json", selection)
    return {"predictions": prediction_rows, "summaries": summaries, "sensitivity": sensitivity,
            "paired": paired, "selection": selection, "checkpoints": report, "protocol": protocol,
            "count_source": COUNT_PREDICTIONS.relative_to(ROOT).as_posix()}
