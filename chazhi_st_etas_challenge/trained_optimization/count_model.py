"""Train causal neural count extensions on the same archive used by the Route 3 challenge."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammaln
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
CHALLENGE = ROOT.parent
SOURCE = CHALLENGE.parent / "chazhi_st_event_process"
V5 = SOURCE / "results/v5_end_to_end"
OUT = ROOT / "count"
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(V5))
from catalog import load_site
from windows import load_windows


SEEDS = (42, 43, 44)
EPOCHS = 180
CHECKS = (0, 5, 10, 20, 35, 60, 100, 140, 180)
HALF_LIVES = (0.5, 4.0)
WEIGHT_DECAYS = (0.02, 0.15)
EXPECTED = {"6306": (433, 415, 119, 33), "1208": (241, 83, 31, 56)}


def hashes(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def build_inputs(times, energy, mining, stop):
    """Read only strictly pre-issue events for each day's predictors."""
    all_count = np.bincount(times.astype(int), minlength=stop)
    high_count = np.bincount(times[energy >= 10000].astype(int), minlength=stop)
    times_end = np.searchsorted(times, np.arange(stop), side="left")
    times_start = np.searchsorted(times, np.arange(stop) - 9, side="left")
    padded_low = np.r_[np.zeros(9), (all_count - high_count)[:stop]]
    padded_high = np.r_[np.zeros(9), high_count[:stop]]
    long = 0.0
    features, anchor = [], []
    for day in range(stop):
        a, b = times_start[day], times_end[day]
        lag = day - times[a:b]
        marks = energy[a:b]
        high = marks >= 10000
        low = ~high
        short_log = [np.log1p(np.exp(-np.log(2.0) * lag[mask] / scale).sum())
                     for scale in (0.125, 0.5, 2.0, 4.0) for mask in (low, high)]
        p_mark = np.minimum(np.log1p(marks / 10000), 5.0)
        weighted = [np.log1p(np.dot(np.exp(-np.log(2.0) * lag / scale), p_mark)) for scale in (0.5, 2.0)]
        summary = np.r_[np.log1p(padded_low[day:day+9]), np.log1p(padded_high[day:day+9]),
                        np.log1p(long), np.log1p(np.maximum(mining[day], 0)),
                        short_log, weighted]
        features.append(summary)
        anchor.append([0.06 + np.exp(-np.log(2.0) * lag[high] / scale).sum() /
                       (scale / np.log(2.0) * -np.expm1(-9 * np.log(2.0) / scale)) for scale in HALF_LIVES])
        long = long * np.exp(-1.0 / 60.0) + high_count[day]
    return np.asarray(features), np.asarray(anchor), high_count[:stop]


def normalize(features, fit):
    median = np.nanmedian(features[fit], axis=0)
    median = np.where(np.isfinite(median), median, 0.0)
    features = np.where(np.isfinite(features), features, median)
    scale = np.std(features[fit], axis=0)
    scale = np.where(scale > 1e-8, scale, 1.0)
    return np.clip((features - median) / scale, -5, 5), median, scale


class CountNet(nn.Module):
    """An HM-like neural head or a learnable correction of recent daily activity."""

    def __init__(self, inputs, anchored):
        super().__init__()
        self.anchored = anchored
        self.hidden = nn.Sequential(nn.Linear(inputs, 24), nn.SiLU(), nn.Linear(24, 1))
        nn.init.zeros_(self.hidden[-1].weight)
        nn.init.zeros_(self.hidden[-1].bias)

    def forward(self, features, anchor):
        value = self.hidden(features).squeeze(-1)
        if self.anchored:
            return anchor * torch.exp(2 * torch.tanh(value / 2))
        return torch.nn.functional.softplus(value) + 1e-6


def site_arrays(site, fit_only):
    stop = int(np.flatnonzero(site.split == "validation")[-1]) + 1 if fit_only else len(site.dates)
    end = np.searchsorted(site.times, stop, side="left")
    x, anchors, truth = build_inputs(site.times[:end], site.energy_j[:end], site.mining, stop)
    eligible = site.strict[:stop]
    fit = eligible & (site.split[:stop] == "train")
    validation = eligible & (site.split[:stop] == "validation")
    observed = (int(fit.sum()), int(truth[fit].sum()), int(validation.sum()), int(truth[validation].sum()))
    if observed != EXPECTED[site.name]:
        raise ValueError(f"Wrong training/validation support for {site.name}: {observed}")
    return x, anchors, truth, fit, validation


def mean_nll(rate, truth):
    return float(np.mean(rate - truth * np.log(rate) + gammaln(truth + 1)))


def fit_site(site):
    raw_x, anchors, truth, fit, validation = site_arrays(site, True)
    standard, median, scale = normalize(raw_x, fit)
    # Daily HM input plus pre-issue information from exact event times.
    features = {
        "daily": standard[:, :22],
        "exact": standard,
    }
    specification = [(kind, index, weight) for kind in ("daily", "exact")
                     for index in (-1, 0, 1) for weight in WEIGHT_DECAYS
                     if kind == "exact" or index == -1]
    fit_target = torch.tensor(truth[fit], dtype=torch.float64)
    matrices, winners, report = {}, {}, []
    for kind, index, decay in specification:
        tag = f"{kind}_anchor{index}_l2{decay}"
        x = torch.from_numpy(features[kind])
        available = torch.from_numpy(anchors[:, index]) if index >= 0 else torch.ones(len(x), dtype=x.dtype)
        models_at_epochs = {epoch: [] for epoch in CHECKS}
        prediction_at_epochs = {epoch: [] for epoch in CHECKS}
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = CountNet(x.shape[1], index >= 0).to(dtype=torch.float64)
            optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
            for epoch in range(EPOCHS + 1):
                if epoch in CHECKS:
                    with torch.no_grad():
                        value = model(x[validation], available[validation]).numpy()
                    prediction_at_epochs[epoch].append(value)
                    models_at_epochs[epoch].append({k: v.detach().clone() for k, v in model.state_dict().items()})
                if epoch == EPOCHS:
                    break
                optimizer.zero_grad(set_to_none=True)
                rate = model(x[fit], available[fit])
                nll = (rate - fit_target * torch.log(rate)).mean()
                penalty = sum(weight.square().mean() for weight in model.parameters())
                (nll + decay * penalty).backward()
                optimizer.step()
        for epoch in CHECKS:
            raw = np.mean(prediction_at_epochs[epoch], axis=0)
            factor = float(truth[validation].sum() / raw.sum())
            cv = (mean_nll(raw, truth[validation]), mean_nll(raw * factor, truth[validation]))
            for calibrated, score in enumerate(cv):
                name = f"{tag}_epoch{epoch}_cal{calibrated}"
                record = {"name": name, "kind": kind, "anchor": index, "decay": decay, "epoch": epoch,
                          "scale": factor if calibrated else 1.0, "validation_nll": score}
                report.append(record)
                key = "overall" if "overall" not in winners or score < winners["overall"]["validation_nll"] else ""
                if key:
                    winners[key] = record
                    matrices[key] = models_at_epochs[epoch]
                if kind not in winners or score < winners[kind]["validation_nll"]:
                    winners[kind] = record
                    matrices[kind] = models_at_epochs[epoch]
    path = OUT / site.name
    path.mkdir(parents=True, exist_ok=True)
    weights = path / "weights.pt"
    torch.save(matrices, weights)
    write_csv(path / "validation_grid.csv", sorted(report, key=lambda row: row["validation_nll"]))
    record = {"site": site.name, "calendar_training_validation_cut": site.dates[len(raw_x) - 1].isoformat(),
              "fit_validation_support": EXPECTED[site.name], "winners": winners,
              "median": median.tolist(), "scale": scale.tolist(), "weights_sha256": hashes(weights),
              "validation_sha256": hashes(path / "validation_grid.csv"), "code_sha256": hashes(Path(__file__)),
              "source_sha256": site.source_hashes}
    write_json(path / "fit_lock.json", record)
    print(site.name, winners, flush=True)


def evaluate(site):
    path = OUT / site.name
    lock = json.loads((path / "fit_lock.json").read_text(encoding="utf-8"))
    for key, target in (("weights_sha256", path / "weights.pt"), ("validation_sha256", path / "validation_grid.csv"),
                        ("code_sha256", Path(__file__))):
        if lock[key] != hashes(target):
            raise ValueError(f"Frozen count artifact changed: {target}")
    if lock["source_sha256"] != site.source_hashes:
        raise ValueError("Source catalogue changed between fit and evaluation")
    weights = torch.load(path / "weights.pt", map_location="cpu", weights_only=True)
    raw, anchors, truth, _, _ = site_arrays(site, False)
    median, scale = np.asarray(lock["median"]), np.asarray(lock["scale"])
    standard = np.clip((np.where(np.isfinite(raw), raw, median) - median) / scale, -5, 5)
    windows, _, _ = load_windows(site)
    records = []
    dates = {day.isoformat(): i for i, day in enumerate(site.dates)}
    # Replaying just before a forecast may not change its predictors.
    for i in (np.flatnonzero(site.split == "validation")[0], np.flatnonzero(site.split == "evaluation")[0]):
        end = np.searchsorted(site.times, i, side="left")
        # Preserve the calendar length here; removal of future events alone must not change day i logits.
        historical, history_anchors, _ = build_inputs(site.times[:end], site.energy_j[:end], site.mining, i+1)
        np.testing.assert_array_equal(raw[i], historical[i])
        np.testing.assert_array_equal(anchors[i], history_anchors[i])
    for key, cfg in lock["winners"].items():
        feature = torch.from_numpy(standard[:, :22] if cfg["kind"] == "daily" else standard)
        anchor = torch.from_numpy(anchors[:, cfg["anchor"]]) if cfg["anchor"] >= 0 else torch.ones(len(feature), dtype=feature.dtype)
        predictions = []
        for state in weights[key]:
            model = CountNet(feature.shape[1], cfg["anchor"] >= 0).to(dtype=torch.float64)
            model.load_state_dict(state)
            with torch.no_grad():
                predictions.append(model(feature, anchor).numpy())
        mean = np.mean(predictions, axis=0) * cfg["scale"]
        for window, truth_rows in windows.items():
            for day, n in truth_rows.items():
                if n != int(truth[dates[day]]):
                    raise ValueError(f"Canonical number differs for {site.name}/{day}")
                records.append({"site": site.name, "window": window, "method": f"optimized_count_{key}",
                                "date": day, "n_cd": n, "mu": mean[dates[day]], "validation_choice": cfg["name"]})
    write_csv(path / "forecasts.csv", records)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    all_scores = []
    for name in EXPECTED:
        site = load_site(name)
        if args.phase == "fit":
            fit_site(site)
        else:
            all_scores.extend(evaluate(site))
    if args.phase == "evaluate":
        write_csv(OUT / "daily_forecasts.csv", all_scores)


if __name__ == "__main__":
    main()
