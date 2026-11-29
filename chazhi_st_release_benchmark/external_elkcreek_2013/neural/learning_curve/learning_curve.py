"""Run a predeclared supervision-day sensitivity on the two existing Elk Creek replays."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np


OUT = Path(__file__).resolve().parent
NEURAL = OUT.parent
ARCHIVES = NEURAL.parents[1]
sys.path.insert(0, str(NEURAL))

import triview as base
import torch


EPISODES = {name: ARCHIVES / f"external_elkcreek_{name}" for name in ("2011", "2013")}
BUDGETS = {"p125": 0.125, "p250": 0.25, "p500": 0.50, "p1000": 1.0}
DRAW_SEED = 271828
BLOCK_SEED = 42
BLOCK_DRAWS = 10000
METRICS = ("mass_nll_sum", "hit_1", "hit_2p5", "hit_5")
DEVICE = torch.device("cpu")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def old_fit(episode):
    return NEURAL / f"episode_{episode}"


def labels_for_budgets(data):
    counts = data.counts.reshape(len(data.date), -1).sum(axis=1)
    ids = np.flatnonzero((data.split == "train") & (counts > 0))
    rng = np.random.default_rng(DRAW_SEED)
    months = np.array([date[:7] for date in data.date[ids]])
    priority = []
    for month in np.unique(months):
        selected = rng.permutation(ids[months == month])
        random_ties = rng.random(len(selected))
        priority.extend(((index + 0.5) / len(selected), tie, int(day))
                        for index, (day, tie) in enumerate(zip(selected, random_ties, strict=True)))
    ranked = [day for _, _, day in sorted(priority)]
    outputs = {}
    for name, fraction in BUDGETS.items():
        selected = sorted(ranked[:math.ceil(len(ids) * fraction)])
        outputs[name] = {"positive_days": len(selected), "events": int(counts[selected].sum()),
                         "label_dates": data.date[selected].tolist(),
                         "by_month": {month: sum(data.date[day].startswith(month) for day in selected)
                                      for month in np.unique(months)}}
    return outputs


def make_protocol(development):
    episodes = {}
    for name, source in EPISODES.items():
        checked = old_fit(name)
        selection_path = source / "matched_comparison/validation_selection.json"
        selection = read_json(selection_path)
        frozen = read_json(checked / "frozen.json")
        files = (source / "development.npz", selection_path, checked / "frozen.json",
                 checked / "protocol.json", *(checked / row["checkpoint"] for row in frozen["checkpoints"]))
        episodes[name] = {"budgets": labels_for_budgets(development[name]),
                          "fixed_simple_arm": selection["simple_reference"],
                          "sources": {str(path): base.sha(path) for path in files}}
    return {
        "status": "Historical supervision sensitivity, frozen before reduced-budget model fitting and scoring.",
        "sample": "Within each training month use a fixed permutation of days bearing C+D events. Interleave monthly orders by their midpoint rank fractions, breaking ties with the seeded generator. Use nested prefixes; retain all prior archive history as input.",
        "fixed_validation": "Original validation dates and labels, shared across all budgets.",
        "full_budget": "Reuse archived CUDA-trained three-seed fields and scores; derive per-seed CPU scores from the original validation-locked weights.",
        "scores": "Earlier-tested dates, event-weighted conditional spatial mass NLL, and 1%/2.5%/5% physical budget hits. Score paired to grid_band, grid_unweighted, validation-locked simple, and full labels. Positive NLL differences favor the reference.",
        "limits": "Optimizer and epoch caps unchanged, step counts fall with fewer labeled days. Validation labels and unlabeled historical inputs remain available. Same mine, two previously scored histories.",
        "episodes": episodes, "budgets": BUDGETS, "draw_seed": DRAW_SEED,
        "bootstrap_seed": BLOCK_SEED, "bootstrap_draws": BLOCK_DRAWS, "settings": base.SETTINGS,
        "source_sha256": {str(path.name): base.sha(path) for path in (Path(__file__), NEURAL / "triview.py")},
    }


def fit_episode(episode, data, episode_protocol):
    for budget, record in episode_protocol["budgets"].items():
        if budget == "p1000":
            continue
        directory = OUT / episode / budget
        directory.mkdir(parents=True, exist_ok=True)
        frozen = directory / "frozen.json"
        if frozen.exists():
            continue
        mask = data.split.copy()
        mask[(mask == "train") & ~np.isin(data.date, record["label_dates"])] = "masked"
        limited = base.Cohort(data.date, mask, data.views, data.counts)
        runs, curves = [], []
        for seed in base.SETTINGS["seeds"]:
            run, curve = base.fit_seed(limited, DEVICE, seed, directory)
            run["optimizer_steps"] = curve[-1]["epoch"] * math.ceil(record["positive_days"] / base.SETTINGS["batch"])
            runs.append(run)
            curves.extend(curve)
        base.write_rows(directory / "fit_curve.csv", curves)
        base.json_file(frozen, {"runs": runs, "budget": record, "protocol_sha256": base.sha(OUT / "protocol.json")})
        print(f"Fit sealed for {episode} {budget} ({record['positive_days']} days, {record['events']} events)", flush=True)


def select_fields(path, method, dates):
    with np.load(path, allow_pickle=False) as archive:
        keys = {day: i for i, day in enumerate(archive["dates"].astype(str))}
        field = archive[method][[keys[date] for date in dates]].astype(np.float64)
    sums = field.sum(axis=(1, 2, 3), keepdims=True)
    if field.shape != (len(dates), *base.GRID) or np.any(field <= 0) or not np.allclose(sums, 1, atol=1e-6, rtol=0):
        raise ValueError(f"Invalid spatial field in {path} for {method}")
    return field / sums


def score_models(test, episode, protocol):
    tensor_views, _ = base.tensor_data(test, DEVICE)
    ids = torch.arange(len(test.date), device=DEVICE)
    output_rows, ensembles = [], {}
    for budget, record in protocol["budgets"].items():
        print(f"CPU scoring {episode} {budget}", flush=True)
        archived = budget == "p1000"
        directory = old_fit(episode) if archived else OUT / episode / budget
        frozen = read_json(directory / "frozen.json")
        if not archived and (frozen["budget"] != record or frozen["protocol_sha256"] != base.sha(OUT / "protocol.json")):
            raise ValueError(f"The fitted label mask does not match {episode} {budget}")
        checkpoints = frozen["checkpoints" if archived else "runs"]
        avg = np.zeros((len(test.date), *base.GRID), dtype=float)
        for ck in checkpoints:
            archive = directory / ck["checkpoint"]
            if base.sha(archive) != ck["sha256"]:
                raise ValueError(f"Checkpoint changed: {archive}")
            model = base.TriView().to(DEVICE)
            model.load_state_dict(torch.load(archive, map_location=DEVICE, weights_only=True))
            p = base.prediction(model, tensor_views, ids)
            avg += p.astype(np.float64) / len(checkpoints)
            for row in base.day_scores(test.date, "test", test.counts, p):
                output_rows.append({"budget": budget, "seed": ck["seed"], "positive_train_days": record["positive_days"],
                                    "train_events": record["events"], **row})
        if archived:
            fields = select_fields(directory / "neural_fields.npz", "triview", test.date)
            if float(np.max(np.abs(fields - avg))) > 1e-5:
                raise ValueError("Original archive differs materially from CPU recomputation")
        else:
            fields = avg / avg.sum(axis=(1, 2, 3), keepdims=True)
        ensembles[budget] = base.day_scores(test.date, "test", test.counts, fields)
        for row in ensembles[budget]:
            output_rows.append({"budget": budget, "seed": "ensemble", "positive_train_days": record["positive_days"],
                                "train_events": record["events"], **row})
    base.write_rows(OUT / episode / "test_daily.csv", output_rows)
    return ensembles


def paired_intervals(test, ensembles, reference):
    event_counts = test.counts.reshape(len(test.date), -1).sum(axis=1)
    if not event_counts.sum():
        raise ValueError("No recorded target events in test scores")
    time = test.date.astype("datetime64[D]").astype(int)
    time = time - time[0]
    block_labels = {"7_day": time // 7, "14_day": time // 14,
                    "calendar_month": test.date.astype("datetime64[M]")}
    intervals = []
    for budget, forecast in ensembles.items():
        candidate = np.array([[row[key] for key in METRICS] for row in forecast])
        for reference_name, ref in reference.items():
            comparison = np.array([[row[key] for key in METRICS] for row in ref])
            delta = candidate - comparison
            for label, ids in block_labels.items():
                _, index = np.unique(ids, return_inverse=True)
                counts = np.bincount(index, weights=event_counts)
                n_blocks = len(counts)
                n_positive = int(np.count_nonzero(counts))
                ci = [(None, None)] * len(METRICS)
                if n_positive >= 2:
                    totals = np.stack([np.bincount(index, weights=value) for value in delta.T], axis=1)
                    sample = np.random.default_rng(BLOCK_SEED).integers(0, n_blocks, (BLOCK_DRAWS, n_blocks))
                    denom = counts[sample].sum(axis=1)
                    draws = totals[sample[denom > 0]].sum(axis=1) / denom[denom > 0, None]
                    ci = np.quantile(draws, (0.025, 0.975), axis=0).T
                for i, metric in enumerate(METRICS):
                    low, high = ci[i]
                    intervals.append({"budget": budget, "reference": reference_name, "metric": metric,
                                      "blocks": label, "n_blocks": n_blocks, "n_positive_blocks": n_positive,
                                      "events": int(event_counts.sum()),
                                      "candidate_per_event": float(candidate[:, i].sum() / event_counts.sum()),
                                      "reference_per_event": float(comparison[:, i].sum() / event_counts.sum()),
                                      "delta_per_event": float(delta[:, i].sum() / event_counts.sum()),
                                      "q025": low, "q975": high})
    return intervals


def score_episode(episode, source, protocol):
    data_path = source / "test.npz"
    test = base.load_data(data_path, development=False)
    if min(test.date) <= read_json(old_fit(episode) / "frozen.json")["last_validation_date"]:
        raise ValueError("The test cohort overlaps validation")
    ensembles = score_models(test, episode, protocol)
    grid = source / "grid_fields.npz"
    benchmark_arms = {"grid_band": "grid_band", "grid_unweighted": "grid_unweighted",
                      f"best_simple__{protocol['fixed_simple_arm']}": protocol["fixed_simple_arm"]}
    reference = {label: base.day_scores(test.date, "test", test.counts, select_fields(grid, model, test.date))
                 for label, model in benchmark_arms.items()}
    reference["full_labels"] = ensembles["p1000"]
    base.write_rows(OUT / episode / "paired_intervals.csv", paired_intervals(test, ensembles, reference))
    base.json_file(OUT / episode / "test_audit.json", {"test_sha256": base.sha(data_path), "grid_sha256": base.sha(grid),
                  "frozen_protocol_sha256": base.sha(OUT / "protocol.json"), "n_test_days": len(test.date),
                  "test_events": int(test.counts.sum()), "first_day": min(test.date), "last_day": max(test.date)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    development = {name: base.load_data(source / "development.npz", development=True)
                   for name, source in EPISODES.items()}
    protocol = make_protocol(development)
    lock = OUT / "protocol.json"
    if args.stage == "fit" and not lock.exists():
        base.json_file(lock, protocol)
    elif read_json(lock) != protocol:
        raise ValueError("Changed learning-curve protocol or development sources")
    if args.stage == "fit":
        for episode, data in development.items():
            fit_episode(episode, data, protocol["episodes"][episode])
    else:
        for name in EPISODES:
            for budget in BUDGETS:
                if budget != "p1000" and not (OUT / name / budget / "frozen.json").is_file():
                    raise ValueError(f"The fit for {name} {budget} must finish before any test scoring")
        for name, source in EPISODES.items():
            score_episode(name, source, protocol["episodes"][name])


if __name__ == "__main__":
    main()
