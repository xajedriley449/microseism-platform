"""Matched two-band ConvGRU ablation on the already scored historical cohorts."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import triview as base
import torch


HERE = Path(__file__).resolve().parent
OUT = HERE / "ablation_2bands"
EPISODES = {"episode_2011": HERE.parents[1] / "external_elkcreek_2011",
            "episode_2013": HERE.parent}
METRICS = ("mass_nll_sum", "hit_1", "hit_2p5", "hit_5")
ORIGINAL_PROJECT = base.projections


def collapsed_projections(history):
    collapsed = np.zeros_like(history)
    np.add(history[:, :, 0], history[:, :, 1], out=collapsed[:, :, 0])
    np.add(history[:, :, 2], history[:, :, 3], out=collapsed[:, :, 2])
    return ORIGINAL_PROJECT(collapsed)


def scope_protocol():
    return {
        "design_status": "Post-primary historical attribution; both test cohorts had already been scored.",
        "ablation": "Use the same four-slot architecture. Slot 0 holds A+B, slot 2 holds C+D; slots 1 and 3 are zero.",
        "unchanged": "Days, grid, event counts, architecture, parameters, seeds, optimizer, epochs and validation selection.",
        "primary_delta": "Four-band conditional probability mass NLL per event minus two-band; negative favors four bands.",
        "coverage_delta": "Four-band minus two-band captured event fraction at the identical physical volume.",
        "uncertainty": "Event-weighted paired bootstrap of whole months and 7/14-day blocks; no interval with fewer than two blocks carrying events.",
        "bootstrap_seed": 42,
        "bootstrap_draws": 10000,
        "settings": base.SETTINGS,
        "source_sha256": {str(path.relative_to(HERE)): base.sha(path) for path in (
            Path(__file__), HERE / "triview.py",
            *(HERE / episode / name for episode in EPISODES
              for name in ("frozen.json", "test_daily.csv", "neural_fields.npz")),
        )},
    }


def read_daily(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired(episode):
    original = read_daily(HERE / episode / "test_daily.csv")
    ablation = read_daily(OUT / episode / "test_daily.csv")
    dates = np.array([row["date"] for row in original], dtype="datetime64[D]")
    counts = np.array([int(row["n_events"]) for row in original])
    if ([(row["date"], row["n_events"]) for row in original]
        != [(row["date"], row["n_events"]) for row in ablation]):
        raise ValueError(f"Different target dates or counts for {episode}")
    if any(left[key] != right[key] for left, right in zip(original, ablation, strict=True)
           for key in ("actual_budget_1", "actual_budget_2p5", "actual_budget_5")):
        raise ValueError(f"Different realized volumes for {episode}")
    left = np.array([[float(row[key]) for key in METRICS] for row in original])
    right = np.array([[float(row[key]) for key in METRICS] for row in ablation])
    delta = left - right
    rows = [{"date": str(day), "n_events": int(n), **{f"delta_{key}": float(value)
             for key, value in zip(METRICS, differences, strict=True)}}
            for day, n, differences in zip(dates, counts, delta, strict=True)]
    base.write_rows(OUT / episode / "paired_daily.csv", rows)

    intervals = []
    span = dates.astype(int) - dates[0].astype(int)
    groups = {"7_day": span // 7, "14_day": span // 14, "calendar_month": dates.astype("datetime64[M]")}
    for name, labels in groups.items():
        _, index = np.unique(labels, return_inverse=True)
        event_weight = np.bincount(index, weights=counts)
        n_blocks = len(event_weight)
        positive = int(np.count_nonzero(event_weight))
        interval = [(None, None)] * len(METRICS)
        if positive >= 2:
            sums = np.stack([np.bincount(index, weights=x) for x in delta.T], axis=1)
            draws = np.random.default_rng(42).integers(0, n_blocks, (10000, n_blocks))
            denom = event_weight[draws].sum(1)
            draws = draws[denom > 0]
            interval = np.quantile(sums[draws].sum(1) / denom[denom > 0, None], [0.025, 0.975], axis=0).T
        for i, metric in enumerate(METRICS):
            low, high = interval[i]
            intervals.append({"episode": episode, "metric": metric, "blocks": name,
                              "n_blocks": n_blocks, "n_positive_blocks": positive, "n_events": int(counts.sum()),
                              "four_band": float(left[:, i].sum() / counts.sum()),
                              "two_band": float(right[:, i].sum() / counts.sum()),
                              "four_minus_two": float(delta[:, i].sum() / counts.sum()),
                              "q025": low, "q975": high})
    return intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    protocol_file = OUT / "scope_protocol.json"
    protocol = scope_protocol()
    if args.stage == "fit" and not protocol_file.exists():
        base.json_file(protocol_file, protocol)
    elif json.loads(protocol_file.read_text(encoding="utf-8")) != protocol:
        raise ValueError("Changed ablation protocol or frozen four-band source artifacts")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    base.projections = collapsed_projections
    if args.stage == "fit":
        for episode, source in EPISODES.items():
            path = OUT / episode
            path.mkdir(exist_ok=True)
            if not (path / "frozen.json").exists():
                base.fit(source, path, device)
        return
    if not all((OUT / episode / "frozen.json").is_file() for episode in EPISODES):
        raise ValueError("Freeze both ablation fits before opening their test archives")
    results = []
    for episode, source in EPISODES.items():
        base.score(source, OUT / episode, device)
        results.extend(paired(episode))
    base.write_rows(OUT / "paired_intervals.csv", results)


if __name__ == "__main__":
    main()
