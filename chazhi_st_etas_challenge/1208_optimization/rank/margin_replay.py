"""Lock and evaluate a budget-aware spatial mixture for workface 1208."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import date
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "optimization/1208/experiment.py"
SPEC = importlib.util.spec_from_file_location("workface1208_frozen_spatial_replay", SOURCE)
old = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = old
SPEC.loader.exec_module(old)
GRID = ("route3", "geometric_0.25", "margin_0.25_4", "margin_0.5_4", "margin_0.25_16", "margin_0.5_16")
PROTOCOL = {
    "reference": "route3",
    "candidates": GRID,
    "margin": "log_r + strength * max(0, 1 - abs(log_r - log_cutoff) / log(width)) * clip(log_xyz_ms - log_r, -log(4), log(4))",
    "cutoff": "incumbent exact top-1-percent log mass level, equal-volume 5 m grid",
    "likelihood_selection": "minimum mean validation mass NLL, then frozen candidate order",
    "coverage_selection": "maximum validation 1% count among candidates with validation NLL no more than incumbent + 0.03 nats, then NLL and frozen order",
    "validation_events": 56,
    "evaluation_events": 105,
    "protocol_scope": "frozen neural and Route3 source models; no evaluation outcomes used to choose a configuration",
}


def new_source_lock(replay):
    return {
        "frozen_replay": replay.source_lock(),
        "margin_script_sha256": old.sha(Path(__file__)),
        "protocol_sha256": old.sha(HERE / "protocol.json"),
    }


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def candidate_logits(candidate, log_route, log_xyz, relative):
    if candidate == "route3":
        return log_route
    if candidate == "geometric_0.25":
        return torch.lerp(log_route, log_xyz, 0.25)
    _, strength, width = candidate.split("_")
    gate = (1 - relative / math.log(float(width))).clamp_(min=0)
    ratio = (log_xyz - log_route).clamp_(min=-math.log(4.0), max=math.log(4.0))
    return log_route + float(strength) * gate * ratio


def score(replay, split, candidates):
    source = replay.source_rows[split]
    days = sorted({key[0] for key in source})
    gathered = set()
    rows = []
    hit_alignment = 0
    for number, day in enumerate(days, start=1):
        observation = replay.data.days[day]
        if observation.split != split:
            raise ValueError(f"Observation not in declared split: {day}")
        cells = observation.cd_zyx.astype(int)
        coords = tuple(cells.T)
        route = replay.frozen.components(replay.day_index[day], "raw_dynamic").density_field()
        route = torch.as_tensor(np.ascontiguousarray(route.transpose(2, 1, 0)), device=replay.device)
        if route.min().item() <= 0 or abs(route.sum(dtype=torch.float64).item() - 1.0) > 4e-6:
            raise ValueError(f"Invalid positive, normalized probability mass on {day}")
        log_route = route.log_()
        expected = []
        observed_nll = -log_route[coords].cpu().numpy()
        for event, source_row, cell in zip(observation.cd_event_ids, observation.cd_source_rows, cells, strict=True):
            receipt = source[day, event]
            if (int(source_row), tuple(cell)) != (int(receipt["source_row"]), tuple(int(receipt[f"i{axis}"]) for axis in "zyx")):
                raise ValueError(f"Archived coordinates or source row changed: {day}/{event}")
            expected.append(float(receipt["mass_nll"]))
            gathered.add((day, event))
        replay.max_delta["route3"] = max(replay.max_delta["route3"], float(np.max(np.abs(observed_nll - expected))))
        log_xyz = replay.make_field("XYZ_MS", day, observation, coords) if len(candidates) > 1 else None
        numel = log_route.numel()
        budget = math.floor(0.01 * numel)
        cutoff = log_route.flatten().kthvalue(numel - budget + 1).values
        relative = (log_route - cutoff).abs_()
        for candidate in candidates:
            logits = candidate_logits(candidate, log_route, log_xyz, relative)
            ceiling = logits.max()
            log_norm = ceiling.double() + (logits - ceiling).exp_().sum(dtype=torch.float64).log()
            nll = (log_norm - logits[coords].double()).cpu().numpy()
            hits = old.rank_hits(logits, cells)
            for event, mass_nll, (hit1, hit25) in zip(observation.cd_event_ids, nll, hits, strict=True):
                if candidate == "route3" and split == "evaluation":
                    receipt = source[day, event]
                    if (hit1, hit25) != (int(receipt["hit_1"]), int(receipt["hit_2p5"])):
                        raise ValueError(f"Frozen effort disagrees at {day}/{event}")
                    hit_alignment += 1
                rows.append({"split": split, "date": day, "event_id": event, "method": candidate,
                             "mass_nll": float(mass_nll), "hit_1": hit1, "hit_2p5": hit25})
        if number % 10 == 0 or number == len(days):
            print(f"{split}: {number}/{len(days)} dates", flush=True)
    if gathered != set(source) or max(replay.max_delta.values()) > 2e-5:
        raise ValueError(f"Frozen replay identities or event likelihoods changed: {replay.max_delta}")
    if split == "evaluation" and hit_alignment != PROTOCOL["evaluation_events"]:
        raise ValueError("The exact-volume baseline hit count did not reconcile")
    return rows


def comparisons(rows, winners):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row["method"]][row["date"], row["event_id"]] = row
    base = grouped["route3"]
    results = []
    for criterion, candidate in winners.items():
        other = grouped[candidate]
        if set(base) != set(other):
            raise ValueError(f"Unpaired evaluation score for {candidate}")
        keys = sorted(other)
        dates = [date.fromisoformat(day) for day, _ in keys]
        for metric in ("mass_nll", "hit_1", "hit_2p5"):
            delta = np.array([other[key][metric] - base[key][metric] for key in keys])
            stat = {"criterion": criterion, "method": candidate, "reference": "route3", "metric": metric,
                    "events": len(delta), "delta": float(delta.mean()),
                    "newly_hit": int((delta > 0).sum()) if metric.startswith("hit") else None,
                    "newly_missed": int((delta < 0).sum()) if metric.startswith("hit") else None}
            for label, block in (
                ("14d", [day.toordinal() // 14 for day in dates]),
                ("month", [day.year * 12 + day.month for day in dates]),
            ):
                _, inverse = np.unique(block, return_inverse=True)
                weights = np.bincount(inverse)
                sums = np.bincount(inverse, weights=delta)
                draws = np.random.default_rng(1186306).integers(len(weights), size=(5000, len(weights)))
                stat[f"lower_{label}"], stat[f"upper_{label}"] = np.quantile(
                    sums[draws].sum(axis=1) / weights[draws].sum(axis=1), [0.025, 0.975]).tolist()
            results.append(stat)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "validation", "evaluation"), default="all")
    args = parser.parse_args()
    protocol = HERE / "protocol.json"
    if args.stage != "evaluation":
        write_json(protocol, PROTOCOL)
    replay = old.Replay()
    lock_path = HERE / "validation_lock.json"
    scores_path = HERE / "validation_forecasts.csv"
    if args.stage != "evaluation":
        validation = score(replay, "validation", GRID)
        old.save_csv(scores_path, validation)
        table = old.summarize(validation)
        incumbent = next(row for row in table if row["method"] == "route3")
        if any(row["events"] != PROTOCOL["validation_events"] for row in table):
            raise ValueError("All score candidates must use the whole validation split")
        nll = min(table, key=lambda row: (row["mass_nll"], GRID.index(row["method"])))
        allowed = [row for row in table if row["mass_nll"] <= incumbent["mass_nll"] + 0.03]
        coverage = min(allowed, key=lambda row: (-row["hit_1"], row["mass_nll"], GRID.index(row["method"])))
        winners = {"mass_nll": nll["method"], "hit_1": coverage["method"]}
        old.save_csv(HERE / "validation_summary.csv", table)
        write_json(lock_path, {"source_lock": new_source_lock(replay), "validation_sha256": old.sha(scores_path),
                               "winners": winners})
        print(f"Validation winners: {winners}", flush=True)
    if args.stage == "validation":
        return
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    if locked["source_lock"] != new_source_lock(replay) or locked["validation_sha256"] != old.sha(scores_path):
        raise ValueError("Experiment changed after validation selection")
    candidates = tuple(dict.fromkeys(("route3", *locked["winners"].values())))
    rows = score(replay, "evaluation", candidates)
    old.save_csv(HERE / "evaluation_forecasts.csv", rows)
    results = old.summarize(rows)
    old.save_csv(HERE / "evaluation_summary.csv", results)
    old.save_csv(HERE / "evaluation_pairs.csv", comparisons(rows, locked["winners"]))
    write_json(HERE / "replay_audit.json", {"frozen_event_max_nll_discrepancy": replay.max_delta,
                                          "verified_evaluation_incumbent_budget_hits": PROTOCOL["evaluation_events"]})
    print(f"Held-out summary: {results}", flush=True)


if __name__ == "__main__":
    main()
