"""Calibrate a fine-layer list against simultaneous reference boundary scenarios."""

import argparse
import json
from math import ceil

import numpy as np
import pandas as pd

from uncertainty_sets import HERE, cumulative_score, models
from fine_layer import OLD, SHARED, Vertical, digest, effect, npz, raw_labels, replay, stage_events, write_json

SHIFTS = (-5., 0., 5.)
ARM = "v2_quarter"
TARGET = .90


def stage(target, grid, split):
    archive_path = SHARED / "validation_marginals.npz" if split == "validation" else OLD / "probability_marginals.npz"
    forecasts = npz(archive_path)
    events, day = stage_events(target, forecasts, split)
    levels = grid.level
    alternatives = np.column_stack([raw_labels(events.continuous_z.to_numpy(),
                                               levels.top.to_numpy() + delta,
                                               levels.bottom.to_numpy() + delta)
                                    for delta in SHIFTS])
    atom_mass = next(q for name, _, q in models(target, grid, forecasts) if name == ARM)
    prob = atom_mass @ grid.hard
    score = cumulative_score(prob)
    return forecasts["dates"], day, alternatives, score


def calibrate(target, grid):
    _, day, alternatives, score = stage(target, grid, "validation")
    max_error = score[day[:, None], alternatives].max(axis=1)
    rank = ceil((len(alternatives) + 1) * TARGET)
    cutoff = float(np.sort(max_error)[rank - 1]) if rank <= len(alternatives) else 1.
    result = {"shifts_m": SHIFTS, "arm": ARM, "target": TARGET, "known_n_events": len(alternatives),
              "cutoff": cutoff, "rank": rank, "analysis": "Retrospective sensitivity analysis with separate calibrated threshold.",
              "script_sha256": digest(HERE / "boundary_scenarios.py")}
    write_json(HERE / "boundary_set_calibration_lock.json", result)
    print(result, flush=True)


def evaluation(target, grid):
    dates, day, alternatives, score = stage(target, grid, "evaluation")
    lock = json.loads((HERE / "boundary_set_calibration_lock.json").read_text(encoding="utf-8"))
    assert lock["script_sha256"] == digest(HERE / "boundary_scenarios.py")
    fine = json.loads((HERE / "set_calibration_lock.json").read_text(encoding="utf-8"))
    standard = fine["arms"][ARM]["cutoffs"][str(TARGET)]["score"]
    thresholds = {"nominal": standard, "three_boundary": lock["cutoff"]}
    n = np.bincount(day, minlength=len(dates))
    results = {}
    meanings = np.array([*grid.level.layer, "unknown"])
    rows = pd.DataFrame({"date": dates})
    for name, bound in thresholds.items():
        mask = score <= bound
        captured = mask[day[:, None], alternatives]
        simultaneous = captured.all(axis=1)
        daily = np.bincount(day, weights=simultaneous, minlength=len(dates))
        by_case = dict(zip((str(i) for i in SHIFTS), captured.sum(axis=0).tolist()))
        results[name] = {"day_avg_size": float(mask.sum(axis=1).mean()), "hits_by_vertical_shift": by_case,
                         "all_three": int(simultaneous.sum()), "relative": effect(daily, n, dates)}
        rows[f"{name}_list"] = ["|".join(meanings[marked]) for marked in mask]
        rows[f"{name}_size"] = mask.sum(axis=1)
    result = {"lock": lock, "n_days": len(dates), "n_events": len(day), "values": results}
    rows.to_csv(HERE / "daily_boundary_scenarios.csv", index=False, encoding="utf-8-sig")
    write_json(HERE / "boundary_set_evaluation_summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    requested = parser.parse_args().phase
    target = replay.frozen_replay.load_site("6306")
    shape = Vertical.build(target.edges[2])
    if requested == "calibrate":
        calibrate(target, shape)
    else:
        evaluation(target, shape)
