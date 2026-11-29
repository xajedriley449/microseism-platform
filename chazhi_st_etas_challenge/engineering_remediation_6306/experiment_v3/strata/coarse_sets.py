"""Apply the same decision rules to audited seven-hole coal-relative height bands."""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from uncertainty_sets import HERE, LEVELS, calibration, cumulative_score, top_holdout
from fine_layer import effect, npz, digest, write_json

OLDER = HERE.parents[1] / "strata"
V1_SHARED = HERE.parents[1] / "shared"
sys.path.insert(0, str(OLDER))
from coal_relative import LABELS

ARMS = {"Route3": "reference_0.0", "e20": "corrected_0.0"}
CALIBRATION = OLDER / "coal_validation_probabilities.npz"
DAILY = OLDER / "coal_evaluation_probabilities.npz"


def calibrate():
    pack = npz(CALIBRATION)
    obs = pack["event_label_0.0"]
    result = {key: calibration(pack[name][pack["event_day"]], obs) for key, name in ARMS.items()}
    lock = {"sha256": digest(CALIBRATION), "script_sha256": digest(HERE / "coarse_sets.py"),
            "n_days": len(pack["dates"]), "n_events": len(obs), "arm": result}
    write_json(HERE / "coarse_calibration_lock.json", lock)
    print(json.dumps(lock, indent=2), flush=True)


def holdout():
    lock = json.loads((HERE / "coarse_calibration_lock.json").read_text(encoding="utf-8"))
    assert lock["sha256"] == digest(CALIBRATION) and lock["script_sha256"] == digest(HERE / "coarse_sets.py")
    pack = npz(DAILY)
    days = pack["dates"]
    event_day = pack["event_day"]
    obs = pack["event_label_0.0"]
    known = obs < len(LABELS) - 1
    total = np.bincount(event_day, minlength=len(days))
    joint = {}
    tables = []
    comparisons = {}
    for key, target in ARMS.items():
        prob = pack[target]
        score = cumulative_score(prob)
        selected = lock["arm"][key]["unique_layer_threshold"]
        out = {"unique_layer": top_holdout(prob[event_day], obs, selected), "coverage": {}}
        frame = pd.DataFrame({"date": days, "configuration": key,
                              "top_band": np.take(LABELS, prob.argmax(axis=1)), "top_probability": prob.max(axis=1)})
        for j, layer in enumerate(LABELS):
            frame[f"prob_{layer}"] = prob[:, j]
        for nominal in LEVELS:
            cut = lock["arm"][key]["cutoffs"][str(nominal)]["score"]
            for case, threshold in (("raw", nominal), ("calibrated", cut)):
                within = score <= threshold
                captured = within[event_day, obs]
                sizes = within.sum(axis=1)
                hits = np.bincount(event_day, weights=captured, minlength=len(days))
                arm_key = f"{case}_{nominal:g}"
                comparisons[(key, arm_key)] = hits
                out["coverage"][arm_key] = {"threshold": threshold, "hit": int(captured.sum()),
                                             "n_events": len(obs), "hit_known": int(captured[known].sum()),
                                             "n_events_known": int(known.sum()),
                                             "size_unknown_included_by_day": float(sizes.mean()),
                                             "size_known_geology_only_by_day": float(within[:, :-1].sum(axis=1).mean()),
                                             "coverage": effect(hits, total, days)}
                if case == "calibrated":
                    frame[f"calibrated_{int(nominal * 100)}"] = [
                        "|".join(LABELS[j] for j in np.flatnonzero(row)) for row in within]
                    frame[f"candidates_{int(nominal * 100)}"] = sizes
        tables.append(frame)
        joint[key] = out
    pair = {}
    for label in ("raw_0.8", "raw_0.9", "calibrated_0.8", "calibrated_0.9"):
        pair[label] = effect(comparisons[("e20", label)] - comparisons[("Route3", label)], total, days)
    pd.concat(tables).to_csv(HERE / "daily_candidate_coal_bands.csv", encoding="utf-8-sig", index=False)
    write_json(HERE / "coarse_set_evaluation_summary.json", {"arms": joint, "coverage_e20_minus_route3": pair})
    print(json.dumps(joint, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    if parser.parse_args().phase == "calibrate":
        calibrate()
    else:
        holdout()
