"""Join the natural count baselines to validation-selected, frozen spatial fields."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import math
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catalog import read_csv, read_json, sha256
from spatial_pilot_data import load_spatial_pilot
from prepare_inputs import dump, write_csv
from run_daily_count_baseline import metric_summary


SPATIAL = ROOT / "results/new6_spatial_pilot_v1"
OUT = ROOT / "results/new6_factorized_count_baseline_v1"
ARMS = ("XYZ", "XYZ_M", "XYZ_MS")
SEEDS = (42, 43, 44)
METHODS = ("constant", "history9")
SPLITS = ("validation", "evaluation")
EPSILON = 1e-6


def full_count_nll(mu, observed):
    return mu - observed * math.log(mu) + math.lgamma(observed + 1)


def voxel_log_factorial(cells):
    repetitions = Counter(map(tuple, cells))
    return math.fsum(math.lgamma(n + 1) for n in repetitions.values())


def joint_components(mu, cells, mass_nll):
    n = len(cells)
    counts_nll = full_count_nll(mu, n)
    correction = voxel_log_factorial(cells) - math.lgamma(n + 1)
    return counts_nll, correction, counts_nll + mass_nll + correction


def load_frozen_spatial_scores(data):
    keys = {
        (arm, seed, day): set(data.days[day].cd_event_ids)
        for arm in ARMS for seed in SEEDS for split in SPLITS for day in data.splits[split]
    }
    scores = defaultdict(dict)
    volume = math.prod(float(np.diff(data.edges[axis])[0]) for axis in "XYZ")
    for row in read_csv(SPATIAL / "evaluation/event_metrics.csv"):
        if row["view"] != "XYZ" or row["arm"] not in ARMS:
            continue
        day, event = row["date"], row["event_id"]
        key = (row["arm"], int(row["seed"]), day)
        if key not in keys or data.days[day].split != row["split"] or event in scores[key]:
            raise ValueError(f"Unexpected or repeated frozen field score: {key}, {event}")
        scores[key][event] = float(row["density_nll"]) - math.log(volume)
    if any(set(scores[key]) != value for key, value in keys.items()):
        raise ValueError("The frozen XYZ event keys do not match the pilot cohort")
    return {key: math.fsum(scores[key].values()) for key in keys}


def daily_results(data, space):
    fit_mu = sum(data.days[d].n_cd for d in data.splits["train"]) / len(data.splits["train"])
    daily, joint, errors = [], [], []
    for split in SPLITS:
        for day in data.splits[split]:
            cases = data.days[day]
            n = cases.n_cd
            history_mu = len(data.history_zyx(day, "CD")) / 9 + EPSILON
            mus = dict(zip(METHODS, (max(fit_mu, EPSILON), history_mu), strict=True))
            for method, mu in mus.items():
                daily.append({"date": day, "split": split, "method": method,
                              "n_cd": n, "mu": mu, "poisson_nll": full_count_nll(mu, n),
                              "history_first_date": cases.history_days[0],
                              "history_last_date": cases.history_days[-1]})
            expected_delta = full_count_nll(history_mu, n) - full_count_nll(mus["constant"], n)
            for arm in ARMS:
                for seed in SEEDS:
                    mass_nll = space[(arm, seed, day)]
                    paired = []
                    for method, mu in mus.items():
                        count, correction, score = joint_components(mu, cases.cd_zyx, mass_nll)
                        paired.append(score)
                        joint.append({
                            "date": day, "split": split, "count_method": method, "spatial_arm": arm, "seed": seed,
                            "n_cd": n, "mu": mu, "count_poisson_nll": count, "spatial_mass_nll": mass_nll,
                            "factorial_correction": correction, "joint_voxel_poisson_nll": score,
                        })
                    errors.append(abs(paired[1] - paired[0] - expected_delta))
    return daily, joint, fit_mu, max(errors)


def joint_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["split"], row["count_method"], row["spatial_arm"])].append(row)
    return [{
        "split": split, "count_method": method, "spatial_arm": arm,
        "days_per_seed": len(group) // len(SEEDS), "seeds": len(SEEDS),
        **{key: float(np.mean([row[key] for row in group])) for key in
           ("count_poisson_nll", "spatial_mass_nll", "factorial_correction", "joint_voxel_poisson_nll")},
    } for (split, method, arm), group in groups.items()]


def dense_case(data, joint):
    """Independently check one original frozen field against the decomposed score."""
    import torch
    from run_spatial_pilot import ModelInputs, initialize

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for optional frozen-case replay")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    case = next(row for row in joint if row["split"] == "evaluation" and row["count_method"] == "history9"
                and row["spatial_arm"] == "XYZ" and row["seed"] == 42 and row["n_cd"] >= 2)
    source = SPATIAL / "training/checkpoints/XYZ_seed42_best.pt"
    frozen = torch.load(source, map_location="cpu", weights_only=True)
    if frozen["protocol_hash"] != read_json(SPATIAL / "protocol.json")["sha256"]:
        raise ValueError("The example checkpoint protocol differs from the frozen spatial study")
    device = torch.device("cuda")
    model, _ = initialize("XYZ", 42, device)
    model.load_state_dict(frozen["model"])
    batch = ModelInputs(data, device)
    log_p = batch.predict(model.eval(), "XYZ", case["date"])
    expected = np.exp(log_p, dtype=np.float64)
    expected *= case["mu"]
    marginals = [float(expected.sum(axis=axis).sum()) for axis in (0, 1, 2)]
    total = float(expected.sum())
    mass_error = max(abs(total - case["mu"]), *(abs(m - case["mu"]) for m in marginals))
    cells = data.days[case["date"]].cd_zyx
    score = total - math.fsum(math.log(expected[tuple(cell)]) for cell in cells) + voxel_log_factorial(cells)
    score_error = abs(score - case["joint_voxel_poisson_nll"])
    if mass_error > 2e-5 or score_error > 2e-4:
        raise ValueError(f"Frozen field check failed: mass {mass_error}, score {score_error}")
    return {
        "date": case["date"], "n_cd": case["n_cd"], "mu": case["mu"], "lambda_xyz_sum": total,
        "marginal_sums": dict(zip(("XY", "XZ", "YZ"), marginals, strict=True)),
        "mass_max_error": mass_error, "joint_nll_dense": score, "joint_nll_absolute_error": score_error,
        "checkpoint": source.relative_to(ROOT).as_posix(), "checkpoint_sha256": sha256(source),
        "device": torch.cuda.get_device_name(), "dense_fields_saved": 0,
    }


def run(verify_case=False):
    data = load_spatial_pilot()
    source_protocol = read_json(SPATIAL / "protocol.json")
    sources = ("config/spatial_pilot.json", "data/source/events_local.csv", "data/source/daily_catalog.csv")
    if any(sha256(ROOT / name) != source_protocol["source_hashes"][name] for name in sources):
        raise ValueError("The current spatial data or geometry differs from the frozen protocol")
    if any(not np.all(np.diff(data.edges[axis]) == 5) for axis in "XYZ"):
        raise ValueError("The frozen score conversion expects the uniform 5 m pilot grid")
    fixed_cohort = {(row["date"], row["split"], int(row["n_cd"])) for row in read_csv(SPATIAL / "cohort.csv")}
    if fixed_cohort != {(day, row.split, row.n_cd) for day, row in data.days.items()}:
        raise ValueError("Count head and spatial pilot cohorts differ")
    scores = load_frozen_spatial_scores(data)
    daily, joint, fit_mu, decomposition_error = daily_results(data, scores)
    # Check the full Poisson likelihood when two events share the same cell.
    fixture = joint_components(.9, [[0, 0, 0], [0, 0, 0], [0, 0, 1]],
                               -math.log(.625) * 2 - math.log(.25))[-1]
    expected = math.fsum(full_count_nll(mu, n) for mu, n in zip((.5625, .225, .1125), (2, 1, 0)))
    if abs(fixture - expected) > 1e-12 or decomposition_error > 1e-10:
        raise ValueError("Poisson decomposition check failed")
    counts = metric_summary(daily)
    chosen = min((row for row in counts if row["split"] == "validation"), key=lambda row: row["nll"])
    aggregate_joint = joint_summary(joint)
    case = dense_case(data, joint) if verify_case else None
    for name, rows in (
        ("count_daily.csv", daily), ("count_summary.csv", counts),
        ("joint_daily.csv", joint), ("joint_summary.csv", aggregate_joint),
    ):
        write_csv(OUT / name, list(rows[0]), rows)
    inputs = ("cohort.csv", "protocol.json", "evaluation/event_metrics.csv")
    dump(OUT / "protocol.json", {
        "target": "1208 C+D expected count and voxel Poisson score on the frozen 5 m spatial pilot grid",
        "source_spatial_hashes": {name: sha256(SPATIAL / name) for name in inputs},
        "training_daily_count": len(data.splits["train"]), "constant_training_mean": fit_mu,
        "history9": "arithmetic mean of recorded C+D counts from D-9 through D-1 plus 1e-6",
        "selection": "choose count reference by March validation full daily Poisson NLL",
        "selected_reference": chosen["method"], "frozen_spatial_arms": list(ARMS), "spatial_seeds": list(SEEDS),
        "formula": "lambda=mu*p; joint = count NLL + summed XYZ mass NLL + voxel factorial - daily factorial",
    })
    dump(OUT / "numeric_checks.json", {
        "status": "passed", "daily_rows": len(daily), "joint_rows": len(joint),
        "fixed_field_delta_max_error": decomposition_error, "repeated_voxel_fixture_error": abs(fixture - expected),
        "training_steps": 0, "frozen_spatial_forwards": int(case is not None), "dense_case": case,
    })
    print(f"Wrote {len(daily)} daily and {len(joint)} joint rows. Validation count reference: {chosen['method']}.")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--verify-case", action="store_true", help="Replay one frozen CUDA field to check mass and score.")
    run(parser.parse_args().verify_case)
