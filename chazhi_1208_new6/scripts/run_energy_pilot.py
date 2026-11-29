"""Compare daily energy forecasts and frozen-field energy allocation in 1208."""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from catalog import read_csv, read_json, sha256
from energy_daily_pilot import run_daily
from energy_spatial_pilot import (
    fit_height_marks, height_weighted_log_mass, raw_energy_log_mass, score_energy_field, write_spatial_report,
)
from spatial_pilot_data import load_spatial_pilot
from run_spatial_pilot import ModelInputs, OUT as FROZEN, exclusive_run, initialize, write_csv, write_json


OUT = ROOT / "results/new6_energy_pilot_v1"
SEEDS = (42, 43, 44)
SCORED = ("validation", "evaluation")
FROZEN_ARM = "frozen_XYZ"
WEIGHTED_ARM = "height_weighted_XYZ"
NATURAL_ARM = "raw_9d_energy_hotspot"
INPUTS = (
    "config/spatial_pilot.json",
    "data/source/events_local.csv",
    "data/source/daily_catalog.csv",
    "data/raw/monitoring/sos_observation_calendar.csv",
    "src/energy_daily_pilot.py",
    "src/energy_spatial_pilot.py",
    "src/spatial_pilot_metrics.py",
    "scripts/run_spatial_pilot.py",
    "scripts/run_energy_pilot.py",
    "results/new6_count_heads_v1/daily_predictions.csv",
    "results/new6_count_heads_v1/selection_count.json",
    "results/new6_spatial_pilot_v1/cohort.csv",
    "results/new6_spatial_pilot_v1/protocol.json",
    "results/new6_spatial_pilot_v1/evaluation/event_metrics.csv",
)


def checkpoint(seed):
    return FROZEN / "training/checkpoints" / f"XYZ_seed{seed}_best.pt"


def measurements(data):
    energy = {}
    for row in read_csv(ROOT / "data/source/events_local.csv"):
        identifier = row["event_id"]
        value = float(row["energy_j"])
        if identifier in energy or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid raw energy on {identifier}")
        energy[identifier] = value
    identifiers = {event_id for events in data.catalog_days.values() for event_id in events.event_ids}
    if energy.keys() != identifiers:
        raise ValueError("Energy measurements and the frozen spatial catalogue have different event IDs")
    return energy


def describe_catalog(data, energy_by_id):
    reports = {row["date"]: row for row in read_csv(ROOT / "data/raw/monitoring/sos_observation_calendar.csv")}
    summary, day_rows = [], []
    for split, days in data.splits.items():
        all_energy = [[] for _ in range(4)]
        active_days = []
        corroborated = 0
        for day in days:
            observations = data.catalog_days[day]
            levels = [0.0] * 4
            for event, band in zip(observations.event_ids, observations.bands, strict=True):
                value = energy_by_id[event]
                levels[band] += value
                all_energy[band].append((value, day, event))
            matched = reports[day]["matches_energy_0p5pct"] == "True"
            corroborated += int(matched)
            day_rows.append({
                "split": split, "date": day, "n_cd": data.days[day].n_cd, "cd_j": sum(levels[2:]),
                "all_j": sum(levels), "all_band_report_energy_agrees_0p5pct": matched,
                **{f"{name.lower()}_j": value for name, value in zip("ABCD", levels, strict=True)},
            })
            if data.days[day].n_cd:
                active_days.append((sum(levels[2:]), day))
        marks = sorted(all_energy[2] + all_energy[3], reverse=True)
        total = math.fsum(x[0] for x in marks)
        top = marks[0]
        cd_d = math.fsum(x[0] for x in all_energy[3])
        summary.append({
            "split": split, "days": len(days), "active_days_cd": len(active_days), "n_cd": len(marks),
            "n_d": len(all_energy[3]), "cd_j": total, "d_energy_share": cd_d / total,
            "cd_mean_j": total / len(marks), "c_mean_j": (total - cd_d) / len(all_energy[2]),
            "all_j": math.fsum(x[0] for level in all_energy for x in level),
            "top_event_id": top[2], "top_event_day": top[1], "top_event_j": top[0], "top_event_share": top[0] / total,
            "top_3_events_share": math.fsum(x[0] for x in marks[:3]) / total,
            "top_3_days_share": math.fsum(x[0] for x in sorted(active_days, reverse=True)[:3]) / total,
            "energy_weight_effective_events": total**2 / math.fsum(x[0]**2 for x in marks),
            "days_all_band_report_energy_agrees_0p5pct": corroborated,
        })
    write_csv(OUT / "catalog_energy_daily.csv", day_rows)
    write_csv(OUT / "catalog_energy_concentration.csv", summary)
    return summary


def protocol(data):
    sources = (*INPUTS, *(checkpoint(seed).relative_to(ROOT).as_posix() for seed in SEEDS))
    frozen = read_json(FROZEN / "protocol.json")
    hashes = {name: sha256(ROOT / name) for name in sources}
    for raw in ("config/spatial_pilot.json", "data/source/events_local.csv", "data/source/daily_catalog.csv"):
        if frozen["source_hashes"][raw] != hashes[raw]:
            raise ValueError(f"The original spatial trial used different data: {raw}")
    if sorted((row["date"], row["split"], int(row["n_cd"])) for row in read_csv(FROZEN / "cohort.csv")) != sorted(
        (day, row.split, row.n_cd) for day, row in data.days.items()
    ):
        raise ValueError("The spatial cohort and the energy pilot cohort differ")
    return {
        "site": "shilawusu_1208",
        "target": "next-day sum of original C+D joules in the frozen 5 m descriptive rectangle",
        "days": {split: len(days) for split, days in data.splits.items()},
        "cd_events": {split: sum(data.days[d].n_cd for d in days) for split, days in data.splits.items()},
        "daily_selection": "validation full-day RMSE in joules; C-only mark shown as sensitivity",
        "spatial_selection": "validation global energy-weighted XYZ density NLL, computed on positive days",
        "frozen_fields": "XYZ model, same checkpoint and seed for both frozen and height-reweighted fields",
        "spatial_arms": [NATURAL_ARM, FROZEN_ARM, WEIGHTED_ARM],
        "height_reweighting": "five equal Z bands; per-event train joules with 20 pseudo-events at global train mean",
        "metrics": "daily MAE/RMSE/bias including zero days; density and budget capture weighted by raw C+D joules",
        "spatial_seeds": list(SEEDS),
        "source_sha256": hashes,
    }


def score_fields(data, profile, energy, folder):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is needed to reproduce the frozen spatial probabilities")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    batch = ModelInputs(data, device)
    days = [day for split in SCORED for day in data.splits[split] if data.days[day].n_cd]
    all_rows = []
    spatial_calls = 0

    def evaluate_raw(day):
        mass = raw_energy_log_mass(data, day, energy)
        return score_energy_field(data, day, mass, NATURAL_ARM, "baseline", energy, projections=True)

    def evaluate_pair(day, log_p, seed):
        rows = score_energy_field(data, day, log_p, FROZEN_ARM, seed, energy, projections=True)
        rich = height_weighted_log_mass(log_p, profile)
        return rows + score_energy_field(data, day, rich, WEIGHTED_ARM, seed, energy, projections=True)

    def collect(futures, rows):
        if len(futures) >= 3:
            rows.extend(futures.pop(0).result())

    parts = folder / "spatial/by_run"
    baseline_file = parts / "raw_9d_energy_hotspot.csv"
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pool:
        if baseline_file.exists():
            all_rows.extend(read_csv(baseline_file))
        else:
            rows, pending = [], []
            for day in days:
                pending.append(pool.submit(evaluate_raw, day))
                collect(pending, rows)
            for job in pending:
                rows.extend(job.result())
            write_csv(baseline_file, rows)
            all_rows.extend(rows)
        print(f"Natural energy hotspot scored on {len(days)} active days in {time.perf_counter()-start:.1f}s", flush=True)
        frozen_protocol = read_json(FROZEN / "protocol.json")["sha256"]
        for seed in SEEDS:
            paired_file = parts / f"frozen_and_height_seed{seed}.csv"
            if paired_file.exists():
                all_rows.extend(read_csv(paired_file))
                continue
            saved = torch.load(checkpoint(seed), map_location="cpu", weights_only=True)
            if saved["protocol_hash"] != frozen_protocol or saved["arm"] != "XYZ" or saved["seed"] != seed:
                raise ValueError("Unexpected spatial checkpoint identity")
            model, _ = initialize("XYZ", seed, device)
            model.load_state_dict(saved["model"])
            model.eval()
            rows, pending = [], []
            start_seed = time.perf_counter()
            for day in days:
                log_p = batch.predict(model, "XYZ", day)
                spatial_calls += 1
                pending.append(pool.submit(evaluate_pair, day, log_p, seed))
                collect(pending, rows)
            for job in pending:
                rows.extend(job.result())
            write_csv(paired_file, rows)
            all_rows.extend(rows)
            print(f"Frozen and height-adjusted energy fields seed {seed}: {len(days)} days, "
                  f"{time.perf_counter()-start_seed:.1f}s", flush=True)
    return all_rows, spatial_calls


def validate_frozen_record(spatial_rows):
    source = {
        (row["date"], row["event_id"], row["view"], int(row["seed"])): row
        for row in read_csv(FROZEN / "evaluation/event_metrics.csv") if row["arm"] == "XYZ"
    }
    residuals = []
    for row in spatial_rows:
        if row["arm"] == FROZEN_ARM:
            original = source[(row["date"], row["event_id"], row["view"], int(row["seed"]))]
            residuals.append(abs(float(row["density_nll"]) - float(original["density_nll"])))
    if len(residuals) != len(source) or max(residuals) > 2e-4:
        raise ValueError("Replaying the frozen XYZ fields did not reproduce their saved density scores")
    return max(residuals)


def verify_energy_case(data, energy, profile, day_result, spatial):
    day = next(day for day in data.splits["evaluation"] if data.days[day].n_cd)
    total_rule = day_result["selection"]["selected_method"]
    space_rule = spatial["selected_rule"]
    record, = [row for row in day_result["predictions"] if row["date"] == day and row["method"] == total_rule
               and row["seed"] in ("fixed", "ensemble")]
    eta = record["predicted_j"]
    if space_rule == NATURAL_ARM:
        log_mass = raw_energy_log_mass(data, day, energy)
        spatial_calls = 0
    else:
        device = torch.device("cuda")
        model, _ = initialize("XYZ", SEEDS[0], device)
        saved = torch.load(checkpoint(SEEDS[0]), map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        log_mass = ModelInputs(data, device).predict(model.eval(), "XYZ", day)
        if space_rule == WEIGHTED_ARM:
            log_mass = height_weighted_log_mass(log_mass, profile)
        spatial_calls = 1
    mass = np.exp(log_mass, dtype=np.float64)
    mass_total = float(mass.sum())
    if abs(mass_total - 1) > 1e-5:
        raise ValueError("Case energy allocation does not sum to unit mass")
    energy_grid = mass * eta
    totals = [float(energy_grid.sum())] + [float(energy_grid.sum(axis=i).sum()) for i in (0, 1, 2)]
    error = max(abs(value - eta) for value in totals)
    if error > 1e-5 * max(eta, 1.0):
        raise ValueError("Case energy field does not conserve the predicted day total")
    result = {
        "date": day, "energy_total_rule": total_rule, "energy_spatial_rule": space_rule,
        "spatial_seed": SEEDS[0] if spatial_calls else "baseline",
        "predicted_daily_j": eta, "observed_daily_j": record["observed_j"],
        "mass_sum": mass_total, "predicted_sums_j": dict(zip(("XYZ", "XY", "XZ", "YZ"), totals, strict=True)),
        "maximum_absolute_closure_error_j": error, "cuda_spatial_forwards": spatial_calls,
    }
    write_json(OUT / "energy_field_case_check.json", result)
    return result


def main():
    torch.set_num_threads(1)
    data = load_spatial_pilot()
    energy = measurements(data)
    spec = protocol(data)
    token = hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    with exclusive_run(OUT):
        previous = OUT / "protocol.json"
        if previous.exists() and read_json(previous)["sha256"] != token:
            raise ValueError("This result directory already has a different energy trial protocol")
        write_json(previous, {**spec, "sha256": token})
        scope = describe_catalog(data, energy)
        print("Daily energy experiment on the frozen cohort.", flush=True)
        day_result = run_daily(data, energy, OUT)
        print(f"Daily validation choice: {day_result['selection']}", flush=True)
        profile = fit_height_marks(data, energy)
        spatial_rows, spatial_calls = score_fields(data, profile, energy, OUT)
        discrepancy = validate_frozen_record(spatial_rows)
        expected = (1 + 2 * len(SEEDS)) * 4 * (spec["cd_events"]["validation"] + spec["cd_events"]["evaluation"])
        if len(spatial_rows) != expected:
            raise ValueError(f"Energy spatial row count {len(spatial_rows)} differs from expected {expected}")
        spatial = write_spatial_report(OUT / "spatial", spatial_rows, profile)
        case = verify_energy_case(data, energy, profile, day_result, spatial)
        if any(sha256(ROOT / name) != digest for name, digest in spec["source_sha256"].items()):
            raise ValueError("Energy sources changed during the run")
        write_json(OUT / "completion.json", {
            "status": "completed", "protocol_sha256": token,
            "scored_energy_event_view_rows": len(spatial_rows),
            "observed_energy_event_denominators": {split: spec["cd_events"][split] for split in SCORED},
            "max_frozen_density_nll_replay_error": discrepancy,
            "spatial_forwards_this_run": spatial_calls, "spatial_training_steps": 0,
            "daily_energy_training_runs": len(day_result["checkpoints"]),
            "train_d_event_energy_share": scope[0]["d_energy_share"],
            "daily_selection": day_result["selection"],
            "spatial_selection": {key: value for key, value in spatial.items() if key != "metrics"},
            "case_mass_check": "energy_field_case_check.json",
        })


if __name__ == "__main__":
    ArgumentParser(description=__doc__).parse_args()
    main()
