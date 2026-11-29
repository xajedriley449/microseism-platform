"""Export frozen 1208 XYZ and matched KDE references paired to the archived HM rates."""

from __future__ import annotations

from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "chazhi_1208_new6"
SPATIAL = ROOT / "results/new6_spatial_pilot_v1"
COUNT = ROOT / "results/new6_count_heads_v1"
MATCHED = ROOT / "results/new6_kde_matched_ablation_v1"
OUTPUT = HERE / "reference_1208"
KDE = "KDE_AB_40_5"

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "scripts"))
from run_factorized_count_baseline import (  # noqa: E402
    ARMS, SEEDS, SPLITS, joint_components, load_frozen_spatial_scores,
    load_spatial_pilot, read_csv, read_json,
)


def checked_keys(data):
    spatial_protocol = read_json(SPATIAL / "protocol.json")
    kde_protocol = read_json(MATCHED / "protocol.json")
    kde_selection = read_json(MATCHED / "selection.json")
    if kde_protocol["source_pilot_protocol_sha256"] != spatial_protocol["sha256"] or (
        kde_selection["split"] != "validation" or kde_selection["evaluation_used_for_selection"]
        or kde_selection["selected"] != {"group": "AB", "sigma_xy_m": 40, "sigma_z_m": 5}
    ):
        raise ValueError("The matched KDE does not originate from the expected validation selection")
    for name, expected in spatial_protocol["source_hashes"].items():
        if name.startswith(("config/", "data/")) and digest(ROOT / name) != expected:
            raise ValueError(f"A spatial input no longer matches the frozen study: {name}")
    for axis in "XYZ":
        if not np.all(np.diff(data.edges[axis]) == 5):
            raise ValueError("Cell mass conversion expects equal 125 m^3 voxels")
    keys = {
        (day, split, data.days[day].n_cd)
        for split in SPLITS for day in data.splits[split]
    }
    common = {
        (row["date"], row["split"], int(row["target_cd_count"]))
        for row in read_csv(HERE / "cohorts/days.csv")
        if row["site"] == "1208" and row["event_process_strict"] == "1" and row["split"] in SPLITS
    }
    if keys != common or tuple(len(data.splits[split]) for split in SPLITS) != (31, 120):
        raise ValueError("The common benchmark differs from frozen pilot date/count keys")
    day_members = {day for day, _, _ in keys}
    common_events = {
        (row["date"], row["event_id"], int(row["source_row"]),
         tuple(int(row[axis]) for axis in ("iz", "iy", "ix")))
        for row in read_csv(HERE / "cohorts/events.csv")
        if row["site"] == "1208" and row["is_cd"] == "1" and row["date"] in day_members
    }
    expected_events = {
        (day, event, int(source_row), tuple(map(int, voxel)))
        for day in day_members
        for event, source_row, voxel in zip(
            data.days[day].cd_event_ids, data.days[day].cd_source_rows, data.days[day].cd_zyx, strict=True,
        )
    }
    if common_events != expected_events or len(expected_events) != 161:
        raise ValueError("The common benchmark differs from frozen pilot event/voxel keys")


def load_probabilities(data):
    expected = {
        (day, event): (split, int(source_row))
        for split in SPLITS for day in data.splits[split]
        for event, source_row in zip(data.days[day].cd_event_ids, data.days[day].cd_source_rows, strict=True)
    }
    per_day = defaultdict(dict)
    for path, label, archived_arms in (
        (SPATIAL / "evaluation/event_metrics.csv", None, ARMS),
        (MATCHED / "event_metrics.csv", KDE, ("KDE",)),
    ):
        for row in read_csv(path):
            if row["view"] != "XYZ" or row["arm"] not in archived_arms:
                continue
            day, event = row["date"], row["event_id"]
            arm = label or row["arm"]
            member = row["seed"] if label is None else "fixed"
            observed = expected.get((day, event))
            if observed is None or observed[0] != row["split"] or (
                "source_row" in row and observed[1] != int(row["source_row"])
            ):
                raise ValueError(f"Unexpected archived event: {arm}/{day}/{event}")
            mass_nll = float(row["density_nll"]) - math.log(125)
            key = (arm, member, day)
            if not math.isfinite(mass_nll) or mass_nll < 0 or event in per_day[key]:
                raise ValueError(f"Bad archived probability row: {key}/{event}")
            per_day[key][event] = mass_nll
    for split in SPLITS:
        for day in data.splits[split]:
            events = set(data.days[day].cd_event_ids)
            for arm in (*ARMS, KDE):
                members = ("fixed",) if arm == KDE else tuple(map(str, SEEDS))
                for member in members:
                    if per_day[(arm, member, day)].keys() != events:
                        raise ValueError(f"Incomplete event probability set: {arm}/{member}/{day}")
    return per_day


def load_hm(data):
    rows = {}
    for row in read_csv(COUNT / "joint_daily.csv"):
        if row["method"] != "HM":
            continue
        day, member = row["date"], int(row["seed"])
        if ((day, member) in rows or row["spatial_arm"] != "XYZ"
                or member != int(row["spatial_seed"]) or member not in SEEDS
                or row["split"] not in SPLITS or data.days[day].split != row["split"]
                or data.days[day].n_cd != int(row["n_cd"])):
            raise ValueError(f"Unmatched archived HM row: {day}/{member}")
        mu = float(row["mu"])
        if not math.isfinite(mu) or mu <= 0:
            raise ValueError(f"Invalid archived rate: {day}/{member}")
        rows[(day, member)] = row
    raw = {
        (row["date"], int(row["seed"])): (row["split"], row["n_cd"], row["mu"], row["poisson_nll"])
        for row in read_csv(COUNT / "daily_predictions.csv") if row["method"] == "HM" and row["split"] in SPLITS
    }
    paired_keys = {(day, seed) for split in SPLITS for day in data.splits[split] for seed in SEEDS}
    if rows.keys() != paired_keys or raw != {
        key: (row["split"], row["n_cd"], row["mu"], row["poisson_nll"]) for key, row in rows.items()
    }:
        raise ValueError("Count rate ledger differs from the archived same-seed joint scores")
    return rows


def event_ensemble_nll(values):
    best = min(values)
    return best - math.log(mean(math.exp(best - value) for value in values))


def score_day(cases, arm, member, mu, event_nlls):
    mass_nll = math.fsum(event_nlls.values())
    counts, correction, joint = joint_components(mu, cases.cd_zyx, mass_nll)
    return {
        "site": "1208", "date": cases.day, "split": cases.split, "cohort": "sos_frozen",
        "method": f"{arm}_HM_{member}", "spatial_arm": arm, "member": member,
        "n_cd": cases.n_cd, "mu_cd": mu, "count_poisson_nll": counts,
        "spatial_mass_nll": mass_nll, "factorial_correction": correction,
        "joint_voxel_poisson_nll": joint,
    }


def evaluate(data, rates, per_day):
    seed_days, ensemble_days, event_masses, paired_dates = [], [], [], []
    archived_scores = load_frozen_spatial_scores(data)
    archive_errors = []
    components = ("count_poisson_nll", "spatial_mass_nll", "factorial_correction", "joint_voxel_poisson_nll")
    for split in SPLITS:
        for day in data.splits[split]:
            cases = data.days[day]
            paired_dates.append({
                "site": "1208", "date": day, "split": split, "cohort": "sos_frozen", "n_cd": cases.n_cd,
                "catalog_first_date": cases.history_days[0], "catalog_last_date": cases.history_days[-1],
                "advance_first_date": cases.advance_days[0], "advance_last_date": cases.advance_days[-1],
            })
            mus = {seed: float(rates[(day, seed)]["mu"]) for seed in SEEDS}
            for arm in (*ARMS, KDE):
                members = {
                    seed: per_day[(arm, "fixed" if arm == KDE else str(seed), day)] for seed in SEEDS
                }
                for seed in SEEDS:
                    row = score_day(cases, arm, f"seed{seed}", mus[seed], members[seed])
                    if arm in ARMS:
                        archive_errors.append(abs(row["spatial_mass_nll"] - archived_scores[(arm, seed, day)]))
                    if arm == "XYZ":
                        archive_errors.extend(abs(row[key] - float(rates[(day, seed)][key])) for key in components)
                    seed_days.append(row)
                pooled = {}
                for event, source_row, voxel in zip(cases.cd_event_ids, cases.cd_source_rows, cases.cd_zyx, strict=True):
                    values = [members[seed][event] for seed in SEEDS]
                    pooled[event] = values[0] if arm == KDE else event_ensemble_nll(values)
                    iz, iy, ix = map(int, voxel)
                    event_masses.append({
                        "site": "1208", "date": day, "split": split, "event_id": event, "source_row": int(source_row),
                        "spatial_arm": arm, "ix": ix, "iy": iy, "iz": iz,
                        **{f"seed{seed}_voxel_mass_nll": value for seed, value in zip(SEEDS, values, strict=True)},
                        "ensemble_voxel_mass_nll": pooled[event],
                    })
                ensemble_days.append(score_day(cases, arm, "ensemble", mean(mus.values()), pooled))
    max_error = max(archive_errors)
    if max_error > 1e-10:
        raise ValueError(f"Archive reproduction error: {max_error:.3g}")
    return seed_days, ensemble_days, event_masses, paired_dates, max_error


def summarize(seed_days, ensemble_days):
    measures = (
        "mu_cd", "count_poisson_nll", "spatial_mass_nll",
        "factorial_correction", "joint_voxel_poisson_nll",
    )
    summary = []
    for label, rows in (("mean_seed_score", seed_days), ("pooled_field_mean_rate", ensemble_days)):
        for split in SPLITS:
            for arm in (*ARMS, KDE):
                group = [r for r in rows if r["split"] == split and r["spatial_arm"] == arm]
                summary.append({
                    "split": split, "scoring": label, "spatial_arm": arm,
                    "days": len({r["date"] for r in group}), "score_rows": len(group),
                    **{key: mean(r[key] for r in group) for key in measures},
                })
    return summary


def select_validation(metrics):
    selected = {}
    for mode in ("mean_seed_score", "pooled_field_mean_rate"):
        validation = [row for row in metrics if row["split"] == "validation" and row["scoring"] == mode]
        by_loss = lambda row: (row["joint_voxel_poisson_nll"], row["spatial_arm"])
        selected[mode] = {
            "neural_reference": min((row for row in validation if row["spatial_arm"] in ARMS), key=by_loss),
            "best_including_kde": min(validation, key=by_loss),
        }
    return selected


def save_csv(name, rows):
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    data = load_spatial_pilot(ROOT)
    checked_keys(data)
    rates, per_day = load_hm(data), load_probabilities(data)
    seed_days, ensemble_days, events, dates, max_error = evaluate(data, rates, per_day)
    metrics = summarize(seed_days, ensemble_days)
    selection = select_validation(metrics)
    OUTPUT.mkdir(exist_ok=True)
    results = {
        "seed_daily.csv": seed_days, "ensemble_daily.csv": ensemble_days, "event_masses.csv": events,
        "paired_dates.csv": dates, "metrics.csv": metrics,
    }
    for name, rows in results.items():
        save_csv(name, rows)
    inputs = [
        HERE / "cohorts/days.csv", HERE / "cohorts/events.csv", SPATIAL / "cohort.csv",
        SPATIAL / "protocol.json", SPATIAL / "evaluation/event_metrics.csv", COUNT / "protocol.json",
        COUNT / "joint_daily.csv", COUNT / "daily_predictions.csv", MATCHED / "protocol.json",
        MATCHED / "selection.json", MATCHED / "event_metrics.csv",
        ROOT / "src/spatial_pilot_data.py", ROOT / "scripts/run_factorized_count_baseline.py",
    ]
    manifest = {
        "selection": "Minimum validation joint NLL on the frozen March cohort; ties by spatial arm name.",
        "validation_choices": selection,
        "cell_volume_m3": 125, "archived_same_seed_score_max_absolute_error": max_error,
        "source_sha256": {path.relative_to(HERE.parent).as_posix(): digest(path) for path in inputs},
        "output_sha256": {name: digest(OUTPUT / name) for name in results},
    }
    (OUTPUT / "archive_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Verified {len(dates)} paired dates, {len(events)} event-arm keys, error {max_error:.3g}.")
    for row in metrics:
        print(row["split"], row["scoring"], row["spatial_arm"], f"{row['joint_voxel_poisson_nll']:.6f}")


if __name__ == "__main__":
    main()
