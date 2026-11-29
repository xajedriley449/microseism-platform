"""Run the locked post-hoc marking controls against the archived v3 forecast."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit


OUT = Path(__file__).resolve().parent
V3 = OUT.parent
ROOT = V3.parents[1]
sys.path[:0] = [str(V3), str(ROOT)]

from activity import fit_binary
from catalog import read_csv, load_site
from replay import SITES, count_loss, pair_summary, sha, summaries, write_csv


CONTROLS = ("validation_catalogue_fixed", "validation_poisson_fixed", "past_only",
            "dynamic_mean_fixed_space")
FULL = "all_dynamic"


def method_rows(rows, methods, key):
    result = {name: {} for name in methods}
    for row in rows:
        name = row["method"]
        if name not in result:
            continue
        identity = tuple(row[column] for column in key)
        if identity in result[name]:
            raise ValueError(f"Duplicate {name} key {identity}")
        result[name][identity] = row
    return result


def close(left, right, name):
    if not np.isclose(left, right, rtol=2e-11, atol=2e-11):
        raise ValueError(f"Archived {name} differs: {left} versus {right}")


def past_predictions(label, event_days, training, validation, calendar_size, fixed):
    cd = np.bincount(event_days[label], minlength=calendar_size)
    all_count = np.bincount(event_days, minlength=calendar_size)
    cd, all_count = np.r_[0, np.cumsum(cd)], np.r_[0, np.cumsum(all_count)]
    day = np.arange(calendar_size)
    start = np.maximum(day - 9, 0)
    past_fraction = (cd[day] - cd[start] + 20.0 * fixed) / (all_count[day] - all_count[start] + 20.0)
    past = np.clip(logit(past_fraction) - logit(fixed), -2.0, 2.0)
    # Zero padding reuses the v3 optimizer while leaving exactly two coefficients active.
    design = np.column_stack((np.ones(calendar_size), np.zeros((calendar_size, 2)), past))
    trains = training[event_days]
    valids = validation[event_days]
    fits = []
    for ridge in (10.0, 40.0, 160.0):
        coefficient = fit_binary(design[event_days[trains]], label[trains], ridge, fixed)
        line = design[event_days[valids]] @ coefficient
        loss = (np.logaddexp(0, line) - label[valids] * line).mean()
        fits.append((float(loss), ridge, coefficient))
    loss, ridge, best = min(fits, key=lambda row: (row[0], -row[1]))
    return expit(design @ best), {"history_days": 9, "prior_strength": 20.0, "feature_clip": [-2.0, 2.0],
                                 "intercept": best[0], "past_log_odds_coefficient": best[-1],
                                 "ridge_selected": ridge, "validation_nll": loss,
                                 "ridge_candidates": [{"ridge": r, "validation_nll": score}
                                                      for score, r, _ in fits],
                                 "train_events": int(trains.sum()), "validation_events": int(valids.sum())}


def group_files(destination, kind, rows, comparisons, metrics, event=False):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["method"]].append(row)
    write_csv(destination / f"{kind}_scores.csv", rows)
    write_csv(destination / f"{kind}_summary.csv", list(summaries(groups, metrics)))
    write_csv(destination / f"{kind}_pairs.csv", list(pair_summary(groups, comparisons, metrics, event)))


def run(name, lock, v3_lock):
    src = V3 / name
    output = OUT / name
    output.mkdir(exist_ok=True)
    names = ("daily_scores.csv", "activity_days.csv", "event_scores.csv", "mark_scores.csv", "run_audit.json")
    paths = {key: src / key for key in names}
    activity = {}
    for row in read_csv(paths["activity_days.csv"]):
        key = row["split"], row["date"]
        if key in activity:
            raise ValueError(f"Duplicate activity key {key}")
        activity[key] = row
    frozen = method_rows(read_csv(paths["daily_scores.csv"]), ("all_fixed", FULL), ("split", "date"))
    spatial = method_rows(read_csv(paths["event_scores.csv"]), ("all_fixed", FULL), ("split", "date", "event_id"))
    marks = method_rows(read_csv(paths["mark_scores.csv"]), (FULL,), ("split", "date", "event_id"))[FULL]
    old_audit = json.loads(paths["run_audit.json"].read_text(encoding="utf-8"))
    site = load_site(name)
    if old_audit["protocol_lock"] != v3_lock or old_audit["source_hashes"] != site.source_hashes:
        raise ValueError(f"{name} v3 protocol or source catalogue differs")
    if sha(V3 / "activity.py") != old_audit["code_sha256"][(V3 / "activity.py").relative_to(ROOT).as_posix()]:
        raise ValueError("v3 mark implementation was changed since the archive")

    eligible = getattr(site, SITES[name])
    training, validation, evaluation = [eligible & (site.split == split) for split in ("train", "validation", "evaluation")]
    selected = np.flatnonzero(validation | evaluation)
    date_index = {(site.split[i], site.dates[i].isoformat()): i for i in selected}
    if not (activity.keys() == frozen[FULL].keys() == frozen["all_fixed"].keys() == date_index.keys()):
        raise ValueError("Validation and evaluation keys differ from archived dates")
    event_days = site.times.astype(int)
    high = site.energy_j >= 10_000
    train_fraction = float(high[training[event_days]].mean())
    close(train_fraction, old_audit["mark"]["fixed_train_fraction"], "training fixed proportion")
    past, past_audit = past_predictions(high, event_days, training, validation, len(site.dates), train_fraction)

    val = [row for (split, _), row in activity.items() if split == "validation"]
    val_cd = sum(int(row["n_cd"]) for row in val)
    val_all = sum(int(row["n_all_catalogue"]) for row in val)
    val_mu = sum(float(row["mu_all"]) for row in val)
    fixed_val = val_cd / val_all
    poisson_val = float(np.clip(val_cd / val_mu, 1e-6, 1 - 1e-6))
    if not (0 < fixed_val < 1):
        raise ValueError("The validation catalogue must contain both energy classes")
    day_rows, event_rows, mark_rows = [], [], []
    offsets = np.searchsorted(site.times, np.arange(len(site.dates) + 1))
    for (split, day), i in date_index.items():
        date_key = split, day
        row = activity[date_key]
        ref, full = [frozen[label][date_key] for label in ("all_fixed", FULL)]
        mu_all, mu_full = float(row["mu_all"]), float(full["mu_cd"])
        n_cd = int(row["n_cd"])
        daily_events = range(offsets[i], offsets[i + 1])
        if (len(daily_events) != int(row["n_all_catalogue"])
                or n_cd != int(high[offsets[i]:offsets[i + 1]].sum())):
            raise ValueError(f"Archive catalogue does not match {day}")
        for existing in (ref, full):
            if n_cd != int(existing["n_cd"]):
                raise ValueError(f"Inconsistent C+D labels for {day}")
        close(mu_full, mu_all * float(row["dynamic_integrated_fraction"]), "full integrated mean")
        correction = float(ref["factorial_correction"])
        close(correction, float(full["factorial_correction"]), "factorial correction")
        upper = {"split": split, "date": day}
        for method, ratio in ((FULL, mu_full / mu_all), (CONTROLS[0], fixed_val), (CONTROLS[1], poisson_val),
                              (CONTROLS[2], past[i]), (CONTROLS[3], mu_full / mu_all)):
            mean = mu_full if method in (FULL, CONTROLS[3]) else mu_all * ratio
            spatial_total = float((full if method == FULL else ref)["spatial_nll_sum"])
            loss = float(count_loss(mean, n_cd))
            joint = loss + spatial_total + correction
            if method == FULL:
                close(loss, float(full["count_nll"]), "full count score")
                close(joint, float(full["joint_nll"]), "full joint score")
            day_rows.append({**upper, "method": method, "n_cd": n_cd, "mu_cd": mean,
                             "thinning_fraction": ratio, "count_nll": loss, "spatial_nll_sum": spatial_total,
                             "factorial_correction": correction, "joint_nll": joint})
        true_events = {site.event_ids[event_index] for event_index in daily_events if high[event_index]}
        full_space = fixed_space = 0.0
        for event_index in daily_events:
            event_id = site.event_ids[event_index]
            event_key = split, day, event_id
            archived = marks[event_key]
            target = int(high[event_index])
            if int(archived["high"]) != target:
                raise ValueError("Mark archive target disagrees")
            for method, p in ((FULL, float(archived["p_high_given_cell"])), (CONTROLS[0], fixed_val),
                              (CONTROLS[1], poisson_val), (CONTROLS[2], past[i])):
                loss = float(-np.log(p) if target else -np.log1p(-p))
                if method == FULL:
                    close(loss, float(archived["mark_nll"]), "full mark score")
                mark_rows.append({**upper, "event_id": event_id, "method": method, "is_cd": target,
                                  "p_cd_given_cell": p, "mark_nll": loss})
            if target:
                f = float(spatial[FULL][event_key]["spatial_nll"])
                a = float(spatial["all_fixed"][event_key]["spatial_nll"])
                full_space += f
                fixed_space += a
                event_rows.extend({**upper, "event_id": event_id, "method": method,
                                   "spatial_nll": f if method == FULL else a} for method in (FULL, *CONTROLS))
        close(full_space, float(full["spatial_nll_sum"]), "full summed spatial scores")
        close(fixed_space, float(ref["spatial_nll_sum"]), "fixed summed spatial scores")
        if n_cd != len(true_events):
            raise ValueError("C+D event identifiers are not unique")

    comparisons = tuple((FULL, name) for name in CONTROLS)
    group_files(output, "daily", day_rows, comparisons, ("count_nll", "joint_nll"))
    group_files(output, "event", event_rows, comparisons, ("spatial_nll",), event=True)
    group_files(output, "mark", mark_rows, comparisons[:-1], ("mark_nll",), event=True)
    sources = [*paths.values(), OUT / lock["protocol"], OUT / "protocol_lock.json", V3 / "protocol_lock.json",
               V3 / "activity.py", V3 / "replay.py", ROOT / "catalog.py", Path(__file__)]
    payload = {"site": name, "cohort": SITES[name], "locked_protocol": lock, "v3_protocol_lock": v3_lock,
               "reproduction_workdir": str(ROOT), "command": f"python -B {Path(__file__).relative_to(ROOT)} --site {name}",
               "source_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
               "catalogue_sha256": site.source_hashes, "training_fixed_fraction": train_fraction,
               "validation_catalogue_fixed": fixed_val, "validation_poisson_fixed": poisson_val,
               "validation_days": int(validation.sum()), "validation_cd": val_cd, "validation_all": val_all,
               "validation_predicted_all": val_mu, "evaluation_days": int(evaluation.sum()),
               "past_only": past_audit, "paired_delta": "archived full dynamic minus control"}
    (output / "input_audit.json").write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                                            encoding="utf-8")
    print(f"{name}: controls completed for {len(selected)} validation/evaluation dates", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=SITES)
    args = parser.parse_args()
    locks = []
    for path in (OUT, V3):
        record = json.loads((path / "protocol_lock.json").read_text(encoding="utf-8-sig"))
        if sha(path / record["protocol"]) != record["sha256"]:
            raise ValueError(f"Locked protocol changed in {path}")
        locks.append(record)
    for name in [args.site] if args.site else SITES:
        run(name, *locks)


if __name__ == "__main__":
    main()
