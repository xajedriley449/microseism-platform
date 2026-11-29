"""Refit only midnight activity rates with absolute D-2 face X removed."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
MAIN = OUT.parent
ROOT = MAIN.parents[1]
sys.path.insert(0, str(MAIN))

from replay import SITES, count_loss, lock as main_lock, pair_summary, serialize, sha, write_csv
from activity import fit_activity
from catalog import load_site


CD_ARMS = ("direct_cd", "matched_ab", "all_fixed", "all_dynamic")
SPLITS = ("train", "validation", "evaluation")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def indexed(path, columns):
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in columns)
            if key in rows:
                raise ValueError(f"Duplicate key in {path.name}: {key}")
            rows[key] = row
    return rows


def mean_score(mu, count):
    if not (np.isfinite(mu) and mu > 0):
        raise ValueError("Expected a strictly positive daily mean")
    return float(count_loss(mu, count))


def equal(left, right, context):
    if not math.isclose(left, right, rel_tol=0, abs_tol=2e-11):
        raise ValueError(f"Disagreeing {context}: {left} vs {right}")


def shared_row(site, split, date, arm, observed, mu_old, mu_new, nll_old):
    equal(nll_old, mean_score(mu_old, observed), f"archived count score {site}/{date}/{arm}")
    nll_new = mean_score(mu_new, observed)
    return {"site": site, "split": split, "date": date, "arm": arm, "n_observed": observed,
            "mu_with_face": mu_old, "mu_without_face": mu_new, "delta_mu": mu_new - mu_old,
            "count_nll_with_face": nll_old, "count_nll_without_face": nll_new,
            "delta_count_nll": nll_new - nll_old}


def replay_site(name, parent_protocol):
    site = load_site(name)
    archive = MAIN / name
    audit_file = archive / "run_audit.json"
    activity_file = archive / "activity_days.csv"
    daily_file = archive / "daily_scores.csv"
    stored = read_json(audit_file)
    if (stored["protocol_lock"] != parent_protocol or stored["source_hashes"] != site.source_hashes
            or stored["cohort"] != SITES[name]):
        raise ValueError(f"The main lock, inputs or cohort changed for {name}")
    for source in (ROOT / "catalog.py", ROOT / "temporal.py", MAIN / "activity.py"):
        key = source.relative_to(ROOT).as_posix()
        if stored["code_sha256"][key] != sha(source):
            raise ValueError(f"The unchanged fitting dependency {key} does not match the {name} archive")
    cohort = getattr(site, SITES[name])
    train, validation, evaluation = [cohort & (site.split == split) for split in SPLITS]
    rates, observed, fit = fit_activity(site, np.full(len(site.dates), np.nan), train, validation)
    previous_design = stored["activity_rate"]["covariate_scalers"]
    x_column = site.mining.shape[1]
    if fit["covariate_scalers"] != [column for column in previous_design if column["column"] != x_column]:
        raise ValueError(f"Background design changed apart from the face X column for {name}")

    activity_archive = indexed(activity_file, ("split", "date"))
    daily_archive = indexed(daily_file, ("split", "date", "method"))
    targets = {int(day): (site.split[day], site.dates[day].isoformat())
               for day in np.flatnonzero(validation | evaluation)}
    if set(activity_archive) != set(targets.values()):
        raise ValueError(f"The archived activity support differs from the fixed cohort for {name}")
    for arm in CD_ARMS:
        if {(split, day) for split, day, method in daily_archive if method == arm} != set(targets.values()):
            raise ValueError(f"The archived {arm} support differs from the fixed cohort for {name}")

    full_activity, cd_rows = [], []
    max_joint_error = 0.0
    for day, (split, date) in targets.items():
        day_activity = activity_archive[split, date]
        n_all, n_cd = int(observed["all"][day]), int(observed["cd"][day])
        if (int(day_activity["n_all_catalogue"]), int(day_activity["n_cd"])) != (n_all, n_cd):
            raise ValueError(f"The archived catalog counts differ for {name}/{date}")
        mu_all_old, mu_all_new = float(day_activity["mu_all"]), float(rates["all"][day])
        nll_old = float(day_activity["all_count_nll"])
        full_activity.append({**shared_row(name, split, date, "all_activity", n_all, mu_all_old, mu_all_new, nll_old),
                              "spatial_nll_sum_unchanged": float(day_activity["all_spatial_nll_sum"])})
        fixed = float(day_activity["fixed_fraction"])
        dynamic = float(day_activity["dynamic_integrated_fraction"])
        archive_cd_mu = float(daily_archive[split, date, "direct_cd"]["mu_cd"])
        means = {
            "direct_cd": (archive_cd_mu, rates["cd"][day], ""),
            "matched_ab": (archive_cd_mu, rates["cd"][day], ""),
            "all_fixed": (mu_all_old * fixed, mu_all_new * fixed, fixed),
            "all_dynamic": (mu_all_old * dynamic, mu_all_new * dynamic, dynamic),
        }
        for arm, (mu_old, mu_new, fraction) in means.items():
            baseline = daily_archive[split, date, arm]
            if int(baseline["n_cd"]) != n_cd:
                raise ValueError(f"The archived {arm} C+D count differs for {name}/{date}")
            equal(mu_old, float(baseline["mu_cd"]), f"archived C+D mean {name}/{date}/{arm}")
            row = shared_row(name, split, date, arm, n_cd, mu_old, mu_new, float(baseline["count_nll"]))
            spatial = float(baseline["spatial_nll_sum"])
            factorial = float(baseline["factorial_correction"])
            joint_old = float(baseline["joint_nll"])
            equal(joint_old, row["count_nll_with_face"] + spatial + factorial, f"archived joint {name}/{date}/{arm}")
            joint_new = row["count_nll_without_face"] + spatial + factorial
            delta_joint = joint_new - joint_old
            equal(delta_joint, row["delta_count_nll"], f"fixed space joint delta {name}/{date}/{arm}")
            max_joint_error = max(max_joint_error, abs(delta_joint - row["delta_count_nll"]))
            cd_rows.append({**row, "fixed_or_dynamic_high_fraction_unchanged": fraction,
                            "spatial_nll_sum_unchanged": spatial, "voxel_factorial_correction_unchanged": factorial,
                            "joint_nll_with_face": joint_old, "joint_nll_without_face": joint_new,
                            "delta_joint_nll": delta_joint})

    split_audit = {split: {"days": int(mask.sum()), "all_events": int(observed["all"][mask].sum()),
                           "cd_events": int(observed["cd"][mask].sum())}
                   for split, mask in zip(SPLITS, (train, validation, evaluation), strict=True)}
    for split, totals in split_audit.items():
        if any(stored["split"][split][key] != value for key, value in totals.items()):
            raise ValueError(f"The archived counts by split differ for {name}/{split}")
    audit = {"site": name, "cohort": SITES[name], "splits": split_audit,
             "catalog_source_hashes": site.source_hashes,
             "main_archive_sha256": {path.name: sha(path) for path in (audit_file, activity_file, daily_file)},
             "drop_column": x_column, "archive_rate": stored["activity_rate"], "without_face_rate": fit,
             "max_abs_delta_joint_minus_delta_count": max_joint_error}
    return full_activity, cd_rows, audit


def summaries(rows, joint):
    groups = defaultdict(list)
    for row in rows:
        groups[row["site"], row["split"], row["arm"]].append(row)
    metrics = ("mu_with_face", "mu_without_face", "delta_mu",
               "count_nll_with_face", "count_nll_without_face", "delta_count_nll")
    if joint:
        metrics = (*metrics, "joint_nll_with_face", "joint_nll_without_face", "delta_joint_nll")
    for (site, split, arm), group in sorted(groups.items()):
        yield {"site": site, "split": split, "arm": arm, "n_days": len(group),
               "observed_total": sum(row["n_observed"] for row in group),
               "observed_mean": np.mean([row["n_observed"] for row in group]),
               **{metric: np.mean([row[metric] for row in group]) for metric in metrics}}


def paired(activity, cd_rows):
    for site in SITES:
        for arm in ("all_activity", *CD_ARMS):
            source = activity if arm == "all_activity" else cd_rows
            joint = arm != "all_activity"
            groups = defaultdict(list)
            metrics = ("mu", "count_nll", "joint_nll") if joint else ("mu", "count_nll")
            for row in source:
                if row["site"] != site or row["arm"] != arm:
                    continue
                for variant in ("with_face", "without_face"):
                    groups[row["split"], variant].append({"date": row["date"],
                                                          **{metric: row[f"{metric}_{variant}"] for metric in metrics}})
            comparisons = (("without_face", "with_face"),)
            for row in pair_summary(groups, comparisons, metrics):
                yield {"site": site, "arm": arm, **row}


def main():
    protocol_path = OUT / "protocol_lock.json"
    protocol = read_json(protocol_path)
    if sha(OUT / protocol["protocol"]) != protocol["sha256"]:
        raise RuntimeError("Locked activity-stability protocol was changed")
    parent_protocol = main_lock()
    activity, cd, audits = [], [], {}
    for site in SITES:
        print(f"{site}: refitting midnight rates with the absolute face X removed", flush=True)
        all_daily, cd_daily, audit = replay_site(site, parent_protocol)
        activity.extend(all_daily)
        cd.extend(cd_daily)
        audits[site] = audit
    write_csv(OUT / "activity_daily.csv", activity)
    write_csv(OUT / "cd_daily.csv", cd)
    write_csv(OUT / "activity_summary.csv", list(summaries(activity, joint=False)))
    write_csv(OUT / "cd_summary.csv", list(summaries(cd, joint=True)))
    write_csv(OUT / "paired_intervals.csv", list(paired(activity, cd)))
    dependencies = [Path(__file__), protocol_path, MAIN / "protocol_lock.json", MAIN / "replay.py",
                    MAIN / "activity.py", ROOT / "temporal.py", ROOT / "catalog.py"]
    serialize(OUT / "input_audit.json", {
        "protocol_lock": protocol, "main_protocol_lock": parent_protocol,
        "dependencies_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in dependencies},
        "sites": audits,
        "change": "Remove absolute D-2 face X and its missingness indicator from the rate design by omitting its data.",
        "delta": "without absolute face X minus archived with face X",
        "bootstrap": {"seed": 63061208, "draws": 5000, "blocks": ["14_calendar_days", "calendar_month"]},
    })
    print(f"Wrote {len(activity)} all-activity dates and {len(cd)} C+D date/arm comparisons", flush=True)


if __name__ == "__main__":
    main()
