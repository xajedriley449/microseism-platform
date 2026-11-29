"""Recompute archived count forecasts over the locked, fixed-XYZ support."""

from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
V1 = OUT.parent / "v1"
sys.path.insert(0, str(ROOT))

from catalog import load_site
from frozen_compare import (CANONICAL_KEYS, DAILY_SOURCES, FROZEN_SPATIAL, LAGGED_T_SPATIAL,
                            SEEDS, SIBLING, add_unique, frozen_cells, load_frozen_daily,
                            load_frozen_events, read_rows)


CONFIG = {"6306": ("strict", "T_Dminus2_all", 254, 137),
          "1208": ("primary", "KDE", 120, 105)}
ARCHIVED = ("mining_recent_day", "recent_day", "mining", "history9")
SCALING = "results/new6_hm_scale_calibration_v1"
COUNT_INTEGRATION = "results/new6_count_field_integration_v1/daily_predictions.csv"
OLD_HM_FEATURES = (
    "results/multiview_count_head_v1/input_channel_manifest.json",
    "results/height_memory_count_v1/input_feature_manifest.json",
)
BOOTSTRAP_DRAWS = 5000
RANDOM_SEED = 63061208
METRICS = ("count_nll", "brier", "joint_nll")


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def verify_space_archives():
    definitions = (
        ("6306", LAGGED_T_SPATIAL.replace("event_metrics.csv", "protocol.json"), "source_sha256"),
        ("1208", FROZEN_SPATIAL.replace("event_metrics.csv", "protocol.json"), "source_hashes"),
    )
    artifacts, checks = [], {}
    for site, relative, key in definitions:
        root = SIBLING[site]
        path = root / relative
        protocol = read_json(path)
        hashes = protocol[key]
        for name, stored in hashes.items():
            if digest(root / name.replace("\\", "/")) != stored:
                raise ValueError(f"Frozen spatial source changed: {site}/{name}")
        artifacts.append(path)
        checks[site] = {"protocol": relative, "nested_hashes_verified": len(hashes)}
    return artifacts, checks


def save(path, rows):
    if not rows:
        raise ValueError(f"No output for {path}")
    with (OUT / path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def poisson_nll(mu, n):
    if not (math.isfinite(mu) and mu > 0):
        raise ValueError("Daily Poisson mean must be finite and positive")
    return mu - n * math.log(mu) + math.lgamma(n + 1)


def check_equal(got, expected, context, tolerance=1e-11):
    if not math.isclose(got, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"{context}: {got} vs {expected}")


def hm_scale(baseline, audit):
    root = SIBLING["6306"]
    paths = [root / SCALING / filename for filename in ("fit_protocol.json", "daily_predictions.csv")]
    protocol = read_json(paths[0])
    if (protocol["fit_split"] != "validation" or protocol["evaluation_used_for_fit"]
            or set(protocol["coefficients"]) != SEEDS
            or protocol["input_sha256"] != digest(root / COUNT_INTEGRATION)):
        raise ValueError("Cannot reconcile provenance of the validation-scaled HM")
    archive = defaultdict(dict)
    for row in read_rows(paths[1]):
        add_unique(archive[row["method"], row["date"]], row["seed"], row)
    result = {}
    val = {seed: {"n": 0, "mu": 0.0, "days": 0} for seed in SEEDS}
    for (method, day), scaled in sorted(archive.items()):
        if method != "HM_scaled":
            continue
        hm = archive["HM", day]
        if scaled.keys() != SEEDS or hm.keys() != SEEDS:
            raise ValueError(f"Incomplete scaled HM seeds on {day}")
        expected = baseline[day]
        for seed in sorted(SEEDS):
            native, adjusted = hm[seed], scaled[seed]
            for row in (native, adjusted):
                if int(row["catalog_count"]) != expected["n_cd"] or row["split"] != expected["split"]:
                    raise ValueError(f"The scaled HM archive disagrees on catalog counts on {day}")
                check_equal(float(row["poisson_nll"]),
                            poisson_nll(float(row["mu"]), expected["n_cd"]), "stored scaled-HM score")
            check_equal(float(adjusted["mu"]), float(native["mu"]) * protocol["coefficients"][seed],
                        f"scaled vs raw HM seed {seed} on {day}")
            if native["split"] == "validation":
                val[seed]["n"] += expected["n_cd"]
                val[seed]["mu"] += float(native["mu"])
                val[seed]["days"] += 1
        check_equal(np.mean([float(row["mu"]) for row in hm.values()]), expected["mu"], f"raw HM on {day}")
        check_equal(np.mean([float(row["poisson_nll"]) for row in hm.values()]), expected["count_nll"],
                    f"raw HM archived score on {day}")
        result[day] = {"mu": float(np.mean([float(row["mu"]) for row in scaled.values()])),
                       "count_nll": float(np.mean([float(row["poisson_nll"]) for row in scaled.values()])),
                       "n_cd": expected["n_cd"], "split": expected["split"]}
    for seed, stat in val.items():
        check_equal(stat["n"] / stat["mu"], protocol["coefficients"][seed], "validation-only coefficient audit")
    audit["validation_scaled_hm"] = {"status": "archive_verified", "coefficients": protocol["coefficients"],
                                     "validation_reconciliation": val, "archived_days": len(result)}
    return result


def v1_index(rows, cohort, columns):
    index = {}
    for row in rows:
        if row["cohort"] == cohort and row["split"] == "evaluation" and row["method"] in columns:
            add_unique(index, (row["date"], row["method"]), row)
    return index


def catalog_index(site):
    rows = defaultdict(dict)
    counts = np.zeros(len(site.dates), dtype=int)
    for index in np.flatnonzero(site.energy_j >= 10_000):
        day = int(site.times[index])
        key = site.dates[day].isoformat()
        add_unique(rows[key], site.event_ids[index], tuple(site.voxels[index]))
        counts[day] += 1
    return rows, counts


def site_rows(name, daily, events, published_cohort, v1meta):
    cohort, spatial_arm, expected_days, expected_events = CONFIG[name]
    site = load_site(name)
    if site.source_hashes != v1meta["source_hashes"]:
        raise ValueError(f"Source catalog or coverage inputs changed since v1 for {name}")
    eligibility = site.strict if cohort == "strict" else site.primary
    indexes = np.flatnonzero(eligibility & (site.split == "evaluation"))
    dates = {site.dates[index].isoformat(): int(index) for index in indexes}
    previous_dates = {row["date"] for row in published_cohort if row["split"] == "evaluation" and row[cohort] == "1"}
    if set(dates) != previous_dates:
        raise ValueError(f"Cohort changed relative to v1 for {name}")
    truth_by_day, cd_per_day = catalog_index(site)
    cells = frozen_cells(name)
    frozen_events = load_frozen_events(name, cells)
    counts, frozen_joint = load_frozen_daily(name, frozen_events, cells)
    space_by_day = defaultdict(dict)
    for (day, event), row in frozen_events[spatial_arm].items():
        if row["split"] == "evaluation":
            add_unique(space_by_day[day], event, row["spatial_nll"])
    all_cd_events = defaultdict(dict)
    for row in events:
        if row["cohort"] == cohort and row["split"] == "evaluation" and row["method"] == "static":
            xyz = tuple(int(row[f"i{axis}"]) for axis in "xyz")
            add_unique(all_cd_events[row["date"]], row["event_id"], xyz)
    v1 = v1_index(daily, cohort, ARCHIVED)
    audit = {"cohort": cohort, "fixed_space": spatial_arm, "planned_days": int(expected_days),
             "planned_events": expected_events, "source_sha256": site.source_hashes,
             "candidate_date_count": len(dates)}
    scaled = hm_scale(counts["HM"], audit) if name == "6306" else {}
    scored, support, paired_days = [], [], []
    for day, index in dates.items():
        truth_cells = truth_by_day[day]
        n = len(truth_cells)
        no_archive = [method for method in ARCHIVED if (day, method) not in v1]
        missing_base = [method for method in ("history9", "HM") if counts[method].get(day) is None]
        reason = "matched"
        if no_archive or missing_base:
            reason = "missing_count_archive:" + ",".join(no_archive + missing_base)
        elif set(truth_cells) != set(space_by_day[day]):
            reason = "fixed_space_event_keys_differ"
        elif truth_cells != all_cd_events[day] or any(
            cells[(day, key)][0] != xyz for key, xyz in truth_cells.items()
        ):
            reason = "catalog_voxel_keys_differ"
        elif (any(int(v1[day, method]["n_cd"]) != n for method in ARCHIVED)
              or any(counts[method][day]["n_cd"] != n or counts[method][day]["split"] != "evaluation"
                     for method in ("history9", "HM"))):
            reason = "frozen_or_v1_target_differs"
        support.append({"site": name, "cohort": cohort, "date": day, "status": reason, "n_cd": n,
                        "v1_event_keys": len(all_cd_events[day]), "fixed_space_event_keys": len(space_by_day[day]),
                        "has_scaled_hm": int(day in scaled)})
        if reason == "matched":
            paired_days.append((day, index, n, truth_cells))
    if not paired_days:
        raise ValueError(f"No comparable {name} dates")
    scaled_covered = sum(day in scaled for day, _, _, _ in paired_days)
    use_scaled = scaled_covered == len(paired_days)
    if name == "6306":
        audit["validation_scaled_hm"].update({"matching_days": scaled_covered, "used": use_scaled})
    else:
        audit["validation_scaled_hm"] = {"status": "no compatible paper archive", "matching_days": 0, "used": False}
    for day, index, n, truth_cells in paired_days:
        keys = sorted(truth_cells)
        spatial_nll = math.fsum(space_by_day[day][key] for key in keys)
        correction = math.fsum(math.lgamma(k + 1) for k in Counter(truth_cells.values()).values()) - math.lgamma(n + 1)
        fixed_offset = spatial_nll + correction
        ref = frozen_joint[f"history9+{spatial_arm}"][day]
        check_equal(fixed_offset, ref["joint_nll"] - ref["count_nll"], f"Fixed spatial offset {name} {day}")
        check_equal(counts["history9"][day]["mu"], float(v1[day, "history9"]["mu"]), f"history9 vs v1 {name} {day}")
        check_equal(counts["history9"][day]["mu"], np.sum(cd_per_day[index - 9:index]) / 9 + 1e-6,
                    f"history9 vs canonical 9d count {name} {day}")
        means = {key: (float(v1[day, key]["mu"]), float(v1[day, key]["count_nll"]))
                 for key in ARCHIVED if key != "history9"}
        for key in ("history9", "HM"):
            means[key] = (counts[key][day]["mu"], counts[key][day]["count_nll"])
        if use_scaled:
            means["HM_scaled"] = (scaled[day]["mu"], scaled[day]["count_nll"])
        for method, (mu, archived_loss) in means.items():
            loss = poisson_nll(mu, n)
            if method not in ("HM", "HM_scaled"):
                check_equal(loss, archived_loss, f"{method} archived loss {name} {day}")
            p = -math.expm1(-mu)
            scored.append({"site": name, "cohort": cohort, "split": "evaluation", "date": day, "method": method,
                           "n_cd": n, "occurred": int(n > 0), "mu_cd": mu, "count_nll": loss,
                           "archived_seed_mean_count_nll": archived_loss, "p_at_least_one": p,
                           "brier": (p - int(n > 0)) ** 2, "fixed_space": spatial_arm,
                           "spatial_mass_nll": spatial_nll, "voxel_factorial_correction": correction,
                           "fixed_spatial_offset": fixed_offset, "joint_nll": loss + fixed_offset})
    audit.update({"retained_days": len(paired_days), "retained_cd_events": sum(item[2] for item in paired_days),
                  "retained_positive_days": sum(item[2] > 0 for item in paired_days),
                  "first_retained": paired_days[0][0], "last_retained": paired_days[-1][0],
                  "counts_match_plan": (expected_days, expected_events) ==
                    (len(paired_days), sum(item[2] for item in paired_days)),
                  "pairing_status_counts": dict(Counter(row["status"] for row in support))})
    return scored, support, audit


def group_scores(rows):
    groups = defaultdict(dict)
    for row in rows:
        add_unique(groups[row["site"], row["method"]], row["date"], row)
    return groups


def performance(groups):
    for (site, method), days in sorted(groups.items()):
        rows = list(days.values())
        yield {"site": site, "cohort": rows[0]["cohort"], "method": method, "n_days": len(rows),
               "cd_events": sum(row["n_cd"] for row in rows), "positive_days": sum(row["occurred"] for row in rows),
               "expected_cd_events": math.fsum(row["mu_cd"] for row in rows),
               "mean_forecast_occurrence": np.mean([row["p_at_least_one"] for row in rows]),
               "observed_occurrence": np.mean([row["occurred"] for row in rows]),
               **{metric: np.mean([row[metric] for row in rows]) for metric in METRICS},
               "archived_seed_mean_count_nll": np.mean([row["archived_seed_mean_count_nll"] for row in rows])}


def paired(groups):
    rng = np.random.default_rng(RANDOM_SEED)
    for name in CONFIG:
        candidate = "mining_recent_day"
        anchor = groups[name, candidate]
        days = sorted(anchor)
        ordinals = np.array([date.fromisoformat(day).toordinal() for day in days])
        schemes = {"day": ordinals, "14_calendar_days": (ordinals - ordinals[0]) // 14,
                   "calendar_month": np.array([day[:7] for day in days])}
        resamples = {}
        for label, codes in schemes.items():
            _, inverses = np.unique(codes, return_inverse=True)
            sizes = np.bincount(inverses)
            draws = rng.integers(len(sizes), size=(BOOTSTRAP_DRAWS, len(sizes)))
            resamples[label] = (inverses, sizes, draws, sizes[draws].sum(axis=1))
        method_refs = [(candidate, method) for site, method in groups if site == name and method != candidate]
        for method, reference in (*method_refs, ("recent_day", "history9")):
            left, right = groups[name, method], groups[name, reference]
            if left.keys() != anchor.keys() or right.keys() != anchor.keys():
                raise ValueError(f"Unequal comparison dates for {name}/{method}/{reference}")
            diffs = {metric: np.array([left[day][metric] - right[day][metric] for day in days]) for metric in METRICS}
            np.testing.assert_allclose(diffs["joint_nll"], diffs["count_nll"], rtol=0, atol=2e-13)
            for metric, values in diffs.items():
                for scheme, (indices, sizes, draws, denoms) in resamples.items():
                    totals = np.bincount(indices, weights=values)
                    replicate = totals[draws].sum(axis=1) / denoms
                    lo, hi = np.quantile(replicate, [0.025, 0.975]) if len(sizes) >= 4 else (None, None)
                    yield {"site": name, "cohort": anchor[days[0]]["cohort"], "method": method,
                           "reference": reference, "metric": metric, "bootstrap": scheme, "n_days": len(days),
                           "n_blocks": len(sizes), "delta": values.mean(), "lo95": lo, "hi95": hi}


def main():
    protocol = read_json(OUT / "protocol_lock.json")
    if digest(OUT / protocol["protocol"]) != protocol["sha256"]:
        raise RuntimeError("The locked protocol was changed")
    v1_inputs = [V1 / name for name in ("daily_scores.csv", "event_scores.csv", "cohort.csv", "run_metadata.json",
                                        "frozen_comparison_protocol.json")]
    artifacts = [*v1_inputs, Path(__file__), OUT / "protocol_lock.json", ROOT / "catalog.py", ROOT / "frozen_compare.py"]
    daily, events, cohort = [read_rows(path) for path in v1_inputs[:3]]
    meta = read_json(v1_inputs[3])
    frozen_previous = read_json(v1_inputs[4])["source_sha256"]
    for name, sha256 in frozen_previous.items():
        source = ROOT.parent / name
        if digest(source) != sha256:
            raise ValueError(f"Frozen file changed since v1: {name}")
        artifacts.append(source)
    for name in CONFIG:
        artifacts.extend(SIBLING[name] / rel for rel in (DAILY_SOURCES[name], FROZEN_SPATIAL))
    space_artifacts, space_checks = verify_space_archives()
    artifacts.extend(space_artifacts)
    artifacts.extend(SIBLING["6306"] / rel for rel in (
        CANONICAL_KEYS, LAGGED_T_SPATIAL,
        f"{SCALING}/fit_protocol.json", f"{SCALING}/daily_predictions.csv", COUNT_INTEGRATION,
    ))
    artifacts.extend(SIBLING["1208"] / rel for rel in (
        "results/new6_count_heads_v1/protocol.json", FROZEN_SPATIAL.replace("event_metrics.csv", "selection.json"),
    ))
    artifacts.extend(ROOT.parent / "chazhi_6306_new4" / rel for rel in OLD_HM_FEATURES)
    rows, support, audit = [], [], {}
    for name in CONFIG:
        print(f"Checking {name} archived rates, fixed XYZ and cohort", flush=True)
        result, dates, checks = site_rows(name, *[
            [row for row in table if row["site"] == name] for table in (daily, events, cohort)
        ], meta["sites"][name])
        rows.extend(result)
        support.extend(dates)
        audit[name] = checks
    groups = group_scores(rows)
    save("daily_replay.csv", rows)
    save("date_audit.csv", support)
    save("summary.csv", list(performance(groups)))
    save("paired_intervals.csv", list(paired(groups)))
    meta = {"protocol_lock": protocol, "sites": audit,
            "run_source_sha256": {path.relative_to(ROOT.parent).as_posix(): digest(path) for path in sorted(set(artifacts))},
            "fixed_space_source_checks": space_checks,
            "daily_seed_aggregation": "arithmetic mean of archived Poisson means, then score",
            "archived_HM_input_timing": {"6306": "inherits target-day mining proxy; issue-time availability unverified",
                                         "1208": "uses lagged advance D-8 through D-2"},
            "history": "previously inspected historical holdouts; archived rates only",
            "count_to_occurrence": "P(N>=1)=1-exp(-mu); occurrence outcome 1{n_cd>0}",
            "bootstrap": {"replicates": BOOTSTRAP_DRAWS, "seed": RANDOM_SEED},
            "numeric_checks": {"fixed_joint_delta_equals_count_delta": True,
                               "history9_matches_catalog_and_both_archives": True}}
    (OUT / "input_audit.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                          encoding="utf-8")
    print(f"Finished {len(support)} candidate dates and {len(rows)} scored date/method pairs", flush=True)


if __name__ == "__main__":
    main()
