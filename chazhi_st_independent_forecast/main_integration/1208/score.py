"""Lock March-only fusion weights and score frozen 1208 holdout probabilities."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
ADAPTIVE = WORKSPACE / "chazhi_st_adaptive_octree/adaptive_kde"
STAT_LOCK = ADAPTIVE / "results/selection.json"
NEURAL = WORKSPACE / "chazhi_st_release_benchmark/reference_1208/event_masses.csv"
V4 = WORKSPACE / "chazhi_st_event_process/results/v4_energy_attribution/1208/event_scores.csv"
STAT_HOLDOUT = PROJECT / "replacement_check/1208_wider_budget_events.csv"
MANUSCRIPT = PROJECT / "replacement_check/1208_xyz_mixture_events.csv"
AB = WORKSPACE / "chazhi_1208_new6/results/new6_kde_matched_ablation_v1/event_metrics.csv"
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
LOG_VOLUME = math.log(125.0)
WEIGHTS = [n / 20 for n in range(21)]
FAMILIES = [(stat, neural) for stat in ("fixed", "local") for neural in ("XYZ_MS", "XYZ")]
BASELINES = ["fixed", "local", "XYZ_MS", "XYZ", "manuscript_90AB_10XYZ"]


def table(path):
    return pd.read_csv(path, dtype={"site": str, "event_id": str})


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge_target(left, right, name, value):
    combined = left.merge(right.loc[:, KEYS + [value]].rename(columns={value: name}),
                          on=KEYS, how="outer", validate="one_to_one", indicator=True)
    if not combined["_merge"].eq("both").all():
        raise ValueError(f"Event, date, source row or voxel mismatch for {name}")
    return combined.drop(columns="_merge")


def validation_statistics():
    sys.path.insert(0, str(ADAPTIVE))
    import run as adaptive

    lock = json.loads(STAT_LOCK.read_text(encoding="utf-8-sig"))
    if lock["files"] != adaptive.source_fingerprints():
        raise ValueError("Frozen adaptive bandwidth inputs changed")
    alpha = lock["selected"]["1208"]["local"]
    site, frozen, by_id = adaptive.get_site("1208")
    dates, by_day = adaptive.cohort(site, "validation")
    widths = adaptive.bandwidths(frozen)
    records = []
    for day, events in by_day.items():
        arms, history, weights = adaptive.history(frozen, day)
        fixed = arms["raw_dynamic"]
        scales = adaptive.scales_from_history(history, weights, widths, alpha)
        local = adaptive.rescale_frozen(fixed, site, widths, scales)
        cells = site.voxels[events]
        keys = pd.DataFrame([by_id[str(site.event_ids[index])] for index in events])[KEYS]
        keys[KEYS[2:]] = keys[KEYS[2:]].astype(int)
        np.testing.assert_array_equal(keys[["ix", "iy", "iz"]], cells)
        records.append(keys.assign(fixed=-np.log(fixed.at_cells(cells)), local=-np.log(local.at_cells(cells))))
    result = pd.concat(records, ignore_index=True)
    saved = table(V4).query("split == 'validation' and method == 'raw_dynamic'")
    checked = merge_target(result, saved, "archived", "mass_nll")
    np.testing.assert_allclose(checked.fixed, checked.archived, atol=1e-12, rtol=0)
    if len(dates) != 31 or len(result) != 56 or result.date.nunique() != 24:
        raise ValueError("Unexpected March validation support")
    return result


def endpoint_tables(split):
    neural = table(NEURAL).query("site == '1208' and split == @split")
    if split == "validation":
        events = validation_statistics()
    else:
        archive = table(STAT_HOLDOUT)
        fixed = archive.query("method == 'v4_marked'").loc[:, KEYS + ["mass_nll"]].rename(columns={"mass_nll": "fixed"})
        events = merge_target(fixed, archive.query("method == 'local_marked'"), "local", "mass_nll")
    for arm in ("XYZ_MS", "XYZ"):
        events = merge_target(events, neural.query("spatial_arm == @arm"), arm, "ensemble_voxel_mass_nll")
    if split == "validation":
        kde = table(AB).query("view == 'XYZ' and split == 'validation' and arm == 'KDE'")
        events = events.merge(kde[["date", "event_id", "source_row", "density_nll"]],
                              on=["date", "event_id", "source_row"], how="outer", validate="one_to_one")
        events["manuscript_90AB_10XYZ"] = mix(events["density_nll"] - LOG_VOLUME, events.XYZ, 0.1)
        events = events.drop(columns="density_nll")
    else:
        events = merge_target(events, table(MANUSCRIPT), "manuscript_90AB_10XYZ", "mass_nll")
    expected = (24, 56) if split == "validation" else (65, 105)
    if (events.date.nunique(), len(events)) != expected or not np.isfinite(events[BASELINES]).all().all():
        raise ValueError(f"Incomplete or nonfinite {split} endpoints")
    return events.sort_values(KEYS).reset_index(drop=True)


def mix(stat, neural, neural_weight):
    if neural_weight in (0, 1):
        return (stat, neural)[int(neural_weight)]
    return -np.logaddexp(math.log1p(-neural_weight) - stat, math.log(neural_weight) - neural)


def select():
    val = endpoint_tables("validation")
    rows = []
    choices = {}
    for stat, neural in FAMILIES:
        label = f"{stat}_{neural}"
        losses = [(float(mix(val[stat], val[neural], weight).mean()) + LOG_VOLUME, weight) for weight in WEIGHTS]
        loss, chosen = min(losses)
        choices[label] = {"stat": stat, "neural": neural, "neural_weight": chosen, "validation_density_nll": loss}
        rows.extend({"family": label, "neural_weight": weight, "selected": int(chosen == weight), "density_nll": score}
                    for score, weight in losses)
    primary_family = min((choices[key]["validation_density_nll"], key) for key in ("fixed_XYZ_MS", "local_XYZ_MS"))[1]
    results = pd.DataFrame(rows)
    paths = (NEURAL, V4, STAT_LOCK, AB, Path(__file__))
    lock = {"selection_days": 31, "positive_days": 24, "events": 56, "weights": WEIGHTS,
            "tie_rule": "smaller neural weight; fixed precedes local for identical family scores",
            "primary_family": primary_family, "choices": choices,
            "validation_baselines_density_nll": {arm: float(val[arm].mean() + LOG_VOLUME) for arm in BASELINES},
            "source_sha256": {path.relative_to(WORKSPACE).as_posix(): sha(path) for path in paths}}
    results.to_csv(HERE / "validation_candidates.csv", index=False)
    val.to_csv(HERE / "validation_endpoints_mass_nll.csv", index=False)
    lock["validation_endpoints_sha256"] = sha(HERE / "validation_endpoints_mass_nll.csv")
    (HERE / "selection.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(choices, indent=2))


def load_lock():
    lock = json.loads((HERE / "selection.json").read_text(encoding="utf-8"))
    for relative, expected in lock["source_sha256"].items():
        if sha(WORKSPACE / relative) != expected:
            raise ValueError(f"Validation lock input changed: {relative}")
    if sha(HERE / "validation_endpoints_mass_nll.csv") != lock["validation_endpoints_sha256"]:
        raise ValueError("Validation endpoint values changed")
    return lock


def evaluate():
    lock = load_lock()
    events = endpoint_tables("evaluation")
    for label, choice in lock["choices"].items():
        events[label] = mix(events[choice["stat"]], events[choice["neural"]], choice["neural_weight"])
    arms = [*BASELINES, *lock["choices"]]
    for arm in arms:
        events[arm] += LOG_VOLUME
    rows = []
    dates = pd.to_datetime(events.date)
    for block, indices in (("14d", (dates - pd.Timestamp("2023-04-01")).dt.days // 14), ("month", dates.dt.month)):
        _, bins = np.unique(indices, return_inverse=True)
        counts = np.bincount(bins)
        draws = np.random.default_rng(63061208).integers(len(counts), size=(10000, len(counts)))
        for arm in lock["choices"]:
            for ref in ("manuscript_90AB_10XYZ", "XYZ_MS", lock["choices"][arm]["stat"]):
                delta = events[arm] - events[ref]
                summed = np.bincount(bins, weights=delta)
                sampled = summed[draws].sum(axis=1) / counts[draws].sum(axis=1)
                lo, hi = np.quantile(sampled, [0.025, 0.975])
                rows.append({"candidate": arm, "reference": ref, "block": block, "blocks": len(counts),
                             "delta_nll": delta.mean(), "lower": lo, "upper": hi})
    events.to_csv(HERE / "evaluation_event_density_nll.csv", index=False)
    pd.DataFrame(rows).to_csv(HERE / "evaluation_paired.csv", index=False)
    summary = pd.DataFrame({"arm": arms, "events": len(events), "density_nll": [events[arm].mean() for arm in arms]})
    summary.to_csv(HERE / "evaluation_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "evaluate"))
    phase = parser.parse_args().phase
    (select if phase == "select" else evaluate)()
