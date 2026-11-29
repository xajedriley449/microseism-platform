"""Pair new experiments with stored spatial and count baselines on common support."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
from statistics import mean


ROOT = Path(__file__).resolve().parent
SIBLING = {site: ROOT.parent / f"chazhi_{site}_new6" for site in ("6306", "1208")}
EVENT_METRICS = "spatial_nll", "hit_5", "hit_10"
GROUP_COLUMNS = "site", "cohort", "split", "method"
SEEDS = {"42", "43", "44"}
FROZEN_SPATIAL = "results/new6_kde_matched_ablation_v1/event_metrics.csv"
LAGGED_T_SPATIAL = "results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
CANONICAL_KEYS = "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
DAILY_SOURCES = {
    "6306": "results/new6_count_field_reporting_correction_v1/joint_verified.csv",
    "1208": "results/new6_count_heads_v1/joint_daily.csv",
}
MIXTURE_ANCHORS = {"6306": ("T_ensemble", "KDE_AB"), "1208": ("KDE",)}
MIXTURE_WEIGHTS = (0., .05, .10, .20, .35, .50, .75, 1.)
COUNT_SWAP_ANCHORS = {"6306": ("HM+T_ensemble", "history9+KDE_AB"), "1208": ("history9+KDE",)}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def add_unique(mapping, key, value):
    if key in mapping:
        raise ValueError(f"Duplicate score key: {key}")
    mapping[key] = value


def as_hit(value):
    if value in ("True", "true", "TRUE"):
        return 1.0
    if value in ("False", "false", "FALSE"):
        return 0.0
    return float(value)


def bin_edges(lo, hi, step):
    width = hi - lo
    return [lo + j * step for j in range(math.ceil(width / step))] + [hi]


def frozen_cells(site):
    root = SIBLING[site]
    cells = {}
    if site == "6306":
        config = json.loads((root / "config/domain.json").read_text(encoding="utf-8-sig"))
        xy = config["xy_cell_m"]
        z = config["z_nominal_cell_m"]
        edges = [bin_edges(config[f"{axis}_min_m"], config[f"{axis}_max_m"], step)
                 for axis, step in zip("xyz", (xy, xy, z), strict=True)]
        for row in read_rows(root / CANONICAL_KEYS):
            indices = tuple(int(row[f"i{axis}"]) for axis in "xyz")
            volume = math.prod(edge[i + 1] - edge[i] for i, edge in zip(indices, edges, strict=True))
            add_unique(cells, (row["date"], row["event_id"]), (indices, volume))
        return cells

    config = json.loads((root / "config/spatial_pilot.json").read_text(encoding="utf-8-sig"))
    grid = config["grid"]
    step = grid["cell_m"]
    edges = [bin_edges(lo, hi, step) for lo, hi in grid["bounds_xyz_m"]]
    for row in read_rows(root / "data/source/events_local.csv"):
        xyz = tuple(float(row[axis]) for axis in ("local_x_m", "local_y_m", "z_m"))
        if all(edge[0] <= x <= edge[-1] for x, edge in zip(xyz, edges, strict=True)):
            indices = tuple(min(bisect_right(edge, x) - 1, len(edge) - 2)
                            for x, edge in zip(xyz, edges, strict=True))
            add_unique(cells, (row["timestamp"][:10], row["event_id"]), (indices, step ** 3))
    return cells


def load_frozen_events(site, cells):
    root = SIBLING[site]
    rows = read_rows(root / FROZEN_SPATIAL)
    if site == "6306":
        rows.extend(row for row in read_rows(root / LAGGED_T_SPATIAL)
                    if row["method"] in ("T_Dminus2_all", "T_Dminus2_geometry"))
    grouped = defaultdict(dict)
    for row in rows:
        if row["view"] != "XYZ":
            continue
        key = row["date"], row["event_id"]
        if site == "6306":
            budget = float(row["budget"])
            if budget not in (0.05, 0.1):
                continue
            method = "T_ensemble" if row["method"] == "T" else row["method"]
            add_unique(grouped[method, key, row["split"]], budget, row)
        else:
            method = {"XYZ": "XYZ_seedmean", "KDE": "KDE"}[row["arm"]]
            add_unique(grouped[method, key, row["split"]], row["seed"], row)

    frozen = defaultdict(dict)
    for (method, key, split), variants in grouped.items():
        _, volume = cells[key]
        if site == "6306":
            if variants.keys() != {0.05, 0.1}:
                raise ValueError(f"Missing frozen budgets for {method} {key}")
            at_five, at_ten = variants[0.05], variants[0.1]
            density = float(at_five["density_nll"])
            if density != float(at_ten["density_nll"]):
                raise ValueError(f"Density changes with budget for {method} {key}")
            hit_5, hit_10 = as_hit(at_five["hit"]), as_hit(at_ten["hit"])
        else:
            if method == "XYZ_seedmean" and variants.keys() != SEEDS:
                raise ValueError(f"Missing frozen XYZ seeds for {key}")
            if method == "KDE" and len(variants) != 1:
                raise ValueError(f"Multiple frozen KDE scores for {key}")
            density = mean(float(row["density_nll"]) for row in variants.values())
            hit_5 = mean(as_hit(row["hit_5"]) for row in variants.values())
            hit_10 = mean(as_hit(row["hit_10"]) for row in variants.values())
        add_unique(frozen[method], key, {
            "split": split, "volume": volume, "density_nll": density,
            "spatial_nll": density - math.log(volume), "hit_5": hit_5, "hit_10": hit_10,
        })
    return frozen


def load_frozen_daily(site, events, cells):
    if site == "6306":
        method_col, count_col = "mu_method", "count_poisson_nll_recomputed"
        joint_col = "joint_voxel_poisson_nll_recomputed"
    else:
        method_col, count_col = "method", "count_poisson_nll"
        joint_col = "joint_voxel_poisson_nll"
    path = SIBLING[site] / DAILY_SOURCES[site]
    grouped = defaultdict(dict)
    for row in read_rows(path):
        add_unique(grouped[row[method_col], row["date"]], row["spatial_seed"], row)

    day_events = {}
    by_space = {}
    for method, values in events.items():
        days = defaultdict(dict)
        for (date, event_id), row in values.items():
            days[date][event_id] = (row["spatial_nll"], cells[date, event_id][0])
        event_sets = {date: frozenset(day) for date, day in days.items()}
        if day_events and event_sets != day_events:
            raise ValueError(f"Frozen spatial references have different event keys for {site}")
        day_events = event_sets
        by_space[method] = days

    counts = defaultdict(dict)
    joints = defaultdict(dict)
    for (method, date), replicates in grouped.items():
        if replicates.keys() != SEEDS:
            raise ValueError(f"Missing frozen joint/count replicates for {site} {method} {date}")
        rows = list(replicates.values())
        metadata = {(row["split"], int(row["n_cd"])) for row in rows}
        if len(metadata) != 1:
            raise ValueError(f"Conflicting frozen counts or splits for {site} {method} {date}")
        split, n = metadata.pop()
        truth_ids = day_events.get(date, frozenset())
        base = {
            "split": split, "n_cd": n, "event_ids": truth_ids,
            "mu": mean(float(row["mu"]) for row in rows),
            "count_nll": mean(float(row[count_col]) for row in rows),
        }
        counts[method][date] = base
        if len(truth_ids) != n:
            continue
        if site == "1208":
            joints[f"{method}+XYZ_seedmean"][date] = {
                **base, "joint_nll": mean(float(row[joint_col]) for row in rows),
            }
        space_methods = ["T_ensemble"] if site == "6306" else []
        if method == "history9":
            space_methods.extend(["KDE_AB", "KDE_CD", "T_Dminus2_all", "T_Dminus2_geometry"]
                                 if site == "6306" else ["KDE"])
        for space in space_methods:
            items = by_space[space].get(date, {}).values()
            factorial = sum(math.lgamma(k + 1) for k in Counter(cell for _, cell in items).values())
            score = base["count_nll"] + sum(mass for mass, _ in items) + factorial - math.lgamma(n + 1)
            joints[f"{method}+{space}"][date] = {**base, "joint_nll": score}
    return counts, joints


def score_pair(ours, reference, metric, reason="matched"):
    value = ours.get(metric, "")
    left = (as_hit(value) if metric.startswith("hit_") else float(value)) if value != "" else None
    right = None if reference is None else reference.get(metric)
    if reason == "matched" and (left is None or not math.isfinite(left)):
        reason = "missing_experiment_metric"
    return {
        "metric": metric, "status": reason, "experiment_score": left, "frozen_score": right,
        "delta_experiment_minus_frozen": left - right if reason == "matched" else None,
        "frozen_split": reference["split"] if reference is not None else None,
    }


def pair_events(rows, frozen):
    pairs = []
    seen = {}
    observed = defaultdict(set)
    for row in rows:
        site, date, event = row["site"], row["date"], row["event_id"]
        base = {col: row[col] for col in GROUP_COLUMNS}
        add_unique(seen, (*base.values(), date, event), None)
        observed[site, row["cohort"], row["split"], date].add(event)
        for method, refs in frozen[site].items():
            ref = refs.get((date, event))
            status = "matched"
            volume = row.get("voxel_volume_m3", "")
            if ref is None:
                status = "date_event_key_absent"
            elif volume != "" and not math.isclose(float(volume), ref["volume"], rel_tol=1e-7):
                status = "voxel_volume_mismatch"
            for metric in EVENT_METRICS:
                if metric not in row:
                    continue
                match = score_pair(row, ref, metric, status)
                pairs.append({
                    **base, "date": date, "event_id": event, "reference": method, **match,
                    "frozen_voxel_volume_m3": ref["volume"] if ref else None,
                })
    return pairs, observed


def pair_daily(rows, counts, joints, observed):
    pairs = []
    seen = {}
    for row in rows:
        site, date, n = row["site"], row["date"], int(row["n_cd"])
        base = {col: row[col] for col in GROUP_COLUMNS}
        add_unique(seen, (*base.values(), date), None)
        ids = observed[site, row["cohort"], row["split"], date]
        for metric, methods in (("count_nll", counts[site]), ("joint_nll", joints[site])):
            for method, refs in methods.items():
                ref = refs.get(date)
                status = "matched"
                if ref is None:
                    status = "date_absent_or_frozen_spatial_support_unknown"
                elif ref["n_cd"] != n:
                    status = "count_mismatch"
                elif metric == "joint_nll" and ids != ref["event_ids"]:
                    status = "event_set_mismatch_or_unavailable"
                match = score_pair(row, ref, metric, status)
                pairs.append({
                    **base, "date": date, "reference": method, **match, "n_cd": n,
                    "frozen_n_cd": ref["n_cd"] if ref else None,
                    "experiment_mu": row["mu"], "frozen_mu_seedmean": ref["mu"] if ref else None,
                })
    return pairs


def block_interval(rows):
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["date"][:7]].append(row["delta_experiment_minus_frozen"])
    blocks = [(sum(values), len(values)) for _, values in sorted(blocks.items())]
    if len(blocks) < 2:
        return len(blocks), None, None
    generator = random.Random(20261121)
    replicates = []
    for _ in range(2000):
        sample = generator.choices(blocks, k=len(blocks))
        replicates.append(sum(total for total, _ in sample) / sum(n for _, n in sample))
    replicates.sort()
    return len(blocks), replicates[49], replicates[1949]


def summarize(pairs):
    columns = (*GROUP_COLUMNS, "reference", "metric")
    grouped = defaultdict(list)
    for row in pairs:
        grouped[tuple(row[c] for c in columns)].append(row)
    for group, rows in sorted(grouped.items()):
        valid = [row for row in rows if row["status"] == "matched"]
        reasons = Counter(row["status"] for row in rows if row["status"] != "matched")
        months, lower, upper = block_interval(valid)
        yield {
            **dict(zip(columns, group, strict=True)), "n_experiment": len(rows), "n_matched": len(valid),
            "dates_matched": len({row["date"] for row in valid}), "months_matched": months,
            "experiment_mean": mean(row["experiment_score"] for row in valid) if valid else None,
            "frozen_mean": mean(row["frozen_score"] for row in valid) if valid else None,
            "delta_mean": mean(row["delta_experiment_minus_frozen"] for row in valid) if valid else None,
            "delta_month_block_q025": lower, "delta_month_block_q975": upper,
            "unmatched_status_counts": json.dumps(reasons, sort_keys=True),
        }


def mixture_nll(frozen, experimental, weight):
    if weight == 0:
        return frozen
    if weight == 1:
        return experimental
    a = frozen - math.log1p(-weight)
    b = experimental - math.log(weight)
    return min(a, b) - math.log1p(math.exp(-abs(a - b)))


def mixture_rows(event_pairs):
    groups = defaultdict(dict)
    for row in event_pairs:
        if (row["cohort"] in ("primary", "strict") and row["metric"] == "spatial_nll"
            and row["status"] == "matched" and row["reference"] in MIXTURE_ANCHORS[row["site"]]
            and row["method"] in ("day_grid", "marked_xyz")):
            key = tuple(row[col] for col in ("site", "reference", "cohort", "split"))
            add_unique(groups[key], (row["date"], row["event_id"], row["method"]), row)

    def matched_scores(site, ref, cohort, split):
        group = groups[site, ref, cohort, split]
        scores = []
        for (day, event, method), daily in group.items():
            if method != "day_grid" or (day, event, "marked_xyz") not in group:
                continue
            marked = group[day, event, "marked_xyz"]
            if daily["frozen_score"] != marked["frozen_score"]:
                raise ValueError(f"Inconsistent anchor score for {site}/{ref}/{day}/{event}")
            scores.append((day, daily["frozen_score"], daily["experiment_score"], marked["experiment_score"]))
        return scores

    for site, anchor in sorted({key[:2] for key in groups}):
        validation = matched_scores(site, anchor, "primary", "validation")
        if not validation:
            continue
        tuned_weights = {
            index: min(MIXTURE_WEIGHTS, key=lambda w: mean(mixture_nll(r[1], r[index], w) for r in validation))
            for index in (2, 3)
        }
        day_weight = tuned_weights[2]
        variants = (
            ("day_grid", "validated_day_grid_weight", 2, day_weight, "anchor"),
            ("marked_xyz", "validated_day_grid_weight", 3, day_weight, "anchor"),
            ("marked_xyz", "validated_day_grid_weight", 3, day_weight, "day_grid_mixture"),
            ("marked_xyz", "exploratory_separately_validated_weight", 3, tuned_weights[3], "anchor"),
        )
        for cohort in ("primary", "strict"):
            heldout = matched_scores(site, anchor, cohort, "evaluation")
            if not heldout:
                continue
            for arm, selection, index, weight, compare in variants:
                anchor_mean = mean(r[1] for r in validation)
                valid_mean = mean(mixture_nll(r[1], r[index], weight) for r in validation)
                ours = [mixture_nll(row[1], row[index], weight) for row in heldout]
                reference = ([row[1] for row in heldout] if compare == "anchor" else
                             [mixture_nll(row[1], row[2], day_weight) for row in heldout])
                delta = [a - b for a, b in zip(ours, reference, strict=True)]
                months, lower, upper = block_interval([
                    {"date": r[0], "delta_experiment_minus_frozen": x} for r, x in zip(heldout, delta, strict=True)
                ])
                yield {
                    "site": site, "cohort": cohort, "anchor": anchor, "arm": arm, "weight_selection": selection,
                    "weight_on_experiment": weight, "comparison": compare, "validation_n": len(validation),
                    "validation_anchor_mean": anchor_mean, "validation_mixture_mean": valid_mean,
                    "evaluation_n": len(heldout), "evaluation_months": months, "evaluation_mixture_mean": mean(ours),
                    "evaluation_comparison_mean": mean(reference), "evaluation_delta": mean(delta),
                    "evaluation_delta_month_block_q025": lower, "evaluation_delta_month_block_q975": upper,
                }


def count_replacement_rows(daily_pairs, daily, joints):
    count_method = "mining_recent_day"
    scores = {
        tuple(row[col] for col in ("site", "cohort", "split", "date")): float(row["count_nll"])
        for row in daily if row["method"] == count_method
    }
    groups = defaultdict(list)
    for row in daily_pairs:
        site, cohort, split, day = (row[col] for col in ("site", "cohort", "split", "date"))
        ref = row["reference"]
        if (row["method"] != count_method or row["metric"] != "joint_nll" or row["status"] != "matched"
            or ref not in COUNT_SWAP_ANCHORS[site] or cohort not in ("primary", "strict")):
            continue
        frozen = joints[site][ref][day]
        new_count_nll = scores[site, cohort, split, day]
        delta = new_count_nll - frozen["count_nll"]
        groups[site, cohort, split, ref].append({
            "date": day, "delta_experiment_minus_frozen": delta, "frozen_joint": frozen["joint_nll"],
            "replaced_joint": frozen["joint_nll"] + delta,
        })
    for (site, cohort, split, ref), group in sorted(groups.items()):
        months, lower, upper = block_interval(group)
        yield {
            "site": site, "cohort": cohort, "split": split, "reference": ref, "replacement_count_method": count_method,
            "n_matched": len(group), "months_matched": months,
            "frozen_joint_mean": mean(row["frozen_joint"] for row in group),
            "replaced_joint_mean": mean(row["replaced_joint"] for row in group),
            "delta_mean": mean(row["delta_experiment_minus_frozen"] for row in group),
            "delta_month_block_q025": lower, "delta_month_block_q975": upper,
        }


def run(results):
    if not results.resolve().is_relative_to(ROOT):
        raise ValueError("The results directory must be inside the dedicated experiment workspace")
    experiment_event = read_rows(results / "event_scores.csv")
    experiment_daily = read_rows(results / "daily_scores.csv")
    frozen_event, counts, joints = {}, {}, {}
    source_hashes = {}
    for site in sorted({row["site"] for row in experiment_event + experiment_daily}):
        cells = frozen_cells(site)
        frozen_event[site] = load_frozen_events(site, cells)
        counts[site], joints[site] = load_frozen_daily(site, frozen_event[site], cells)
        sources = [FROZEN_SPATIAL, DAILY_SOURCES[site]]
        if site == "6306":
            sources.extend(["config/domain.json", CANONICAL_KEYS, LAGGED_T_SPATIAL])
        else:
            sources.extend(["config/spatial_pilot.json", "data/source/events_local.csv"])
        source_hashes.update({f"{SIBLING[site].name}/{path}": hashlib.sha256((SIBLING[site] / path).read_bytes()).hexdigest()
                              for path in sources})
    event_pairs, observed = pair_events(experiment_event, frozen_event)
    daily_pairs = pair_daily(experiment_daily, counts, joints, observed)
    common = (*GROUP_COLUMNS, "date", "reference", "metric", "status", "frozen_split",
              "experiment_score", "frozen_score", "delta_experiment_minus_frozen")
    write_rows(results / "frozen_event_matches.csv", (*common, "event_id", "frozen_voxel_volume_m3"), event_pairs)
    write_rows(results / "frozen_daily_matches.csv", (*common, "n_cd", "frozen_n_cd",
               "experiment_mu", "frozen_mu_seedmean"), daily_pairs)
    write_rows(results / "frozen_paired_summary.csv", (*GROUP_COLUMNS, "reference", "metric", "n_experiment",
               "n_matched", "dates_matched", "months_matched", "experiment_mean", "frozen_mean", "delta_mean",
               "delta_month_block_q025", "delta_month_block_q975", "unmatched_status_counts"),
               summarize(event_pairs + daily_pairs))
    write_rows(results / "frozen_mixture_summary.csv", (
        "site", "cohort", "anchor", "arm", "weight_selection", "weight_on_experiment", "comparison",
        "validation_n", "validation_anchor_mean", "validation_mixture_mean", "evaluation_n",
        "evaluation_months", "evaluation_mixture_mean", "evaluation_comparison_mean", "evaluation_delta",
        "evaluation_delta_month_block_q025", "evaluation_delta_month_block_q975",
    ), mixture_rows(event_pairs))
    write_rows(results / "frozen_count_replacement.csv", (
        "site", "cohort", "split", "reference", "replacement_count_method", "n_matched", "months_matched",
        "frozen_joint_mean", "replaced_joint_mean", "delta_mean", "delta_month_block_q025", "delta_month_block_q975",
    ), count_replacement_rows(daily_pairs, experiment_daily, joints))
    protocol = {
        "event_pairing": "Identical site, date, unique catalog event ID and voxel volume when provided. Cohort and split are the experiment group; frozen split is retained in match records.",
        "daily_pairing": "Identical site, date and observed C+D count; joint also requires exactly the same catalog event IDs. Inputs must describe local-midnight 24 h on the canonical site grid.",
        "scores": "Experiment minus frozen: lower is better for NLL, higher for coverage. Frozen mass NLL = density NLL - ln(voxel volume m^3).",
        "coverage": "6306 uses density-ranked physical volume budgets, including the short final Z cell. 1208 uses its 5 m cubes and full-cell budget. Exact ties may depend on the model ranking implementation.",
        "bootstrap": "Paired resampling of matched calendar month blocks, 2,000 draws, seed 20261121; only months with paired observations enter. Subset sizes and intervals are descriptive.",
        "mixtures": {
            "anchors": MIXTURE_ANCHORS, "candidate_experiment_weights": MIXTURE_WEIGHTS,
            "selection": "Select the smallest weight attaining the minimum mean NLL on the intersection of primary validation events for the anchor, day_grid, and marked_xyz. Use probability mass mixtures on the shared grid. Apply the day_grid weight to both arms in primary/strict evaluation. Separately tuned marked_xyz is exploratory. XYZ_seedmean is an average score, so it cannot anchor a probability mixture.",
            "output": "frozen_mixture_summary.csv; delta is mixture minus the indicated anchor or same-weight day_grid mixture on the exact same events.",
        },
        "count_replacement": {
            "anchors": COUNT_SWAP_ANCHORS, "replacement": "mining_recent_day",
            "formula": "New joint = frozen joint - frozen count NLL + replacement count NLL. The stored or reconstructed frozen spatial term and factorial correction stay fixed. Require exact daily joint pairing.",
            "output": "frozen_count_replacement.csv",
        },
        "6306": {
            "spatial": "chazhi_6306_new6/results/new6_kde_matched_ablation_v1/event_metrics.csv, XYZ; T is the normalized arithmetic probability ensemble of seeds 42/43/44. KDE_AB is the validation-selected primary statistical reference.",
            "mining_availability": "T_ensemble includes historical target-day realized mining inputs. Lagged T arms from results/new6_t_lagged_mining_replay_v1 replace target-day channels with assumed available D−2 reporting, or keep D−2 position and mask same-day operations. They inherit the same frozen weights trained with target-day realized mining inputs. Historical report receipt times are unverified.",
            "volume_and_cells": "chazhi_6306_new6/config/domain.json and results/new6_spatial_aligned_final_v1/canonical_event_keys.csv; the last Z layer is 0.93 m tall.",
            "daily": "chazhi_6306_new6/results/new6_count_field_reporting_correction_v1/joint_verified.csv provides existing count scores; for joint use those scores plus mass NLL of the named canonically aligned field with the exact voxel-minus-day factorial correction. H and HM scores are the mean of per-seed count NLLs.",
        },
        "1208": {
            "spatial": "chazhi_1208_new6/results/new6_kde_matched_ablation_v1/event_metrics.csv, XYZ; XYZ_seedmean is the mean of per-seed scores (42/43/44). KDE is the validation-selected statistical reference.",
            "volume_and_cells": "chazhi_1208_new6/config/spatial_pilot.json and data/source/events_local.csv. All voxels are 125 cubic meters.",
            "daily": "chazhi_1208_new6/results/new6_count_heads_v1/joint_daily.csv provides stored count and joint scores by seed, averaged at the score level. history9+KDE uses stored history9 count NLL plus KDE mass NLL and the exact voxel-minus-day factorial correction.",
        },
        "scope": "These stored references used their respective historical cohorts and availability assumptions. A matched target is a scoring comparison, not a controlled ablation or a claim of independent prospective validation.",
        "source_sha256": source_hashes,
    }
    (results / "frozen_comparison_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    run(parser.parse_args().results)


if __name__ == "__main__":
    main()
