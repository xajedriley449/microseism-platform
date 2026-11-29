"""Score original layer forecasts and calibrate research-only candidate layer sets."""

import argparse
import json
from math import ceil

import numpy as np
import pandas as pd
from scipy.stats import beta

from cdf_terrain import HERE, V2, load_model
from fine_layer import (FORWARD, OLD, SHARED, Vertical, digest, effect, evaluate, labels,
                        make_day_metadata, npz, release_context, replay, stage_candidates,
                        stage_events, write_json)
from robust_month import fit_month

LEVELS = (.80, .90)
TOP_THRESHOLDS = (.50, .60, .70, .80)
TOP_PRECISION = .70
MIN_TOP_CASES = 10
MODELS = ("Route3", "e20", "v2_quarter", "CDF_warp")


def models(site, grid, section):
    information = npz(FORWARD)
    v2_lock = json.loads((V2 / "robust_month_lock.json").read_text(encoding="utf-8"))
    v2_name = v2_lock["selected_using_validation_hard_nll"]
    v2_sta, v2_model, _ = fit_month(site, grid, information)
    for tag, base, q in stage_candidates(site, grid, section, v2_sta, v2_model, names=(v2_name,)):
        yield (tag if tag != v2_name else "v2_quarter"), base, q
    dates, _, _, _ = make_day_metadata(site)
    days = np.searchsorted(dates, section["dates"])
    context = release_context(site, days, section["reference_z"], grid)
    q = load_model().transform(grid.expand(section["corrected_z"]), context)
    yield "CDF_warp", "e20", q


def cumulative_score(prob):
    order = np.argsort(-prob, axis=1, kind="stable")
    arranged = np.take_along_axis(prob, order, axis=1)
    previous_mass = np.column_stack((np.zeros(len(prob)), np.cumsum(arranged[:, :-1], axis=1)))
    result = np.empty_like(previous_mass)
    np.put_along_axis(result, order, previous_mass, axis=1)
    np.testing.assert_allclose(result.min(axis=1), 0.)
    return result


def top_detail(probability, observed, unknown_index):
    highest = probability.argmax(axis=1)
    confidence = probability.max(axis=1)
    correct = observed == highest
    detail, qualified = {}, []
    for value in TOP_THRESHOLDS:
        keep = (confidence >= value) & (highest != unknown_index)
        hits, attempts = int(correct[keep].sum()), int(keep.sum())
        correction = .05 / len(TOP_THRESHOLDS)
        lower = float(beta.ppf(correction, hits, attempts - hits + 1)) if hits else 0.
        if attempts >= MIN_TOP_CASES and lower >= TOP_PRECISION:
            qualified.append(value)
        detail[str(value)] = {"cases": attempts, "hits": hits,
                              "precision": hits / attempts if attempts else None, "adjusted_lower_95": lower}
    return detail, min(qualified) if qualified else None


def calibration(prob, observed):
    previous = cumulative_score(prob)
    actual_score = previous[np.arange(len(observed)), observed]
    descending = np.sort(actual_score)
    cuts = {}
    for desired in LEVELS:
        rank = ceil((len(observed) + 1) * desired)
        quantile = float(descending[rank - 1]) if rank <= len(observed) else 1.
        cuts[str(desired)] = {"score": quantile, "rank": rank, "nominal": desired}
    top_detail_values, top_threshold = top_detail(prob, observed, previous.shape[1] - 1)
    return {"cutoffs": cuts, "unique_layer_threshold": top_threshold, "unique_calibration": top_detail_values}


def binary_interval(hit, sample):
    if not sample:
        return None
    return [float(beta.ppf(.025, hit, sample - hit + 1)) if hit else 0.,
            float(beta.ppf(.975, hit + 1, sample - hit)) if hit < sample else 1.]


def top_holdout(prob, observed, chosen):
    most = prob.argmax(axis=1)
    confidence = prob.max(axis=1)
    details = top_detail(prob, observed, prob.shape[1] - 1)[0]
    if chosen is None:
        count, hit = 0, 0
    else:
        active = (confidence >= chosen) & (most != prob.shape[1] - 1)
        count = int(active.sum())
        hit = int((most[active] == observed[active]).sum())
    intervals = ((0., .30), (.30, .50), (.50, .70), (.70, 1.01))
    bins = []
    for a, b in intervals:
        match = (confidence >= a) & (confidence < b)
        n = int(match.sum())
        if n:
            k = int((most[match] == observed[match]).sum())
            bins.append({"low": a, "high": min(b, 1.), "cases": n,
                         "mean_predicted": float(confidence[match].mean()), "accuracy": k / n,
                         "binomial_ci95_descriptive": binary_interval(k, n)})
    return {"selected_validation_threshold": chosen, "cases": count, "hits": hit,
            "selective_precision": hit / count if count else None,
            "holdout_thresholds_descriptive_not_used_for_assignment": details,
            "accuracy_all_event_conditioned": float((most == observed).mean()),
            "reliability": bins}


def selection(site, grid):
    section = npz(SHARED / "validation_marginals.npz")
    events, d = stage_events(site, section, "validation")
    obs = labels(grid, events.continuous_z.to_numpy())
    result = {}
    for name, _, q in models(site, grid, section):
        result[name] = calibration((q @ grid.hard)[d], obs)
    current = {"cohort_n_days": len(section["dates"]), "cohort_n_events": len(events),
               "arms": result, "script_sha256": digest(HERE / "uncertainty_sets.py"),
               "warp_sha256": digest(HERE / "cdf_warp_weights.npz"),
               "calibration_data_sha256": digest(SHARED / "validation_marginals.npz")}
    assert set(result) == set(MODELS)
    write_json(HERE / "set_calibration_lock.json", current)
    print(json.dumps(current, indent=2), flush=True)


def holdout(site, grid):
    locked = json.loads((HERE / "set_calibration_lock.json").read_text(encoding="utf-8"))
    assert locked["script_sha256"] == digest(HERE / "uncertainty_sets.py")
    assert locked["warp_sha256"] == digest(HERE / "cdf_warp_weights.npz")
    assert locked["calibration_data_sha256"] == digest(SHARED / "validation_marginals.npz")
    section = npz(OLD / "probability_marginals.npz")
    events, day = stage_events(site, section, "evaluation")
    days = section["dates"]
    obs = labels(grid, events.continuous_z.to_numpy())
    arms = list(models(site, grid, section))
    values, metrics, _ = evaluate(site, grid, section, events, day, arms)
    n = len(events)
    denominator = np.bincount(day, minlength=len(days))
    pairs = {}
    for name in ("v2_quarter", "CDF_warp"):
        for base in ("Route3", "e20"):
            pairs[f"{name}_minus_{base}"] = {m: effect(a - metrics[base][m], denominator, days)
                                         for m, a in metrics[name].items()}
    details = {}
    tables, all_coverage = [], []
    layers = [*grid.level.layer.tolist(), "unknown"]
    for name, _, q in arms:
        prob = q @ grid.hard
        actual = np.eye(len(layers))[obs]
        result = {
            "curves": {}, "unique_layer": top_holdout(prob[day], obs, locked["arms"][name]["unique_layer_threshold"]),
            "per_event_brier": float(np.mean(np.sum((prob[day] - actual) ** 2, axis=1))),
            "unknown_reference_event_count": int((obs == len(layers) - 1).sum()),
        }
        p_max = prob.max(axis=1)
        code = prob.argmax(axis=1)
        new = pd.DataFrame({"date": days, "method": name, "frozen_total_expected_daily": section["mu"],
                            "top_layer": np.array(layers)[code], "top_layer_probability": p_max})
        for j, layer in enumerate(layers):
            new[f"prob_{layer}"] = prob[:, j]
        chosen = locked["arms"][name]["unique_layer_threshold"]
        if chosen is None:
            new["unique_layer_issued"] = ""
        else:
            new["unique_layer_issued"] = np.where((p_max >= chosen) & (code < len(layers) - 1),
                                                  np.array(layers)[code], "")
        scores = cumulative_score(prob)
        for nominal in LEVELS:
            fit = locked["arms"][name]["cutoffs"][str(nominal)]["score"]
            for label, threshold in (("raw_mass", nominal), ("calibrated", fit)):
                grid_sets = scores <= threshold
                include = grid_sets[day, obs]
                size = grid_sets.sum(axis=1)
                condition = obs < len(layers) - 1
                mean_of_day = np.bincount(day, weights=include, minlength=len(days))
                pooled = effect(mean_of_day, denominator, days)
                row = {"arm": name, "set_type": label, "nominal": nominal, "threshold": threshold,
                       "captured": int(include.sum()), "target_events": n, "empirical_coverage": float(include.mean()),
                       "empirical_coverage_known_fine_labels": float(include[condition].mean()),
                       "average_set_size_by_day": float(size.mean()),
                       "average_set_size_per_event": float(size[day].mean()),
                       "top_label_single_day_count": int((size == 1).sum()),
                       "full_set_day_count": int((size == len(layers)).sum()),
                       "contains_unknown_rate_by_day": float(grid_sets[:, -1].mean()), **pooled}
                result["curves"][f"{label}_{nominal:g}"] = row
                all_coverage.append(row)
                if label == "calibrated":
                    new[f"set_{int(nominal * 100)}"] = [
                        "|".join(layers[j] for j in np.flatnonzero(row)) for row in grid_sets]
                    new[f"set_size_{int(nominal * 100)}"] = size
        tables.append(new)
        details[name] = result
    write_json(HERE / "set_evaluation_summary.json",
               {"n_days": len(days), "n_events": n, "fine_score": values.to_dict(orient="index"),
                "paired_fine": pairs, "coverage": details})
    pd.concat(tables, ignore_index=True).to_csv(HERE / "daily_candidate_layers.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_coverage).to_csv(HERE / "coverage_summary.csv", index=False, encoding="utf-8-sig")
    print(values.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("calibrate", "test"))
    phase = parser.parse_args().phase
    target = replay.frozen_replay.load_site("6306")
    grid = Vertical.build(target.edges[2])
    if phase == "calibrate":
        selection(target, grid)
    else:
        holdout(target, grid)
