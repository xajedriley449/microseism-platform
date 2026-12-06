"""Separate axis marginal drift from the residual two-coordinate correction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

from run_projection_reliability import CACHE, FLOOR, PREVIOUS, compare, load, marginal_residual, memory, projections


REGULARIZATION = 0.015


def components(case, raw, edges, volume, rates, events):
    date = pd.Timestamp(case["date"])
    histogram, count = memory(events, date, edges, volume, rates, (10_000, np.inf))
    q = np.maximum(raw.astype(np.float64), FLOOR)
    q /= q.sum()
    residual = sum(marginal_residual(q, histogram)) / 3
    ratio = []
    for dimension in range(3):
        other = tuple(i for i in range(3) if i != dimension)
        ratio.append(np.clip(np.log(histogram.sum(axis=other) / q.sum(axis=other)), -4, 4))
    axis = 2 / 3 * (ratio[0][:, None, None] + ratio[1][None, :, None] + ratio[2][None, None, :])
    remainder = residual - axis
    np.testing.assert_allclose(axis + remainder, residual, rtol=0, atol=1e-14)
    coords = tuple(np.asarray([event["cell"] for event in case["events"]], dtype=int).T)
    value = rates.at[date, "mu"]
    gate = value / (value + 0.35) if count else 0.0
    return (case, q, axis, remainder, coords, gate)


def distribution(q, axis, remainder, gate, coefficients):
    p = q * np.exp(gate * (coefficients[0] * axis + coefficients[1] * remainder))
    partition = p.sum()
    return p / partition, partition


def fit(calibration):
    n = sum(len(case["events"]) for case, *_ in calibration)

    def target(theta):
        loss = 0.0
        grad = np.zeros(2)
        for case, q, axis, remainder, coords, gate in calibration:
            if not gate:
                continue
            probability, normalizer = distribution(q, axis, remainder, gate, theta)
            obs = np.array([axis[coords].sum(), remainder[coords].sum()])
            means = np.array([np.sum(probability * axis), np.sum(probability * remainder)])
            events = len(case["events"])
            loss += events * np.log(normalizer) - gate * (theta @ obs)
            grad += gate * (events * means - obs)
        off = theta - 1
        return loss / n + REGULARIZATION * (off @ off), grad / n + 2 * REGULARIZATION * off

    result = minimize(target, np.ones(2), method="L-BFGS-B", jac=True, bounds=[(0.0, 1.5)] * 2)
    assert result.success, result.message
    return result.x


def scoring(row, configs, volume, edges):
    case, q, axis, remainder, coords, gate = row
    event = pd.DataFrame(case["events"]).drop(columns=["position_zyx", "cell"]).assign(
        day=pd.Timestamp(case["date"]), split=case["split"])
    records = []
    for name, weights in configs.items():
        p, _ = distribution(q, axis, remainder, gate, weights)
        np.testing.assert_allclose(p.sum(), 1.0, rtol=0, atol=1e-12)
        # With no three-coordinate term, the correction on a 2×2×2 cube has zero interaction contrast.
        if name == "learned_components":
            idx = tuple(np.array([size // 3, 2 * size // 3]) for size in p.shape)
            odds = np.log(p[np.ix_(*idx)] / q[np.ix_(*idx)])
            np.testing.assert_allclose(np.diff(np.diff(np.diff(odds, axis=0), axis=1), axis=2), 0.0, rtol=0, atol=1e-12)
        result = projections(p, volume, coords, edges, hits=False)
        ranked = (p / volume).ravel()
        flat = np.ravel_multi_index(coords, volume.shape)
        voxel_volumes = volume.ravel()
        before = [voxel_volumes[ranked > ranked[index]].sum() +
                  voxel_volumes[:index][ranked[:index] == ranked[index]].sum() for index in flat]
        result.update({f"hit{percent}": before + voxel_volumes[flat] <= voxel_volumes.sum() * percent / 100
                       for percent in (1, 5)})
        records.append(event.assign(arm=name, **result))
    return pd.concat(records, ignore_index=True)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    diffs = [np.diff(axis) for axis in edges]
    volume = diffs[0][:, None, None] * diffs[1][None, :, None] * diffs[2][None, None, :]
    events, rates = load()
    cases = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    masses = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    calibration = [components(case, raw, edges, volume, rates, events)
                   for case, raw in zip(cases, masses, strict=True) if case["split"] == "validation"]
    assert sum(len(r[0]["events"]) for r in calibration) == 36
    coeff = fit(calibration)
    config = {"baseline":(0.0, 0.0), "equal_rate_gate":(1.0, 1.0), "axes_only":(1.0, 0.0),
              "two_axis_residual_only":(0.0, 1.0), "learned_components":tuple(coeff)}
    frozen = {"arm_coefficients":config, "one_axis_effect":"2/3 times sum of bounded X, Y and Z log marginal ratios",
              "residual":"old bounded pairwise ratio minus one-axis effect; includes clipping tail residual",
              "validation":"36 2022 events only", "regularization_toward_previous_gate":REGULARIZATION}
    (out / "frozen_components.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print(json.dumps(frozen["arm_coefficients"]), flush=True)
    rows = [scoring(r, config, volume, edges) for r in calibration]
    for case, raw in zip(cases, masses, strict=True):
        if case["split"] != "validation":
            rows.append(scoring(components(case, raw, edges, volume, rates, events), config, volume, edges))
    scores = pd.concat(rows, ignore_index=True)
    reference = scores.query("arm == 'equal_rate_gate'").set_index("event_id")
    previous = pd.read_csv(PREVIOUS / "results/event_scores.csv").query("arm == 'all_views_rate_gated'").set_index("event_id")
    np.testing.assert_allclose(reference.loc[previous.index, "xyz_nll"], previous["xyz_nll"], rtol=0, atol=1e-10)
    for budget in (1, 5):
        np.testing.assert_array_equal(reference.loc[previous.index, f"hit{budget}"], previous[f"hit{budget}"].astype(bool))
    subsets = pd.concat([scores.assign(group="C+D"), scores.loc[scores["band"].eq(3)].assign(group="D")])
    summary = subsets.groupby(["split", "group", "arm"], as_index=False).agg(
        events=("event_id", "size"), xyz_nll=("xyz_nll", "mean"), xy_nll=("xy_nll", "mean"),
        z_given_xy_nll=("z_given_xy_nll", "mean"), xz_nll=("xz_nll", "mean"), yz_nll=("yz_nll", "mean"),
        hit1=("hit1", "sum"), hit5=("hit5", "sum"))
    pairs = compare(scores, [("axes_only", "baseline"), ("two_axis_residual_only", "baseline"),
                             ("equal_rate_gate", "axes_only"), ("learned_components", "equal_rate_gate")])
    scores.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False)
    pairs.to_csv(out / "paired_month_blocks.csv", index=False)
    print(summary.query("group == 'C+D'").to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
