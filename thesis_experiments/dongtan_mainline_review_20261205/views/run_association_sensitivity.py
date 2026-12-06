"""Check whether pairwise association still helps when defined before tail clipping."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_projection_reliability import CACHE, FLOOR, compare, load, memory, projections


def effect(history, reference):
    axes = []
    pairs = []
    for dimension in range(3):
        other = tuple(i for i in range(3) if i != dimension)
        axes.append(np.log(history.sum(axis=other)) - np.log(reference.sum(axis=other)))
        raw = np.log(history.sum(axis=dimension)) - np.log(reference.sum(axis=dimension))
        pairs.append(np.expand_dims(raw, axis=dimension))
    x = axes[2][None, None, :]
    y = axes[1][None, :, None]
    z = axes[0][:, None, None]
    one_axis = 2 / 3 * (np.clip(x, -4, 4) + np.clip(y, -4, 4) + np.clip(z, -4, 4))
    pure_association = (np.clip(pairs[0] - x - y, -4, 4) + np.clip(pairs[1] - x - z, -4, 4)
                        + np.clip(pairs[2] - y - z, -4, 4)) / 3
    previous_pairs = sum(np.clip(a, -4, 4) for a in pairs) / 3
    return one_axis, pure_association, previous_pairs


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    diffs = [np.diff(axis) for axis in edges]
    volume = diffs[0][:, None, None] * diffs[1][None, :, None] * diffs[2][None, None, :]
    events, rates = load()
    cases = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    masses = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    all_scores = []
    for case, raw in zip(cases, masses, strict=True):
        if case["split"] == "validation":
            continue
        date = pd.Timestamp(case["date"])
        histogram, n = memory(events, date, edges, volume, rates, (10_000, np.inf))
        q = np.maximum(raw.astype(np.float64), FLOOR)
        q /= q.sum()
        axes, association, previous = effect(histogram, q)
        rate = rates.at[date, "mu"]
        gate = rate / (rate + 0.35) if n else 0.0
        coords = tuple(np.asarray([event["cell"] for event in case["events"]], dtype=int).T)
        event = pd.DataFrame(case["events"]).drop(columns=["position_zyx", "cell"]).assign(
            day=date, split=case["split"])
        for name, potential in (("axes_only", axes), ("axes_and_association", axes + association),
                                ("equal_rate_gate", previous)):
            p = q * np.exp(gate * potential)
            p /= p.sum()
            all_scores.append(event.assign(arm=name, **projections(p, volume, coords, edges, hits=False)))
    records = pd.concat(all_scores, ignore_index=True)
    described = pd.concat([records.assign(group="C+D"), records.loc[records["band"].eq(3)].assign(group="D")])
    summary = described.groupby(["split", "group", "arm"])[["xyz_nll", "xy_nll", "z_given_xy_nll"]].mean()
    pair = compare(records, [("axes_and_association", "axes_only"), ("axes_and_association", "equal_rate_gate")])
    prior = pd.read_csv(Path(__file__).resolve().parent / "axis_pair/event_scores.csv").set_index(["arm", "event_id"])
    reference = records.query("arm != 'axes_and_association'").set_index(["arm", "event_id"])
    np.testing.assert_allclose(reference["xyz_nll"], prior.loc[reference.index, "xyz_nll"], rtol=0, atol=1e-10)
    pair.to_csv(out / "paired.csv", index=False)
    records.to_csv(out / "event_scores.csv", index=False)
    summary.to_csv(out / "summary.csv")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
