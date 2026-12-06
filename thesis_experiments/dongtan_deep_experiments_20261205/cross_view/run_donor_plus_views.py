"""Combine frozen source-face information with the best validation-selected local rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from paired_effects import compare
from run_causal_fusion import CACHE, FLOOR, ROOT, load, marginal_residual, mass_change, memory, projections


def adjust_xy(source, planar_ratio):
    result = source * planar_ratio[None]
    return result / result.sum()


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    archive = Path(__file__).with_name("results")
    validation = pd.read_csv(archive / "validation_scores.csv").sort_values(["nll", "weight", "arm"])
    best = validation.iloc[0]
    assert best["arm"] == "all_views_rate_gated" and best["weight"] == 1
    prior = ROOT / "dongtan_multilevel_coupling_20261205/donor/results/prior_6306.npz"
    coefficient = json.loads((CACHE / "locked_weights.json").read_text(encoding="utf-8"))["selected"]["C+D"]["direct_d"]
    dates = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    with np.load(CACHE / "axes.npz") as source, np.load(prior) as donor:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
        assert np.array_equal(donor["x_edges"], edges[2]) and np.array_equal(donor["y_edges"], edges[1])
        planar = (donor["direct_d"] / donor["geometry"]) ** coefficient
    widths = [np.diff(edge) for edge in edges]
    volume = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :]
    masses = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    events, rates = load()
    rows = []
    for case, raw in zip(dates, masses, strict=True):
        if case["split"] == "validation":
            continue
        day, split = pd.Timestamp(case["date"]), case["split"]
        q = np.maximum(raw.astype(np.float64), FLOOR)
        q /= q.sum()
        event = pd.DataFrame(case["events"]).assign(split=split, day=day)
        coords = tuple(np.asarray(event["cell"].tolist()).T)
        h, n = memory(events, day, edges, volume, rates, (10_000, np.inf))
        a, b, c = marginal_residual(q, h)
        gate = rates.at[day, "mu"] / (rates.at[day, "mu"] + 0.35) if n else 0.0
        local = mass_change(q, (a + b + c) / 3, gate, "all_views")
        conditional = mass_change(q, (b + c) / 2, 0.5 if n else 0.0, "xz_yz_given_xy")
        source = adjust_xy(q, planar)
        combined = adjust_xy(conditional, planar)
        np.testing.assert_allclose(combined.sum(axis=0), source.sum(axis=0), atol=1e-12, rtol=0)
        for arm, p in (("baseline", q), ("source_only", source), ("local_views", local),
                       ("source_and_local_views", adjust_xy(local, planar)),
                       ("conditional_sections", conditional), ("source_and_conditional_sections", combined)):
            rows.append(event.drop(columns=["position_zyx", "cell"]).assign(arm=arm, **projections(p, volume, coords, edges, hits=True)))
    score = pd.concat(rows, ignore_index=True)
    archived = pd.read_csv(archive / "event_scores.csv").set_index("event_id")
    local = score.query("arm == 'local_views'").set_index("event_id")
    np.testing.assert_allclose(local["xyz_nll"], archived.query("arm == 'all_views_rate_gated'")["xyz_nll"], atol=1e-10, rtol=0)
    score.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    score.groupby(["split", "arm"], as_index=False).agg(events=("event_id", "size"), nll=("xyz_nll", "mean"),
        hit1=("hit1", "sum"), hit5=("hit5", "sum")).to_csv(out / "summary.csv", index=False)
    comparisons = [("source_only", "baseline"), ("source_and_local_views", "local_views"),
                   ("source_and_conditional_sections", "conditional_sections"), ("source_and_local_views", "baseline")]
    compare(score, comparisons).to_csv(out / "paired.csv", index=False)
    (out / "protocol.json").write_text(json.dumps({"local_arm":best["arm"], "local_weight":float(best["weight"]),
            "source_weight":coefficient, "tuning":"existing 2022 locks, no joint retuning", "target":"C+D; D row descriptive"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
