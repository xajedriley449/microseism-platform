"""Isolate same-day rate timing and individual section contributions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from paired_effects import compare
from run_causal_fusion import CACHE, FLOOR, WEIGHTS, load, marginal_residual, mass_change, memory, projections


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    dates = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    widths = [np.diff(edge) for edge in edges]
    volume = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :]
    masses = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    events, rates = load()
    gate = rates["mu"] / (rates["mu"] + 0.35)
    mean_gate = np.mean([gate.at[pd.Timestamp(c["date"])] for c in dates if c["split"] == "validation" for _ in c["events"]])
    candidates = [], []
    selected = None
    for case, raw in zip(dates, masses, strict=True):
        day, split = pd.Timestamp(case["date"]), case["split"]
        q = np.maximum(raw.astype(np.float64), FLOOR)
        q /= q.sum()
        event = pd.DataFrame(case["events"]).assign(split=split, day=day)
        coords = tuple(np.asarray(event["cell"].tolist()).T)
        h, n = memory(events, day, edges, volume, rates, (10_000, np.inf))
        a, b, c = marginal_residual(q, h)
        if split == "validation":
            for arm, residual in (("xz_given_xy", b), ("yz_given_xy", c)):
                for w in WEIGHTS:
                    p = mass_change(q, residual, w if n else 0, "xz_yz_given_xy")
                    candidates[0].append({"arm":arm, "weight":w, "summed_nll":-np.log(p[coords]/volume[coords]).sum()})
            continue
        if selected is None:
            grid = pd.DataFrame(candidates[0]).groupby(["arm", "weight"], as_index=False)["summed_nll"].sum()
            selected = grid.sort_values(["summed_nll", "weight"]).drop_duplicates("arm").set_index("arm")["weight"].to_dict()
            (out / "frozen.json").write_text(json.dumps({"validation_mean_gate":mean_gate, "section_weights":selected}, indent=2), encoding="utf-8")
        avg = (a + b + c) / 3
        lag = gate.get(day - pd.Timedelta(days=14), mean_gate)
        for arm, residual, weight, kind in (
            ("baseline", avg, 0, "all_views"), ("same_day_gate", avg, gate.at[day], "all_views"),
            ("constant_matched_gate", avg, mean_gate, "all_views"), ("lagged_14d_gate", avg, lag, "all_views"),
            ("xz_given_xy", b, selected["xz_given_xy"], "xz_yz_given_xy"),
            ("yz_given_xy", c, selected["yz_given_xy"], "xz_yz_given_xy"),
            ("xz_yz_given_xy", (b + c) / 2, 0.5, "xz_yz_given_xy")
        ):
            p = mass_change(q, residual, weight if n else 0, kind)
            metrics = projections(p, volume, coords, edges, hits=False)
            candidates[1].append(event.drop(columns=["position_zyx", "cell"]).assign(arm=arm, effective_weight=weight, **metrics))
    scored = pd.concat(candidates[1], ignore_index=True)
    reference = pd.read_csv(Path(__file__).with_name("results") / "event_scores.csv").query("arm == 'all_views_rate_gated'").set_index("event_id")
    np.testing.assert_allclose(scored.query("arm == 'same_day_gate'").set_index("event_id")["xyz_nll"], reference["xyz_nll"], atol=1e-10, rtol=0)
    contrasts = [(arm, "baseline") for arm in scored["arm"].unique() if arm != "baseline"]
    contrasts.extend([("same_day_gate", "constant_matched_gate"), ("same_day_gate", "lagged_14d_gate"),
                      ("xz_yz_given_xy", "xz_given_xy"), ("xz_yz_given_xy", "yz_given_xy")])
    scored.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    compare(scored, contrasts).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
