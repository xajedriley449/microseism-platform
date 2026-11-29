"""Replay two fusion rules on the unchanged CHIM 402 conditional-space cohort."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "replacement_check/chim_402"
KEYS = ["date", "source_row", "cell", "method"]
HITS = ["hit_1", "hit_2p5"]
FIXED = "fixed_band"
LOCAL = "local_band"
MIXED = "equal_probability_mix"
NESTED = "fixed_core_local_extension"


def source_replay():
    spec = importlib.util.spec_from_file_location("frozen_chim_402", SOURCE / "replay.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_fields(grid, truth, fixed, local, small, large):
    fixed, local = fixed.ravel(), local.ravel()
    mix = (fixed.astype(np.float64) + local) / 2
    np.testing.assert_allclose([p.sum(dtype=np.float64) for p in (fixed, local, mix)], 1, rtol=0, atol=2e-6)
    rows = {}
    orders = {}
    for name, p in ((FIXED, fixed), (LOCAL, local), (MIXED, mix)):
        order = np.argsort(-p, kind="stable")
        orders[name] = order
        rows[name] = (-np.log(p[truth].astype(np.float64) / grid.VOL),
                      np.isin(truth, order[:small]), np.isin(truth, order[:large]))
    core = orders[FIXED][:small]
    outside_core = np.ones(grid.N_CELLS, dtype=bool)
    outside_core[core] = False
    local_order = orders[LOCAL]
    extension = local_order[outside_core[local_order]][:large - small]
    assert len(extension) == large - small
    rows[NESTED] = (np.repeat(np.nan, len(truth)), np.isin(truth, core),
                    np.isin(truth, np.concatenate((core, extension))))
    return rows


def replay(frozen, grid, pilot, spec, frame, eligible, domain, band_settings):
    low, high = domain
    boundaries, typical = band_settings
    ticks = frame.time.to_numpy(dtype="datetime64[ns]").astype(np.int64)
    xyz = frame[frozen.XYZ].to_numpy(dtype=float)
    energy = frame.energy_j.to_numpy()
    in_domain = ((xyz >= low) & (xyz < high)).all(axis=1)
    width = spec["width_m"]
    lookback = pd.Timedelta(days=spec["lookback_days"])
    tau = frozen.DAY_NS * spec["tau_days"]
    threshold = spec["high_threshold_j"]
    small, large = [int(grid.N_CELLS * fraction) for fraction in spec["volume_budgets"]]
    rows = []
    for day in eligible:
        left, middle, right = np.searchsorted(ticks, [(day - lookback).value, day.value, (day + pd.Timedelta(days=1)).value])
        targets = np.flatnonzero(in_domain[middle:right] & (energy[middle:right] >= threshold)) + middle
        if not len(targets):
            continue
        history = np.flatnonzero(in_domain[left:middle]) + left
        recent = np.exp(-(day.value - ticks[history]) / tau)
        bands = np.searchsorted(boundaries[1:], energy[history], side="right")
        marked = recent * (1 + np.log1p(typical[bands] / threshold))
        scales = pilot.scales_from_history(xyz[history], recent, np.repeat(width, 3), spec["adaptation_alpha"])
        # Use the original batched fixed computation to reproduce its numerical endpoint.
        _, fixed = grid.fields_from_parents(xyz[history], np.stack((recent, marked)), width)
        local, = grid.fields_from_parents(xyz[history], marked[None, :], (width * scales)[:, None])
        truth = grid.flatten_cells(xyz[targets])
        for name, (losses, hits_1, hits_2p5) in score_fields(grid, truth, fixed, local, small, large).items():
            for source_row, cell, loss, hit_1, hit_2p5 in zip(
                frame.source_row.iloc[targets], truth, losses, hits_1, hits_2p5, strict=True
            ):
                rows.append({"date": day.date().isoformat(), "source_row": source_row, "cell": int(cell),
                             "method": name, "density_nll": loss, "hit_1": int(hit_1), "hit_2p5": int(hit_2p5)})
    return pd.DataFrame(rows)


def verify_endpoints(scores):
    path = SOURCE / "results/event_scores.csv"
    archive = pd.read_csv(path).query("method in [@FIXED, @LOCAL]").set_index(KEYS).sort_index()
    fresh = scores.query("method in [@FIXED, @LOCAL]").set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(archive.index, fresh.index)
    np.testing.assert_allclose(archive["density_nll"], fresh["density_nll"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(archive[HITS], fresh[HITS])
    return {"archive_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "matched_endpoint_rows": len(fresh),
            "max_density_nll_delta": float(abs(archive["density_nll"] - fresh["density_nll"]).max())}


def intervals(scores, eligible, seed):
    wide = scores.pivot(index=["date", "source_row"], columns="method", values="density_nll")
    issued = pd.to_datetime(wide.index.get_level_values("date"))
    rows = []
    for rule in ("7d", "14d", "month"):
        all_blocks, target_blocks = (
            (x.to_period("M") if rule == "month" else (x - eligible[0]).days // int(rule[:-1]))
            for x in (eligible, issued)
        )
        keys = pd.Index(all_blocks.unique())
        idx = keys.get_indexer(target_blocks)
        counts = np.bincount(idx, minlength=len(keys))
        draws = np.random.default_rng(seed).integers(len(keys), size=(10000, len(keys)))
        denominator = counts[draws].sum(axis=1)
        scored = denominator > 0
        for reference in (FIXED, LOCAL):
            delta = wide[MIXED] - wide[reference]
            sums = np.bincount(idx, weights=delta, minlength=len(keys))
            samples = sums[draws].sum(axis=1)[scored] / denominator[scored]
            lower, upper = np.quantile(samples, [0.025, 0.975])
            rows.append({"candidate": MIXED, "reference": reference, "block": rule, "delta_nll": delta.mean(),
                         "lower": lower, "upper": upper, "blocks": len(keys), "events": len(delta)})
    return pd.DataFrame(rows)


def main():
    frozen = source_replay()
    spec = json.loads(frozen.verified_bytes(SOURCE / "protocol.json", frozen.LOCK_HASH))
    grid = frozen.load_module("frozen_axis_kernels", frozen.KERNEL, spec["kernel_code_sha256"])
    pilot = frozen.load_module("frozen_bandwidth_pilot", frozen.PILOT, spec["pilot_code_sha256"])
    if [pilot.MIN_SCALE, pilot.MAX_SCALE] != spec["adaptation_clip"]:
        raise ValueError("Adaptive pilot clip no longer matches the lock")
    frame = frozen.load_source(spec)
    earlier = frozen.dates(spec["development_dates_inclusive"])
    later = frozen.dates(spec["later_catalogue_dates_inclusive"])
    eligible = frozen.dates(spec["target_dates_inclusive"])
    if not earlier.isin(frame.day).all() or not later.isin(frame.day).all():
        raise ValueError("Locked window includes a day with no catalogue record")
    if len(eligible) != 243 or eligible[0] != later[spec["lookback_days"]] or eligible[-1] != later[-1]:
        raise ValueError("Unexpected frozen issue dates")
    development = frame.loc[frame.day.isin(earlier)]
    domain = frozen.configure_grid(grid, development, spec)
    bands = frozen.early_band_medians(development, spec)
    scores = replay(frozen, grid, pilot, spec, frame, eligible, domain, bands)
    audit = verify_endpoints(scores)
    pairs = intervals(scores, eligible, spec["bootstrap_seed"])
    summary = scores.groupby("method", sort=False, as_index=False).agg(
        events=("source_row", "size"), density_nll=("density_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"))
    if not summary.events.eq(66).all() or scores.date.nunique() != 51:
        raise ValueError("Unexpected common event support")
    hit_patterns = scores.pivot(index=["date", "source_row"], columns="method", values=HITS)
    audit.update({"protocol_sha256": frozen.LOCK_HASH, "source_sha256": spec["source_sha256"],
                  "eligible_days": len(eligible), "positive_days": scores.date.nunique(), "events": 66,
                  "grid_shape": list(grid.SHAPE), "volume_cells": [int(grid.N_CELLS * x) for x in spec["volume_budgets"]],
                  "tie_rule": "stable XYZ C-order", "evaluation": "observed-event conditional space only",
                  "differing_hit_decisions": {hit: int(hit_patterns[hit].nunique(axis=1).gt(1).sum()) for hit in HITS}})
    for name, table in (("event_scores", scores), ("summary", summary), ("paired", pairs)):
        if "density_nll" in table:
            table = table.assign(density_nll=table["density_nll"].astype(object).where(table["density_nll"].notna(), ""))
        table.to_csv(HERE / f"{name}.csv", index=False)
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(pairs.to_string(index=False))


if __name__ == "__main__":
    main()
