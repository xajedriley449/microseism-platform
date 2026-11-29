"""Replay the predeclared December Elk Creek conditional spatial comparison."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
BENCHMARK = WORKSPACE / "chazhi_st_release_benchmark"
EARLIER = BENCHMARK / "external_elkcreek_2013"
PILOT = WORKSPACE / "chazhi_st_adaptive_octree/adaptive_kde/kernel_adaptation.py"
LOCK = HERE / "protocol.json"
LOCK_SHA = "526b549af337f24ba7c3a2d80c2f5080fb78e2555ecd25e800bea962e7d06bb4"
EARLIER_PROTOCOL_SHA = "f25bd002b43d20c8487484d3defff3392bfd60d7d3e6382c42b2b9c1345622ec"
SELECTION_SHA = "9550bbd7ea17547df2fe40999faf098f8bb7f0f465410ef2a553978eec6d3ba1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_json(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Locked file changed: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compute_day(grid, pilot, protocol, typical, day, frame, ticks, positions, energy, gap_end):
    source = grid.source
    history_start = grid.utc_ns(day - pd.Timedelta(days=grid.LOOKBACK))
    issue = grid.utc_ns(day)
    horizon = grid.utc_ns(day + pd.Timedelta(days=1))
    if history_start < gap_end:
        raise ValueError("History intersects the documented December processing gap")
    left, middle, right = np.searchsorted(ticks, [history_start, issue, horizon])
    if middle == left or right == middle:
        raise ValueError("Locked episode unexpectedly lacks history or target-day catalogue presence")
    history_xyz = positions[left:middle]
    history_energy = energy[left:middle]
    decay = np.exp(-(issue - ticks[left:middle]) / (grid.SPEC["history_tau_days"] * source.NS_PER_DAY))
    bands = np.searchsorted(grid.BANDS[1:], history_energy, side="right")
    band_weight = decay * (1 + np.log1p(typical[bands] / grid.HIGH))

    width = protocol["width_m"]
    scales = pilot.scales_from_history(history_xyz, decay, np.repeat(width, 3), protocol["adaptive_exponent"])
    fixed_fields = grid.fields_from_parents(history_xyz, np.stack((decay, band_weight)), width)
    local_field = grid.fields_from_parents(history_xyz, band_weight[None, :], (width * scales)[:, None])[0]
    fields = np.concatenate((fixed_fields, local_field[None, :]), axis=0)
    np.testing.assert_allclose(fields.sum(axis=(1, 2, 3), dtype=np.float64), 1, rtol=0, atol=2e-6)

    actual = frame.iloc[middle:right]
    target = actual.loc[actual[source.ENERGY].ge(grid.HIGH), ["date", "source_month", "source_row", "time_utc"]].copy()
    target_xyz = positions[middle:right][energy[middle:right] >= grid.HIGH]
    truth = grid.flatten_cells(target_xyz)
    target["cell"] = truth
    results = []
    for method, field in zip(protocol["methods"], fields, strict=True):
        mass = field.ravel()
        order = np.empty(grid.N_CELLS, dtype=np.int64)
        order[np.argsort(-mass, kind="stable")] = np.arange(grid.N_CELLS)
        scored = target.assign(method=method, density_nll=-np.log(mass[truth].astype(float) / grid.VOL))
        for budget, label in ((0.01, "1"), (0.025, "2p5")):
            scored[f"hit_{label}"] = (order[truth] < int(grid.N_CELLS * budget)).astype(int)
        results.append(scored)
    window = {"date": day.strftime("%Y-%m-%d"), "history_begin_utc": pd.to_datetime(history_start, utc=True).isoformat(),
              "prior_nine_day_rows": len(history_xyz), "recorded_rows": len(actual), "high_energy_rows": len(target),
              "scale_p10": np.quantile(scales, 0.1), "scale_median": np.median(scales), "scale_p90": np.quantile(scales, 0.9)}
    return results, window


def summarize(event_scores, windows):
    dates = windows["date"]
    wide = event_scores.pivot(index=["date", "source_month", "source_row"], columns="method", values="density_nll")
    block_keys = {date: i // 7 for i, date in enumerate(dates)}
    block = wide.index.get_level_values("date").map(block_keys).to_numpy()
    counts = np.bincount(block)
    draws = np.random.default_rng(6306).integers(len(counts), size=(10000, len(counts)))
    pair_rows, block_rows = [], []
    for candidate, reference in (("local_band", "fixed_band"), ("fixed_band", "fixed_unweighted"),
                                 ("local_band", "fixed_unweighted")):
        changes = wide[candidate] - wide[reference]
        totals = np.bincount(block, weights=changes)
        sampled = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
        low, high = np.quantile(sampled, (0.025, 0.975))
        pair_rows.append({"candidate": candidate, "reference": reference, "density_delta": changes.mean(),
                          "block7_low": low, "block7_high": high, "events": len(changes), "blocks": len(counts)})
        for i, (n, total) in enumerate(zip(counts, totals, strict=True)):
            block_rows.append({"candidate": candidate, "reference": reference, "first_date": dates.iat[7*i],
                               "last_date": dates.iat[min(7*i+6, len(dates)-1)], "events": n, "density_delta": total/n})
    summary = event_scores.groupby("method", sort=False, as_index=False).agg(
        events=("source_row", "size"), density_nll=("density_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")
    )
    return summary, pd.DataFrame(pair_rows), pd.DataFrame(block_rows)


def main():
    protocol = checked_json(LOCK, LOCK_SHA)
    previous = checked_json(EARLIER / "statistical_protocol.json", EARLIER_PROTOCOL_SHA)
    selection = checked_json(EARLIER / "statistical_selection.json", SELECTION_SHA)
    if previous["fixed_width_m"] != protocol["width_m"] or selection["locked_protocol_sha256"] != EARLIER_PROTOCOL_SHA:
        raise ValueError("Earlier bandwidth/archive no longer matches the new lock")

    grid = load_module("elkcreek_frozen_grid", EARLIER / "prepare_and_score.py")
    pilot = load_module("elkcreek_local_bandwidth", PILOT)
    if (pilot.MIN_SCALE, pilot.MAX_SCALE) != tuple(protocol["adaptive_multiplier_bounds"]):
        raise ValueError("Local scale range differs from protocol")
    early_audit = json.loads((EARLIER / "catalogue_audit.json").read_text(encoding="utf-8"))
    fetched = grid.download(protocol["utc_source_months"])
    pinned_months = early_audit["source_files"]
    for month, _, meta in fetched:
        if pinned_months[month]["sha256"] != meta["sha256"]:
            raise ValueError(f"Retrieval differs from earlier pinned source for {month}")

    start, finish = (pd.Timestamp(d) for d in protocol["target_local_dates_inclusive"])
    dates = pd.date_range(start, finish, freq="D")
    end = (finish + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    frame, duplicates = grid.source.events([part for _, part, _ in fetched], end)
    first_utc = grid.utc_ns(start - pd.Timedelta(days=grid.LOOKBACK))
    ticks_all = grid.time_index(frame)
    frame = frame.loc[ticks_all >= first_utc].reset_index(drop=True)
    target = frame.loc[frame["date"].ge(dates[0].strftime("%Y-%m-%d")) & frame[grid.source.ENERGY].ge(grid.HIGH)]
    actual = (len(dates), target["date"].nunique(), len(target))
    expected = tuple(protocol[field] for field in ("expected_target_days", "expected_positive_days", "expected_target_events"))
    if actual != expected:
        raise ValueError(f"Target schema/calendar changed: {actual!r} vs {expected!r}")

    ticks = grid.time_index(frame)
    positions = frame[grid.source.COORDS].to_numpy(float)
    energy = frame[grid.source.ENERGY].to_numpy(float)
    typical = np.asarray(selection["band_median_j"])
    gap_end = pd.Timestamp(protocol["source_processing_gap_utc_left_closed"][1]).value
    scored, support = [], []
    for day in dates:
        day_results, window = compute_day(grid, pilot, protocol, typical, day, frame, ticks, positions, energy, gap_end)
        scored.extend(rows for rows in day_results if not rows.empty)
        support.append(window)
    event_scores = pd.concat(scored, ignore_index=True)
    windows = pd.DataFrame(support)
    summary, paired, blocks = summarize(event_scores, windows)
    product = HERE / "results"
    product.mkdir(exist_ok=True)
    for name, data in {"event_scores": event_scores, "coverage": windows, "summary": summary, "paired": paired, "blocks": blocks}.items():
        data.to_csv(product / f"{name}.csv", index=False)
    metadata = {"protocol_sha256": LOCK_SHA, "earlier_selection_sha256": SELECTION_SHA,
                "earlier_protocol_sha256": EARLIER_PROTOCOL_SHA, "replay_sha256": sha256(Path(__file__)),
                "adaptive_pilot_sha256": sha256(PILOT), "duplicate_rows_removed_before_history_cut": duplicates,
                "first_eligible_history_utc": pd.to_datetime(first_utc, utc=True).isoformat(),
                "catalogue_months": {month: meta for month, _, meta in fetched}}
    (product / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
