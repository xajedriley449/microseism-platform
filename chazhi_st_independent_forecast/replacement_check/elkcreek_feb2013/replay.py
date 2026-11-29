"""Run the locked February robustness comparison with the December day scorer."""

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
DECEMBER = HERE.parents[1] / "external_elkcreek_dec2012"
LOCK_SHA = "cafe535060313786e336ec5b9565b56dc3fe9be29b3bc4a20f3488ed89d4a5dd"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_december(protocol):
    replay = DECEMBER / "replay.py"
    if sha256(replay) != protocol["december_comparator_replay_sha256"]:
        raise ValueError("December scoring code changed after the February lock")
    spec = importlib.util.spec_from_file_location("december_replay", replay)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    comparison = module.checked_json(DECEMBER / "protocol.json", protocol["december_comparator_protocol_sha256"])
    for key in ("methods", "width_m", "timezone", "volume_budgets", "adaptive_exponent", "adaptive_multiplier_bounds", "source_commit"):
        if protocol[key] != comparison[key]:
            raise ValueError(f"February setting differs from the frozen December scorer: {key}")
    return module


def main():
    lock = HERE / "protocol.json"
    if sha256(lock) != LOCK_SHA:
        raise ValueError("February protocol changed after the lock")
    protocol = json.loads(lock.read_text(encoding="utf-8"))
    december = load_december(protocol)
    previous = december.checked_json(december.EARLIER / "statistical_protocol.json", december.EARLIER_PROTOCOL_SHA)
    selection = december.checked_json(december.EARLIER / "statistical_selection.json", december.SELECTION_SHA)
    start, finish = map(pd.Timestamp, protocol["target_local_dates_inclusive"])
    if previous["episodes"]["2013"]["test"][1] != start.strftime("%Y-%m-%d"):
        raise ValueError("The previous exclusive test boundary does not match the next window")
    if previous["fixed_width_m"] != protocol["width_m"] or selection["locked_protocol_sha256"] != december.EARLIER_PROTOCOL_SHA:
        raise ValueError("The development selection differs from the frozen December scorer")

    grid_path = december.EARLIER / "prepare_and_score.py"
    grid = december.load_module("elkcreek_frozen_grid", grid_path)
    pilot = december.load_module("elkcreek_local_bandwidth", december.PILOT)
    if (pilot.MIN_SCALE, pilot.MAX_SCALE) != tuple(protocol["adaptive_multiplier_bounds"]):
        raise ValueError("Local scale range differs from protocol")
    if grid.source.COMMIT != protocol["source_commit"] or grid.ZONE != protocol["timezone"]:
        raise ValueError("Source commit or clock differs from protocol")
    fetched = grid.download(protocol["utc_source_months"])
    for month, _, meta in fetched:
        if protocol["utc_source_months"][month] != meta["sha256"]:
            raise ValueError(f"Retrieval differs from the pinned source for {month}")

    dates = pd.date_range(start, finish, freq="D")
    end = finish + pd.Timedelta(days=1)
    frame, duplicates = grid.source.events([part for _, part, _ in fetched], end.strftime("%Y-%m-%d"))
    first_utc = grid.utc_ns(start - pd.Timedelta(days=grid.LOOKBACK))
    ticks_all = grid.time_index(frame)
    frame = frame.loc[ticks_all >= first_utc].reset_index(drop=True)
    dates_after_start = frame["date"].ge(start.strftime("%Y-%m-%d"))
    target = frame.loc[dates_after_start & frame[grid.source.ENERGY].ge(grid.HIGH)]
    if len(dates) != protocol["expected_target_days"] or len(target) != protocol["expected_target_events"]:
        raise ValueError(f"Target schema/calendar changed: {len(dates)} days, {len(target)} events")
    if frame.loc[dates_after_start, "date"].nunique() != len(dates):
        raise ValueError("At least one local day lacks any qualifying catalogue record")

    ticks = grid.time_index(frame)
    positions = frame[grid.source.COORDS].to_numpy(float)
    energy = frame[grid.source.ENERGY].to_numpy(float)
    typical = np.asarray(selection["band_median_j"])
    scored, support = [], []
    for day in dates:
        rows, window = december.compute_day(grid, pilot, protocol, typical, day, frame, ticks, positions, energy, first_utc)
        scored.extend(result for result in rows if not result.empty)
        support.append(window)
    event_scores = pd.concat(scored, ignore_index=True)
    coverage = pd.DataFrame(support)
    summary, paired, blocks = december.summarize(event_scores, coverage)
    if event_scores.groupby("method").size().ne(len(target)).any():
        raise ValueError("A scoring arm did not cover every target event")

    output = HERE / "results"
    output.mkdir(exist_ok=True)
    for name, data in {"event_scores": event_scores, "coverage": coverage, "summary": summary, "paired": paired, "blocks": blocks}.items():
        data.to_csv(output / f"{name}.csv", index=False)
    metadata = {
        "protocol_sha256": LOCK_SHA,
        "replay_sha256": sha256(Path(__file__)),
        "december_scorer_sha256": protocol["december_comparator_replay_sha256"],
        "earlier_selection_sha256": december.SELECTION_SHA,
        "earlier_protocol_sha256": december.EARLIER_PROTOCOL_SHA,
        "adaptive_pilot_sha256": sha256(december.PILOT),
        "grid_scorer_sha256": sha256(grid_path),
        "catalogue_loader_sha256": sha256(grid.LOADER),
        "prior_target_end_exclusive_local": previous["episodes"]["2013"]["test"][1],
        "target_end_exclusive_local": end.strftime("%Y-%m-%d"),
        "duplicate_rows_removed_before_history_cut": duplicates,
        "first_eligible_history_utc": pd.to_datetime(first_utc, utc=True).isoformat(),
        "target_total_qualified_rows": int(dates_after_start.sum()),
        "target_positive_days": int(target["date"].nunique()),
        "target_high_energy_rows": len(target),
        "catalogue_months": {month: meta for month, _, meta in fetched},
    }
    (output / "audit.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
