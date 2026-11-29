"""Replay fixed archives and spatial fusion on the two Elk Creek episodes."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DECEMBER = PROJECT / "external_elkcreek_dec2012"
FEBRUARY = PROJECT / "replacement_check/elkcreek_feb2013"
KEYS = ["date", "source_month", "source_row", "time_utc", "cell"]
FIXED = "fixed_band"
LOCAL = "local_band"
EQUAL = "equal_probability"
NESTED = "fixed_core_local_extension"
METHODS = (FIXED, LOCAL, EQUAL, NESTED)


def module_at(path):
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location(path.parent.name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_inputs(december, february):
    dec = december.checked_json(DECEMBER / "protocol.json", december.LOCK_SHA)
    feb = december.checked_json(FEBRUARY / "protocol.json", february.LOCK_SHA)
    february.load_december(feb)
    development = december.checked_json(december.EARLIER / "statistical_protocol.json", december.EARLIER_PROTOCOL_SHA)
    selection = december.checked_json(december.EARLIER / "statistical_selection.json", december.SELECTION_SHA)
    if (development["fixed_width_m"] != dec["width_m"]
            or development["episodes"]["2013"]["test"][1] != feb["target_local_dates_inclusive"][0]
            or selection["locked_protocol_sha256"] != december.EARLIER_PROTOCOL_SHA):
        raise ValueError("Development archives no longer match the locked episodes")
    grid = december.load_module("elkcreek_frozen_grid", december.EARLIER / "prepare_and_score.py")
    pilot = december.load_module("elkcreek_local_bandwidth", december.PILOT)
    if (grid.source.COMMIT != dec["source_commit"] or grid.ZONE != dec["timezone"]
            or (pilot.MIN_SCALE, pilot.MAX_SCALE) != tuple(dec["adaptive_multiplier_bounds"])):
        raise ValueError("Grid source, clock or local scale support changed")
    archive = json.loads((december.EARLIER / "catalogue_audit.json").read_text(encoding="utf-8"))
    dec_hashes = {month: archive["source_files"][month]["sha256"] for month in dec["utc_source_months"]}
    feb_hashes = feb["utc_source_months"]
    if any(month in feb_hashes and feb_hashes[month] != fingerprint for month, fingerprint in dec_hashes.items()):
        raise ValueError("Episode locks disagree on a source file hash")
    sources = {}
    for month, frame, metadata in grid.download(sorted(dec_hashes.keys() | feb_hashes.keys())):
        if metadata["sha256"] != (dec_hashes | feb_hashes)[month]:
            raise ValueError(f"Source hash differs from frozen month {month}")
        sources[month] = (frame, metadata)
    episodes = (("2012-12", DECEMBER, dec), ("2013-02", FEBRUARY, feb))
    return grid, pilot, np.array(selection["band_median_j"]), episodes, sources


def regions(fixed, local, grid_size):
    fixed_order, local_order = (np.argsort(-field, kind="stable") for field in (fixed, local))
    n_core, n_full = (int(grid_size * fraction) for fraction in (0.01, 0.025))
    core = fixed_order[:n_core]
    new_order = local_order[~np.isin(local_order, core)]
    outside = new_order[:n_full - n_core]
    nested = np.r_[core, outside]
    if (len(nested) != n_full or len(np.unique(nested)) != n_full
            or not np.all(np.isin(nested, np.r_[core, local_order[:n_full]]))):
        raise ValueError("Nested policy exceeds the physical budget or ranking support")
    return core, nested


def replay_day(december, grid, pilot, protocol, typical, day, frame, ticks, xyz, energy, gap_end):
    fields = []

    def capture_fields(points, weights, width):
        batch = grid.fields_from_parents(points, weights, width)
        fields.extend(batch)
        return batch

    recorder = SimpleNamespace(**vars(grid))
    recorder.fields_from_parents = capture_fields
    original, coverage = december.compute_day(recorder, pilot, protocol, typical, day, frame, ticks, xyz, energy, gap_end)
    if protocol["methods"] != ["fixed_unweighted", FIXED, LOCAL] or len(fields) != 3:
        raise ValueError("Frozen scorer did not return the expected fields")
    _, fixed, local = (field.ravel() for field in fields)
    mixed = (fixed.astype(np.float64) + local) / 2
    np.testing.assert_allclose(mixed.sum(), 1.0, atol=2e-6, rtol=0)
    mixture_order = np.argsort(-mixed, kind="stable")
    n_core, n_full = (int(grid.N_CELLS * fraction) for fraction in (0.01, 0.025))
    core, nested = regions(fixed, local, grid.N_CELLS)
    targets = original[1][KEYS]
    ids = targets["cell"].to_numpy(dtype=int)
    fitted = targets.assign(method=EQUAL, density_nll=-np.log(mixed[ids] / grid.VOL),
                            hit_1=np.isin(ids, mixture_order[:n_core]).astype(int),
                            hit_2p5=np.isin(ids, mixture_order[:n_full]).astype(int))
    proposed = targets.assign(method=NESTED, density_nll=np.nan, hit_1=np.isin(ids, core).astype(int),
                              hit_2p5=np.isin(ids, nested).astype(int))
    np.testing.assert_array_equal(original[1].hit_1, proposed.hit_1)
    return [*original, fitted, proposed], {**coverage, "actual_1": n_core / grid.N_CELLS,
                                            "actual_2p5": n_full / grid.N_CELLS}


def check_archives(root, event_scores, coverage):
    e_source, c_source = (root / "results" / f"{name}.csv" for name in ("event_scores", "coverage"))
    original = pd.read_csv(e_source)
    original["time_utc"] = pd.to_datetime(original["time_utc"], utc=True, format="mixed")
    methods = ["fixed_unweighted", FIXED, LOCAL]
    rebuilt = event_scores.loc[event_scores.method.isin(methods)]
    archive = original.merge(rebuilt, on=[*KEYS, "method"], suffixes=("_old", "_new"), validate="one_to_one")
    if len(archive) != len(original) or len(archive) != len(rebuilt):
        raise ValueError("Frozen event set or cell identifiers changed")
    np.testing.assert_allclose(archive.density_nll_new, archive.density_nll_old, rtol=0, atol=2e-12)
    for col in ("hit_1", "hit_2p5"):
        np.testing.assert_array_equal(archive[f"{col}_new"], archive[f"{col}_old"])
    old_coverage = pd.read_csv(c_source)
    pd.testing.assert_frame_equal(old_coverage, coverage[old_coverage.columns], atol=2e-12, rtol=0)
    return (e_source, c_source), float(np.abs(archive.density_nll_new - archive.density_nll_old).max())


def replay_episode(december, grid, pilot, typical, root, protocol, sources):
    start, finish = map(pd.Timestamp, protocol["target_local_dates_inclusive"])
    dates = pd.date_range(start, finish)
    end = finish + pd.Timedelta(days=1)
    frame, duplicates = grid.source.events([sources[month][0] for month in protocol["utc_source_months"]],
                                          end.strftime("%Y-%m-%d"))
    first_utc = grid.utc_ns(start - pd.Timedelta(days=grid.LOOKBACK))
    frame = frame.loc[grid.time_index(frame) >= first_utc].reset_index(drop=True)
    ticks = grid.time_index(frame)
    xyz = frame[grid.source.COORDS].to_numpy(float)
    energy = frame[grid.source.ENERGY].to_numpy(float)
    gap = protocol.get("source_processing_gap_utc_left_closed")
    gap_end = pd.Timestamp(gap[1]).value if gap else first_utc
    scored, windows = [], []
    for day in dates:
        results, coverage = replay_day(december, grid, pilot, protocol, typical, day, frame, ticks, xyz, energy, gap_end)
        scored.extend(rows for rows in results if len(rows))
        windows.append(coverage)
    scored, windows = pd.concat(scored, ignore_index=True), pd.DataFrame(windows)
    if (len(windows) != protocol["expected_target_days"] or windows.high_energy_rows.sum() != protocol["expected_target_events"]
            or scored.groupby("method").size().ne(protocol["expected_target_events"]).any()):
        raise ValueError("Window dates or target-event support changed")
    files, nll_difference = check_archives(root, scored, windows)
    return scored.loc[scored.method.isin(METHODS)], windows, files, {"archive_nll_max_absolute_difference": nll_difference,
                                                                   "duplicates_removed": duplicates}


def summarize(window, scored, windows):
    summary = scored.groupby("method", sort=False).agg(events=("cell", "size"), density_nll=("density_nll", "mean"),
                                                       hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).reset_index()
    index_keys = {day: i // 7 for i, day in enumerate(windows.date)}
    paired = []
    for metric in ("density_nll", "hit_1", "hit_2p5"):
        wide = scored.pivot(index=KEYS, columns="method", values=metric)
        blocks = wide.index.get_level_values("date").map(index_keys).to_numpy()
        counts = np.bincount(blocks)
        draws = np.random.default_rng(6306).integers(len(counts), size=(10000, len(counts)))
        comparisons = [(LOCAL, FIXED), (EQUAL, FIXED), (EQUAL, LOCAL)]
        if metric.startswith("hit"):
            comparisons.extend(((NESTED, FIXED), (NESTED, LOCAL)))
        for candidate, reference in comparisons:
            values = wide[candidate] - wide[reference]
            totals = np.bincount(blocks, weights=values)
            sampled = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            lower, upper = np.quantile(sampled, [0.025, 0.975])
            outcome = {}
            if metric.startswith("hit"):
                outcome = {"gained": int(values.gt(0).sum()), "lost": int(values.lt(0).sum())}
            paired.append({"window": window, "candidate": candidate, "reference": reference, "metric": metric,
                           "events": len(values), "blocks": len(counts), "difference_per_event": values.mean(),
                           "lower": lower, "upper": upper, **outcome})
    return summary.assign(window=window), pd.DataFrame(paired)


def main():
    december, february = (module_at(directory / "replay.py") for directory in (DECEMBER, FEBRUARY))
    grid, pilot, typical, episodes, sources = load_inputs(december, february)
    hashes = [Path(__file__), HERE / "方案.md", december.PILOT, december.EARLIER / "statistical_protocol.json",
              december.EARLIER / "statistical_selection.json", december.EARLIER / "prepare_and_score.py", grid.LOADER,
              december.EARLIER / "catalogue_audit.json"]
    tables = {name: [] for name in ("events", "coverage", "summary", "paired")}
    audit = {"months": {month: metadata for month, (_, metadata) in sources.items()}, "episodes": {}}
    for window, root, protocol in episodes:
        scored, windows, archived, numbers = replay_episode(december, grid, pilot, typical, root, protocol, sources)
        summary, paired = summarize(window, scored, windows)
        tables["events"].append(scored.assign(window=window))
        tables["coverage"].append(windows.assign(window=window))
        tables["summary"].append(summary)
        tables["paired"].append(paired)
        hashes.extend((root / "protocol.json", root / "replay.py", *archived))
        audit["episodes"][window] = numbers
        print(summary.to_string(index=False))
    audit["input_sha256"] = {path.relative_to(PROJECT.parent).as_posix(): december.sha256(path) for path in hashes}
    for name, frames in tables.items():
        result = pd.concat(frames, ignore_index=True)
        # Nested regions have no probability density. Leave that cell empty.
        result.astype(object).where(result.notna(), "").to_csv(HERE / f"{name}.csv", index=False)
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
