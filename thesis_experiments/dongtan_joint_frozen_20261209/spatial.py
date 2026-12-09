"""Replay the frozen 6306 spatial fields and export common-mask regional inputs."""

import argparse
import csv
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CORE = ROOT / "dongtan_mainline_review_20261205/core"
ARCHIVE = ROOT / "dongtan_multilevel_coupling_20261205/coupling/results_convgru"
OUTPUT = HERE / "results/spatial"
REFERENCE_DAY = pd.Timestamp("2023-01-01")
REFERENCE_CUTOFF = REFERENCE_DAY - pd.Timedelta(days=2)
ENERGY = (10_000, np.inf)
PERIODS = {"evaluation": ("2023-01-01", "2024-01-18"), "extension": ("2024-01-19", "2024-04-20")}
SEEDS = (42, 43, 44)
NLL_TOLERANCE = 3e-5
MASS_TOLERANCE = 2e-5
EVENT_COLUMNS = ("date", "split", "event_id", "source_row", "space", "nll", "archive_nll", "replay_nll",
                 "minimum_pct", "archive_minimum_pct", "replay_minimum_pct", "own_whole_cell_hit_1",
                 "archive_rank_hit_1", "own_whole_cell_hit_5", "archive_rank_hit_5")

sys.path[:0] = [str(ROOT / source) for source in (
    "dongtan_mainline_review_20261205/alerts", "dongtan_mainline_review_20261205/core",
    "dongtan_deep_experiments_20261205/cross_view", "dongtan_reinforcement_20261207/budget",
)]
from cache_factorial import MinimalModel, ablation
from replay_daily_regions import risk_regions
from run_budget import minimum_budget
from run_causal_fusion import EXT, MAIN, PROJECT, load, marginal_residual, mass_change, memory


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def hash_array(values, dtype):
    return sha256(np.ascontiguousarray(values, dtype=dtype)).hexdigest()


def write_json(path, obj):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def write_csv(path, frame):
    pending = path.with_suffix(".tmp")
    frame.to_csv(pending, index=False)
    pending.replace(path)


def normalize(raw):
    q = raw.astype(np.float64)
    total = q.sum()
    if not (q.min() > 0 and np.isfinite(total) and abs(total - 1.0) < MASS_TOLERANCE):
        raise ValueError(f"Invalid frozen basal probability field. Sum={total}")
    return q / total


def corrected(raw, recent, gate):
    q = normalize(raw)
    return mass_change(q, sum(marginal_residual(q, recent)) / 3, gate, "all_views")


def exact_domain(events, edges):
    for column, axis in zip(("z_m", "local_y_m", "local_x_m"), edges, strict=True):
        events = events.loc[events[column].ge(axis[0]) & events[column].lt(axis[-1])]
    return events


def physical_masks(field, volume, cap):
    masks = {budget: np.sort(cells).astype("<u4") for budget, cells in risk_regions(field, volume, cap).items()}
    if not np.isin(masks[1], masks[5]).all():
        raise AssertionError("The 1% region must be nested in the 5% region")
    return masks


def fixed_reference(edges, volume, cap):
    source = PROJECT / "data/source/events_local.csv"
    rows = []
    first_history = (REFERENCE_DAY - pd.Timedelta(days=60)).date().isoformat()
    cutoff = REFERENCE_CUTOFF.date().isoformat()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            day = row["timestamp"][:10]
            if not first_history <= day <= cutoff or row["in_study_domain"] != "True":
                continue
            energy = float(row["energy_j"])
            if energy >= ENERGY[0]:
                rows.append({"day": pd.Timestamp(day), "energy_j": energy, **{
                    key: float(row[key]) for key in ("z_m", "local_y_m", "local_x_m")}})
    history = pd.DataFrame(rows, columns=("day", "energy_j", "z_m", "local_y_m", "local_x_m"))
    history["day"] = pd.to_datetime(history["day"])
    history = exact_domain(history.sort_values("day"), edges)
    field, count = memory(history, REFERENCE_DAY, edges, volume, None, ENERGY)
    masks = physical_masks(field, volume.ravel(), cap)
    digest = hash_array(field, "<f8")
    metadata = {"date": REFERENCE_DAY.date().isoformat(), "asof_date": cutoff, "history_events": count,
                "last_history_event": history["day"].max().date().isoformat() if count else None,
                "uniform_fallback": not count, "field_sha256": digest,
                "rule": "Whole cells; descending probability per physical volume; stable flat index for ties",
                "regions": {str(b): {"voxels": len(cells), "sha256": hash_array(cells, "<u4"),
                                     "volume_fraction": float(volume.ravel()[cells].sum() / volume.sum())}
                            for b, cells in masks.items()}}
    path = OUTPUT / "reference_fixed_masks.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            for budget, cells in masks.items():
                np.testing.assert_array_equal(cells, saved[f"cells_{budget}"])
    else:
        pending = path.with_suffix(".tmp.npz")
        np.savez(pending, **{f"cells_{b}": cells for b, cells in masks.items()},
                 **{f"{name}_edges": axis for name, axis in zip("zyx", edges, strict=True)})
        pending.replace(path)
    write_json(OUTPUT / "reference_fixed_masks.json", metadata)
    print(f"Fixed masks sealed before evaluation labels. History: {count} events through {cutoff}", flush=True)
    return masks, digest


def load_inputs():
    cache_path = CORE / "caches/mass_front_only.npy"
    cohort_path = ARCHIVE / "cohort.json"
    axes_path = ARCHIVE / "axes.npz"
    selection_path = CORE / "results/selection.json"
    protocol_path = CORE / "caches/protocol.json"
    receipt_path = CORE / "caches/mass_front_only_receipt.json"
    checkpoint_paths = [CORE / "caches/checkpoints" / f"front_only_seed{seed}.pt" for seed in SEEDS]
    spatial_reference = ROOT / "dongtan_reinforcement_20261207/budget/event_ranks.csv"
    region_reference = ROOT / "dongtan_astra_review_20261205/regional/simplified_region_days.csv"
    inputs = [Path(__file__).resolve(), cache_path, cohort_path, axes_path, selection_path, protocol_path, receipt_path,
              *checkpoint_paths, spatial_reference, region_reference, PROJECT / "data/source/events_local.csv",
              EXT / "extension_events_local.csv", MAIN, EXT / "daily_forecasts.csv"]
    inputs += [ROOT / relative for relative in (
        "dongtan_mainline_review_20261205/alerts/replay_daily_regions.py",
        "dongtan_mainline_review_20261205/core/cache_factorial.py",
        "dongtan_deep_experiments_20261205/cross_view/run_causal_fusion.py",
        "dongtan_reinforcement_20261207/budget/run_budget.py",
        "dongtan_environment_extension_20261205/ablation/run_ablation.py",
        "chazhi_6306_new6/scripts/run_new6_d2_encoder_ablation.py",
    )]
    files = {path: hash_file(path) for path in inputs}
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if files[cohort_path] != receipt["archive_cohort_sha256"] or files[cache_path] != receipt["cache_sha256"]:
        raise ValueError("Basal cache or cohort receipt mismatch")
    for path, recorded in zip(checkpoint_paths, receipt["checkpoint_sha256"].values(), strict=True):
        if files[path] != recorded:
            raise ValueError(f"Frozen seed mismatch: {path.name}")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if (selection["base"], selection["scheme"], selection["weight"]) != ("front_only", "rate_legacy", 1.0):
        raise ValueError("Unexpected frozen paper spatial checkpoint selection")
    with np.load(axes_path, allow_pickle=False) as packed:
        edges = tuple(packed[f"{name}_edges"] for name in "zyx")
    dz, dy, dx = (np.diff(axis) for axis in edges)
    volume = dz[:, None, None] * dy[None, :, None] * dx[None, None, :]
    cap = math.ceil(volume.sum() * 0.05 / volume.min()) + 1
    stored = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    if stored.shape != (144, *volume.shape) or len(cohort) != 144:
        raise ValueError("Unexpected 6306 geometry or frozen cohort size")
    manifest = {path.relative_to(ROOT).as_posix(): digest for path, digest in files.items()}
    return (manifest, edges, volume, cap, cohort, stored, checkpoint_paths, files[protocol_path],
            spatial_reference, region_reference)


def event_anchors(reference, regions, cohort):
    refs = pd.read_csv(reference)
    refs = refs.loc[refs.split.isin(PERIODS) & refs.model.isin(("paper_triview", "recent_59"))]
    anchors = refs.set_index(["split", "day", "event_id", "source_row", "model"], verify_integrity=True)
    simple = pd.read_csv(regions).set_index(["split", "day", "budget"], verify_integrity=True)
    grid_days = {d["date"]: (i, d) for i, d in enumerate(cohort) if d["split"] in PERIODS}
    if len(anchors) != 298 or len(simple) != 952 or len(grid_days) != 115:
        raise ValueError("Missing formal score, daily region, or grid anchors")
    return anchors, simple, grid_days


def checked_events(items, case, split, day, volume):
    observed = [(str(item[0][1]), int(item[0][0]), tuple(item[2])) for item in items]
    if case:
        if case["split"] != split or case["date"] != day:
            raise ValueError("Mismatched chunk/phase grid key")
        expected = {(e["event_id"], int(e["source_row"]), tuple(e["cell"])) for e in case["events"]}
        if set(observed) != expected:
            raise ValueError(f"Archive event identities or cells differ on {day}")
    elif observed:
        raise ValueError(f"A day with a target event has no archived grid: {day}")
    coords = np.asarray([item[2] for item in observed], dtype=int).reshape((-1, 3)).T
    return observed, tuple(coords), np.ravel_multi_index(coords, volume.shape)


def write_block(block_dir, commit_path, raw_partial, rows, diagnostics, events, seal):
    for name, records in (("regions", rows), ("days", diagnostics), ("events", events)):
        write_csv(block_dir / f"{name}.csv", pd.DataFrame(records, columns=EVENT_COLUMNS if name == "events" else None))
    if raw_partial.exists():
        raw_partial.replace(block_dir / "new_basal_mass.npy")
    names = ["regions.csv", "days.csv", "events.csv"]
    if (block_dir / "new_basal_mass.npy").exists():
        names.append("new_basal_mass.npy")
    write_json(commit_path, {**seal, "files": {name: hash_file(block_dir / name) for name in names}})


def process_block(block_dir, seal, forecast_dates, context, days, cases, models, static, device, inputs):
    (rates, catalogue, edges, volume, cap, fixed, reference_digest, cache, grid_days, anchors, simple) = inputs
    os.makedirs(block_dir, exist_ok=True)
    commit_path = block_dir / "complete.json"
    if commit_path.exists():
        commit = json.loads(commit_path.read_text(encoding="utf-8"))
        if any(commit.get(key) != value for key, value in seal.items()) or any(
                hash_file(block_dir / name) != expected for name, expected in commit["files"].items()):
            raise ValueError(f"A completed block differs from its sealed plan: {block_dir.name}")
        print(f"{block_dir.name}: verified existing block ({len(forecast_dates)} days)", flush=True)
        return
    started = time.perf_counter()
    raw_partial = block_dir / "new_basal_mass.incomplete.npy"
    missing = [date.date().isoformat() for date in forecast_dates if date.date().isoformat() not in grid_days]
    maps = np.lib.format.open_memmap(raw_partial, mode="w+", dtype=np.float32, shape=(len(missing), *volume.shape)) if missing else None
    rows, diagnostics, events = [], [], []
    flat_volume = volume.ravel()
    study_volume = float(flat_volume.sum())
    missing_i = 0
    for date in forecast_dates:
        day = date.date().isoformat()
        forecast = rates.loc[date]
        split = forecast["split"]
        cache_i, case = grid_days.get(day, (None, None))
        observed, coords, occupied = checked_events(cases.get((split, day), []), case, split, day, volume)
        if len(observed) != int(forecast["count"]) or forecast["asof_day"] != date - pd.Timedelta(days=2):
            raise ValueError(f"Inconsistent formal forecast date or catalogue count: {day}")
        kde, history_count = memory(catalogue, date, edges, volume, rates, ENERGY)
        if date == REFERENCE_DAY and hash_array(kde, "<f8") != reference_digest:
            raise ValueError("Formal first-day KDE differs from the pre-label reference field")
        with torch.inference_mode():
            replay = ablation.encoder.predict_mass(models, context, days[day], static, device).cpu().numpy()
        if cache_i is None:
            maps[missing_i] = replay
            basal = replay
            missing_i += 1
        else:
            basal = cache[cache_i]
        mu = float(forecast["mu"])
        gate = mu / (mu + 0.35) if history_count else 0.0
        paper = corrected(basal, kde, gate)
        fields = {"kde": kde, "triview": paper}
        own = {space: physical_masks(field, flat_volume, cap) for space, field in fields.items()}
        replay_paper = corrected(replay, kde, gate) if cache_i is not None else paper
        replay_masks = physical_masks(replay_paper, flat_volume, cap) if cache_i is not None else own["triview"]
        audit = {"date": day, "split": split, "events": len(observed), "asof_date": forecast["asof_day"].date().isoformat(),
                 "origin": "frozen_checkpoint" if cache_i is None else "frozen_cache",
                 "cache_index": cache_i, "new_basal_index": None if cache_i is not None else missing_i - 1,
                 "history_events": history_count, "frozen_gate": gate,
                 "base_sha256": hash_array(basal, "<f4"), "gpu_base_sha256": hash_array(replay, "<f4"),
                 "triview_sha256": hash_array(paper, "<f8"), "gpu_triview_sha256": hash_array(replay_paper, "<f8"),
                 "kde_sha256": hash_array(kde, "<f8"),
                 "base_sum": float(basal.sum(dtype=np.float64)), "gpu_base_sum": float(replay.sum(dtype=np.float64)),
                 "kde_sum": float(kde.sum()), "triview_sum": float(paper.sum())}
        if cache_i is not None:
            delta_basal = np.abs(basal.astype(np.float64) - replay)
            delta_mass = np.abs(paper - replay_paper)
            audit.update(base_max_abs=float(delta_basal.max()), base_l1=float(delta_basal.sum()),
                         base_changed_voxels=int(np.count_nonzero(delta_basal)),
                         triview_max_abs=float(delta_mass.max()), triview_l1=float(delta_mass.sum()),
                         triview_changed_voxels=int(np.count_nonzero(delta_mass)))
        for design in ("fixed", "own"):
            for budget in (1, 5):
                for space, field in fields.items():
                    cells = fixed[budget] if design == "fixed" else own[space][budget]
                    hits = int(np.isin(occupied, cells).sum())
                    p = float(field.ravel()[cells].sum())
                    fraction = float(flat_volume[cells].sum() / study_volume)
                    if not (0 < p < 1 and 0 < fraction <= budget / 100 + 1e-13):
                        raise ValueError(f"Invalid regional mass or selected volume: {day}, {design}, {budget}, {space}")
                    mask_digest = hash_array(cells, "<u4")
                    rows.append(dict(date=day, split=split, region_design=design, budget=budget, space=space,
                                     mass=p, hits=hits, volume_fraction=fraction, mask_sha256=mask_digest,
                                     observed=len(observed), asof_date=audit["asof_date"], voxel_count=len(cells)))
                    if (design, space) == ("own", "triview"):
                        old = simple.loc[split, day, budget]
                        regenerated = replay_masks[budget]
                        replay_hits = int(np.isin(occupied, regenerated).sum())
                        regenerated_fraction = float(flat_volume[regenerated].sum() / study_volume)
                        audit.update({f"triview_mask_xor_{budget}": len(np.setxor1d(cells, regenerated, assume_unique=True)),
                                      f"triview_gpu_mask_sha256_{budget}": hash_array(regenerated, "<u4"),
                                      f"triview_gpu_own_hits_{budget}": replay_hits,
                                      f"triview_gpu_volume_fraction_{budget}": regenerated_fraction,
                                      f"triview_old_mass_abs_{budget}": abs(p - old.mass)})
                        if hits != int(old.hits) or replay_hits != hits or abs(p - old.mass) > MASS_TOLERANCE:
                            raise ValueError(f"Original paper region replay mismatch: {day}, budget {budget}")
        if observed:
            minima = {space: minimum_budget(field, volume, coords) for space, field in fields.items()}
            replay_minima = minimum_budget(replay_paper, volume, coords)
            for j, (event_id, source_row, cell) in enumerate(observed):
                for space, field in fields.items():
                    name = "paper_triview" if space == "triview" else "recent_59"
                    original = anchors.loc[split, day, event_id, source_row, name]
                    nll = float(-np.log(field[cell] / volume[cell]))
                    redo_nll = float(-np.log(replay_paper[cell] / volume[cell])) if space == "triview" else nll
                    if max(abs(nll - original.xyz_nll), abs(redo_nll - original.xyz_nll)) > NLL_TOLERANCE:
                        raise ValueError(f"NLL anchor failed: {day}, {space}, event {event_id}")
                    min_pct = float(minima[space][j])
                    replay_pct = float(replay_minima[j]) if space == "triview" else min_pct
                    event = dict(date=day, split=split, event_id=event_id, source_row=source_row, space=space,
                                 nll=nll, archive_nll=float(original.xyz_nll), replay_nll=redo_nll,
                                 minimum_pct=min_pct, archive_minimum_pct=float(original.minimum_pct), replay_minimum_pct=replay_pct)
                    for budget in (1, 5):
                        hit = occupied[j] in own[space][budget]
                        legacy_hit = float(original.minimum_pct) <= budget + 1e-11
                        min_hit = min_pct <= budget + 1e-11
                        replay_hit = replay_pct <= budget + 1e-11
                        if legacy_hit != min_hit or legacy_hit != replay_hit:
                            raise ValueError(f"Legacy point-rank parity failed: {day}, {space}, budget={budget}")
                        event.update({f"own_whole_cell_hit_{budget}": bool(hit), f"archive_rank_hit_{budget}": legacy_hit})
                    events.append(event)
        if not all(abs(audit[key] - 1.0) < 1e-12 for key in ("kde_sum", "triview_sum")):
            raise ValueError(f"Normalization failed: {day}")
        diagnostics.append(audit)
    if maps is not None:
        maps.flush()
        del maps
    write_block(block_dir, commit_path, raw_partial, rows, diagnostics, events, seal)
    print(f"{block_dir.name}: {len(forecast_dates)} days, new grids {missing_i}, {time.perf_counter() - started:.1f}s", flush=True)


def combine(blocks):
    def read(name):
        return pd.concat([pd.read_csv(directory / f"{name}.csv") for directory in blocks], ignore_index=True)
    regions, days, events = read("regions"), read("days"), read("events")
    fixed = regions.loc[regions.region_design.eq("fixed")]
    if len(regions) != 3808 or len(days) != 476 or len(events) != 298:
        raise ValueError("The complete forecast and event tables have unexpected sizes")
    if regions.duplicated(["date", "split", "region_design", "budget", "space"]).any():
        raise ValueError("Duplicate regional predictions")
    for column in ("hits", "mask_sha256", "volume_fraction", "observed"):
        if not fixed.groupby(["date", "budget"])[column].nunique().eq(1).all():
            raise ValueError(f"Fixed-mask labels or geometry differ across models: {column}")
    if not fixed.groupby("budget").mask_sha256.nunique().eq(1).all() or not days.date.is_unique:
        raise ValueError("Fixed regions changed with date")
    if days.origin.value_counts().to_dict() != {"frozen_checkpoint": 361, "frozen_cache": 115}:
        raise ValueError("Unexpected frozen cache reuse")
    regions = regions.sort_values(["date", "region_design", "budget", "space"])
    write_csv(OUTPUT / "regions.csv", regions)
    write_csv(OUTPUT / "day_audit.csv", days)
    write_csv(OUTPUT / "event_audit.csv", events)
    aggregate = regions.assign(has_event=regions.hits.gt(0)).groupby(["split", "region_design", "budget", "space"], as_index=False).agg(
        days=("date", "size"), events_in_region=("hits", "sum"), region_event_days=("has_event", "sum"),
        mean_conditional_mass=("mass", "mean"), min_volume_fraction=("volume_fraction", "min"),
        max_volume_fraction=("volume_fraction", "max"))
    write_csv(OUTPUT / "region_summary.csv", aggregate)
    comparison = days.loc[days.origin.eq("frozen_cache")]
    maxima = {column: float(comparison[column].max()) for column in (
        "base_max_abs", "base_l1", "triview_max_abs", "triview_l1", "triview_mask_xor_1", "triview_mask_xor_5")}
    rank_differences = {str(b): int(events[f"own_whole_cell_hit_{b}"].ne(events[f"archive_rank_hit_{b}"]).sum()) for b in (1, 5)}
    write_json(OUTPUT / "summary.json", {
        "days": len(days), "new_forecast_cache_days": 361, "reused_and_replayed_base_days": 115,
        "region_rows": len(regions), "checked_event_model_rows": len(events), "event_count": events.event_id.nunique(),
        "maximum_differences_on_cached_dates": maxima,
        "base_exact_sha256_matches": int(comparison.base_sha256.eq(comparison.gpu_base_sha256).sum()),
        "final_exact_sha256_matches": int(comparison.triview_sha256.eq(comparison.gpu_triview_sha256).sum()),
        "max_cached_selection_mass_error": float(days[["triview_old_mass_abs_1", "triview_old_mass_abs_5"]].max().max()),
        "max_archive_event_nll_error": max(float((events.nll - events.archive_nll).abs().max()),
                                           float((events.replay_nll - events.archive_nll).abs().max())),
        "whole_cell_vs_legacy_point_rank_differences": rank_differences,
        "region_sha256": hash_file(OUTPUT / "regions.csv")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block-days", type=int, default=14)
    parser.add_argument("--max-blocks", type=int)
    args = parser.parse_args()
    if args.block_days <= 0 or (args.max_blocks is not None and args.max_blocks <= 0):
        parser.error("Block length and optional block limit must be positive")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    gpu = torch.cuda.get_device_name(device)
    if "4080 SUPER" not in gpu:
        raise ValueError(f"Expected RTX 4080 SUPER on CUDA:0; found {gpu}")
    (sources, edges, volume, cap, cohort, cache, checkpoint_paths, protocol_hash,
     spatial_reference, region_reference) = load_inputs()
    fixed, digest = fixed_reference(edges, volume, cap)
    run = {"sources": sources, "gpu": gpu, "device": str(device), "torch": str(torch.__version__),
           "numpy": np.__version__, "block_days": args.block_days, "reference_sha256": digest,
           "source_order": "ZYX", "kde_threshold_j": int(ENERGY[0]), "seeds": list(SEEDS),
           "generation": "Frozen forward only. Existing 115 basal fields govern old dates; newly inferred basal fields govern remaining 361 dates."}
    manifest_path = OUTPUT / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != run:
        raise ValueError("Run manifest changed. Existing certified blocks cannot be reused.")
    write_json(manifest_path, run)
    run_hash = hash_file(manifest_path)
    events, rates = load()
    catalogue = exact_domain(events, edges)
    dates = [date for split, (first, last) in PERIODS.items() for date in pd.date_range(first, last) if rates.loc[date, "split"] == split]
    if len(dates) != 476:
        raise ValueError("Incomplete formal date sequence")
    anchors, simple, grid_days = event_anchors(spatial_reference, region_reference, cohort)
    context, _ = ablation.encoder.make_context()
    cases = ablation.cases_with_extension(context)
    grid = context["geo"]
    for frozen_edges, live_edges in zip(edges, (grid.z_edges, grid.y_edges, grid.x_edges), strict=True):
        np.testing.assert_array_equal(frozen_edges, live_edges)
    days = {str(day): idx for idx, day in enumerate(context["xy"].days)}
    static = ablation.strict.static(context, device)
    models = []
    for seed, checkpoint in zip(SEEDS, checkpoint_paths, strict=True):
        frozen = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if frozen["protocol_sha256"] != protocol_hash:
            raise ValueError(f"Protocol mismatch for {checkpoint.name}")
        model = MinimalModel("front_only", seed)
        model.load_state_dict(frozen["model"])
        models.append(model.eval().to(device))
    inputs = (rates, catalogue, edges, volume, cap, fixed, digest, cache, grid_days, anchors, simple)
    blocks = []
    print(f"{gpu} {device} ready for {len(dates)} formal frozen dates", flush=True)
    for start in range(0, len(dates), args.block_days):
        batch = dates[start:start + args.block_days]
        names = [date.date().isoformat() for date in batch]
        block = OUTPUT / "blocks" / f"{names[0]}_to_{names[-1]}"
        process_block(block, {"manifest_sha256": run_hash, "dates": names}, batch,
                      context, days, cases, models, static, device, inputs)
        blocks.append(block)
        if args.max_blocks is not None and len(blocks) >= args.max_blocks:
            break
    if sum(len(json.loads((block / "complete.json").read_text(encoding="utf-8"))["dates"]) for block in blocks) == len(dates):
        combine(blocks)
        print(f"Completed {len(dates)} days; regional output is {OUTPUT / 'regions.csv'}", flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
