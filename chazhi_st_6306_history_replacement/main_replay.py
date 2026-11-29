"""Frozen 6306 spatial replay with synthetic inputs to both history branches."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import truncnorm


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chazhi_st_triview_integrated"))
from predict import ArchivedForecast, budget_masks, normalized_mass

SEEDS = (42, 137, 313)
BUDGETS = (0.01, 0.025, 0.05, 0.10)
VIEWS = {"xy": (1, 0), "xz": (2, 0), "yz": (2, 1)}


def fit_catalog_generator(site, face):
    train = (site.split == "train") & site.strict
    event_day = site.times.astype(int)
    indices = train[event_day]
    anchored = indices & np.isfinite(face[event_day])
    coordinates = site.xyz[indices]
    offset = site.xyz[anchored, 0] - face[event_day[anchored]]
    if not len(coordinates) or not len(offset):
        raise ValueError("A training-only spatial generator requires real train events and front positions")
    band = np.searchsorted([1e3, 1e4, 1e5], site.energy_j[indices], side="right")
    frequency = np.bincount(band, minlength=4)
    return {"training_days": int(train.sum()), "training_events": int(indices.sum()),
            "training_events_with_face": int(anchored.sum()),
            "band_rates": (frequency / train.sum()).tolist(),
            "xyz_mean": coordinates.mean(axis=0).tolist(), "xyz_std": coordinates.std(axis=0).tolist(),
            "front_offset_mean": float(offset.mean()), "front_offset_std": float(offset.std())}


def day_catalog(day, seed, mode, params, face, edges):
    rng = np.random.default_rng([seed, day])
    counts = rng.poisson(params["band_rates"])
    band = np.repeat(np.arange(4), counts)
    energy = np.power(10.0, 2.5 + band)
    lo, hi = np.asarray([(edge[0], edge[-1]) for edge in edges]).T
    if mode == "uniform":
        xyz = rng.uniform(lo, hi, size=(len(band), 3))
    else:
        mean = np.array(params["xyz_mean"])
        std = np.array(params["xyz_std"])
        if np.isfinite(face[day]):
            mean[0] = face[day] + params["front_offset_mean"]
            std[0] = params["front_offset_std"]
        xyz = truncnorm.rvs((lo - mean) / std, (hi - mean) / std, loc=mean, scale=std,
                            size=(len(band), 3), random_state=rng)
    offset = rng.random(len(band))
    order = np.argsort(offset)
    return xyz[order], day + offset[order], energy[order]


def catalog_site(site, rows):
    xyz, times, energy = zip(*rows, strict=True)
    return SimpleNamespace(name=site.name, dates=site.dates, edges=site.edges,
                           xyz=np.concatenate(xyz).reshape(-1, 3), times=np.concatenate(times),
                           energy_j=np.concatenate(energy))


def empty_day():
    return np.empty((0, 3)), np.empty(0), np.empty(0)


def normalizers(engine):
    from vertical_projection_baseline import load_projection_data
    from xy_clean_legacy_protocol import OLD_PROTOCOL

    values = json.loads(OLD_PROTOCOL.read_text(encoding="utf8"))["normalization"]
    result = {"xy": tuple(np.asarray(values[key][:2], dtype=np.float32) for key in ("mean", "std"))}
    for view in ("xz", "yz"):
        data = load_projection_data(view.upper())
        np.testing.assert_array_equal(data.days, engine.context["xy"].days)
        count = data.counts[data.splits["train"]]
        raw = np.stack([np.log1p(count[:, sl].sum(1, dtype=np.int64))
                        for sl in (slice(0, 2), slice(2, 4))], axis=1).astype(np.float32)
        result[view] = (raw.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32),
                        raw.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32))
    return result


def history_frames(history, issue, edges, scales):
    select = slice(np.searchsorted(history.times, issue - 9), np.searchsorted(history.times, issue))
    xyz = history.xyz[select]
    offsets = history.times[select].astype(int) - issue + 9
    channel = (history.energy_j[select] >= 1e4).astype(int)
    cells = [np.minimum(np.searchsorted(edge, xyz[:, axis], side="right") - 1, len(edge) - 2)
             for axis, edge in enumerate(edges)]
    output = {}
    for view, (vertical, horizontal) in VIEWS.items():
        counts = np.zeros((9, 2, len(edges[vertical]) - 1, len(edges[horizontal]) - 1), dtype=np.float32)
        np.add.at(counts, (offsets, channel, cells[vertical], cells[horizontal]), 1)
        mean, std = scales[view]
        output[view] = ((np.log1p(counts) - mean[:, None, None]) / std[:, None, None]).astype(np.float16)
    return output


def explicit_probability(engine, packet, face, scales, history, day, day_str, original=None):
    from frozen_v3 import load_packet

    if original is None:
        original = engine.replay.raw_batch(engine.context, engine.t_index[day_str], engine.device)
    frames = history_frames(history, day, engine.site.edges, scales)
    batch = {view: (torch.as_tensor(frames[view][None], device=engine.device), original[view][1])
             for view in frames}
    reference = load_packet(history, packet, face).components(day, "raw_dynamic").density_field().transpose(2, 1, 0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        features = tuple(feature.float() for feature in engine.model.features(batch))
        correction = engine.model.decoder.scores(features, engine.geology, engine.xyz, chunk=8, use_checkpoint=False)[0]
        correction = engine.bounded(correction).cpu().numpy()
    field = normalized_mass(reference.astype(np.float64) * np.exp(correction))
    return field


def volume_ranks(field, volume, cells):
    if not len(cells[0]):
        return {"mass_nll": np.empty(0), **{key: np.empty(0, dtype=int) for key in ("hit_1", "hit_2p5", "hit_5", "hit_10")}}
    density = (field / volume).ravel()
    vols = volume.ravel()
    event_indices = np.ravel_multi_index(cells, field.shape)
    before = np.array([vols[density > density[ix]].sum() + vols[:ix][density[:ix] == density[ix]].sum()
                       for ix in event_indices])
    hit = before[None, :] < np.asarray(BUDGETS)[:, None] * vols.sum()
    return {"mass_nll": -np.log(field[cells]), **dict(zip(("hit_1", "hit_2p5", "hit_5", "hit_10"), hit, strict=True))}


def project(field, arrays, key):
    for name, axis in (("xy", 0), ("xz", 1), ("yz", 2)):
        arrays[key + "_" + name] = field.sum(axis=axis)


def day_cells(rows):
    return tuple(rows[column].to_numpy(dtype=int) for column in ("iz", "iy", "ix"))


def record_scores(rows, scores, method, seed):
    result = rows[["date", "event_id", "source_row", "ix", "iy", "iz", "voxel_volume_m3"]].copy()
    result["method"] = method
    result["seed"] = seed
    return result.assign(**scores)


def audit_factual(forecast, rows, day_str, packet, face, scales, volume):
    engine, site = forecast.engine, forecast.site
    day = forecast.dates[day_str]
    original = engine.replay.raw_batch(engine.context, engine.t_index[day_str], engine.device)
    rebuilt = history_frames(site, day, site.edges, scales)
    for view, raw in rebuilt.items():
        np.testing.assert_array_equal(raw, original[view][0].cpu().numpy()[0])
    actual = forecast.predict(day_str).probability
    rebuilt = explicit_probability(engine, packet, face, scales, site, day, day_str, original)
    relative = float(np.max(np.abs(np.log(actual) - np.log(rebuilt))))
    if not relative < 2e-5:
        raise ValueError(f"Explicit reproduction disagrees with factual replay: {relative}")
    masks, _ = budget_masks(actual, site.edges, "6306")
    cells = day_cells(rows)
    local = volume_ranks(actual, volume, cells)
    for j, key in enumerate(("hit_1", "hit_2p5", "hit_5", "hit_10")):
        np.testing.assert_array_equal(local[key], masks[j][cells])
    np.testing.assert_allclose(local["mass_nll"], rows.mass_nll, atol=2e-5, rtol=0)
    return actual, relative


def score_all(forecast, common, packet, face, scales, params, volume, output, nseed, limit):
    engine, site = forecast.engine, forecast.site
    groups = list(common.groupby("date", sort=True))
    if limit:
        groups = groups[:limit]
    start = forecast.dates[groups[0][0]] - 9
    end = forecast.dates[groups[-1][0]]
    seeds = SEEDS[:nseed]
    synthetic = {(mode, seed): catalog_site(site, ([empty_day()] +
                  [day_catalog(day, seed, mode, params, face, site.edges) for day in range(start, end)]))
                 for mode in ("uniform", "gaussian") for seed in seeds}
    blank = catalog_site(site, [empty_day()])
    example_day = "2023-06-09" if any(day == "2023-06-09" for day, _ in groups) else groups[0][0]
    cases = {f"{axis}_edges": edge for axis, edge in zip("xyz", site.edges, strict=True)}
    case_rows = common[common.date == example_day]
    cases["observed_xyz"] = site.xyz[np.flatnonzero((site.times.astype(int) == forecast.dates[example_day])
                                      & (site.energy_j >= 1e4))]
    cases["face_x_d2"] = face[forecast.dates[example_day]]
    cases["date"] = np.asarray(example_day)
    if len(cases["observed_xyz"]) != len(case_rows):
        raise ValueError("Illustrative case is not paired with the strict cohort")
    results, parity = [], []
    for step, (day_str, rows) in enumerate(groups, 1):
        day = forecast.dates[day_str]
        cells = day_cells(rows)
        original = engine.replay.raw_batch(engine.context, engine.t_index[day_str], engine.device)
        if step == 1 or day_str == example_day:
            actual, check = audit_factual(forecast, rows, day_str, packet, face, scales, volume)
            parity.append(check)
            if day_str == example_day:
                project(actual, cases, "observed")
        scores = {column: rows[column].to_numpy() for column in ("mass_nll", "hit_1", "hit_2p5")}
        results.append(record_scores(rows, scores, "observed", "archive"))
        empty = explicit_probability(engine, packet, face, scales, blank, day, day_str, original)
        results.append(record_scores(rows, volume_ranks(empty, volume, cells), "empty", "none"))
        if day_str == example_day:
            project(empty, cases, "empty")
        for mode in ("uniform", "gaussian"):
            mixed = np.zeros(volume.shape, dtype=np.float64)
            for seed in seeds:
                path = explicit_probability(engine, packet, face, scales, synthetic[mode, seed], day, day_str, original)
                results.append(record_scores(rows, volume_ranks(path, volume, cells), mode, str(seed)))
                mixed += path / len(seeds)
            results.append(record_scores(rows, volume_ranks(mixed, volume, cells), mode, "mean_field"))
            if day_str == example_day:
                project(mixed, cases, mode)
        if step == 1 or step == len(groups) or step % 5 == 0:
            print(f"Frozen replacement {step}/{len(groups)} days | {day_str}", flush=True)
        if step == 1 or step % 10 == 0:
            pd.concat(results, ignore_index=True).to_csv(output / "events_in_progress.csv", index=False)
    np.savez_compressed(output / "example_maps.npz", **cases)
    return pd.concat(results, ignore_index=True), max(parity)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "replay")
    parser.add_argument("--seeds", type=int, default=len(SEEDS), choices=(1, 2, 3))
    parser.add_argument("--limit", type=int, default=0, help="Run a short parity smoke test")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    forecast = ArchivedForecast("6306")
    print("Loaded exact frozen 6306 model", flush=True)
    engine, site = forecast.engine, forecast.site
    common = forecast.candidate_archive[forecast.candidate_archive.cohort == "common"]
    if len(common) != 137:
        raise ValueError("The strict 137-event archive changed")
    packet, face = engine.r3.to_packet(), engine.r3.face
    params, scales = fit_catalog_generator(site, face), normalizers(engine)
    x, y, z = (np.diff(edges) for edges in site.edges)
    volume = z[:, None, None] * y[None, :, None] * x[None, None, :]
    print(f"Scoring {len(common)} strict events; replacement inputs ready", flush=True)
    rows, parity = score_all(forecast, common, packet, face, scales, params, volume, args.output, args.seeds, args.limit)
    rows.to_csv(args.output / "events.csv", index=False)
    summary = rows.groupby(["method", "seed"]).agg(events=("event_id", "size"),
               mass_nll=("mass_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).reset_index()
    summary.to_csv(args.output / "summary.csv", index=False)
    audit = {"strict_positive_days": int(rows.date.nunique()), "strict_events": int(rows.event_id.nunique()),
             "earliest": str(rows.date.min()), "latest": str(rows.date.max()), "factual_parity_log_mass": parity,
             "synthetic_seed_list": SEEDS[:args.seeds], "synthetic_generator_fit": params,
             "model_inputs_sha256": forecast.provenance,
             "synthetic_method": "Each synthetic calendar day uses fixed training-only Poisson rates by energy band; "
                 "coordinates sampled uniformly or from a train-fitted truncated Gaussian, shifting X by reported D-2 face. "
                 "All recent neural history frames and reference/energy-mark catalog come from the same synthetic stream.",
             "empty_method": "Zero counts before frozen normalization in all views; empty reference/mark catalog. "
                 "Retains frozen static training prior, archived mining and reference layers.",
             "comparison": "Positive events only; location given an event E>=10 kJ. "
                 "Absolute occurrence rates are outside this replay. Mean_field is mean probability across seeds."}
    (args.output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "events_in_progress.csv").unlink(missing_ok=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
