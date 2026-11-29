"""Frozen-grid catalogue preparation and conditional KDE replay for Elk Creek."""

import argparse
import hashlib
import importlib.util
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parent
LOCK = ROOT / "statistical_protocol.json"
SPEC = json.loads(LOCK.read_text(encoding="utf-8"))
LOADER = ROOT.parent / "external_elkcreek" / "evaluate.py"
module_spec = importlib.util.spec_from_file_location("elkcreek_catalogue_v1", LOADER)
source = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(source)
assert SPEC["source_commit"] == source.COMMIT and SPEC["timezone"] == source.ZONE
EDGES = tuple(np.arange(a, b + step, step, dtype=float) for a, b, step in SPEC["grid_edges_m"])
SHAPE = tuple(len(edges) - 1 for edges in EDGES)
N_CELLS = int(np.prod(SHAPE))
VOL = float(np.prod([edges[1] - edges[0] for edges in EDGES]))
FIXED = SPEC["fixed_width_m"]
WIDTHS = SPEC["validation_widths_m"]
BANDS = np.asarray(SPEC["energy_bands_j"], dtype=float)
HIGH = SPEC["target_threshold_j_inclusive"]
LOOKBACK = SPEC["event_history_days"]
UNIFORM = SPEC["uniform_fraction"]
ZONE = SPEC["timezone"]
MODES = tuple(SPEC["modes"][:-1])


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def download(months):
    with ThreadPoolExecutor(max_workers=5) as executor:
        return list(executor.map(source.download_month, months))


def date_sequence(bounds):
    return pd.date_range(bounds[0], bounds[1], inclusive="left", freq="D")


def utc_ns(local_day):
    return pd.Timestamp(local_day).tz_localize(ZONE).value


def time_index(frame):
    return frame["time_utc"].to_numpy(dtype="datetime64[ns]").astype("int64")


def event_voxels(xyz):
    return np.column_stack([np.clip(np.searchsorted(edges, xyz[:, d], side="right") - 1, 0, SHAPE[d]-1)
                            for d, edges in enumerate(EDGES)])


def flatten_cells(xyz):
    return np.ravel_multi_index(event_voxels(xyz).T, SHAPE)


def export_counts(path, frame, cohorts):
    xyz = frame[source.COORDS].to_numpy(dtype=float)
    energy = frame[source.ENERGY].to_numpy(dtype=float)
    ticks = time_index(frame)
    bands = np.searchsorted(BANDS[1:], energy, side="right")
    bins = flatten_cells(xyz)
    tags = []
    days = []
    for tag, bounds in cohorts:
        for day in date_sequence(bounds):
            tags.append(tag)
            days.append(day)
    history = np.zeros((len(days), LOOKBACK, 4, *SHAPE), dtype=np.float32)
    targets = np.zeros((len(days), *SHAPE), dtype=np.int32)
    for idx, date in enumerate(days):
        prior = [(date - pd.Timedelta(days=k)) for k in range(LOOKBACK, -2, -1)]
        pointers = np.searchsorted(ticks, [utc_ns(day) for day in prior])
        for delta, (a, b) in enumerate(zip(pointers[:LOOKBACK], pointers[1:LOOKBACK+1])):
            index = bands[a:b]*N_CELLS + bins[a:b]
            history[idx, delta] = np.bincount(index, minlength=4*N_CELLS).reshape(4, *SHAPE)
        a, b = pointers[-2:]
        c = bins[a:b][energy[a:b] >= HIGH]
        targets[idx] = np.bincount(c, minlength=N_CELLS).reshape(SHAPE)
    date_strings = np.array([day.strftime("%Y-%m-%d") for day in days])
    cohort = np.asarray(tags)
    stage = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(stage, dates=date_strings, cohort=cohort, history=history, targets=targets)
    stage.replace(path)
    print(f"{path}: shape {history.shape}, target count {targets.sum()}, positive days {(targets.sum(axis=(1,2,3))>0).sum()}", flush=True)
    return date_strings, targets


def spatial_axes(xyz, width):
    out = []
    for axis, edges in enumerate(EDGES):
        masses = np.diff(ndtr((edges[None, :] - xyz[:, axis, None]) / width), axis=1)
        out.append((masses / masses.sum(axis=1, keepdims=True)).astype(np.float32))
    return out


def fields_from_parents(xyz, mark_weight, width):
    """Integrate a truncated Gaussian mixture exactly over each regular voxel."""
    mark_weight = np.asarray(mark_weight, dtype=np.float64)
    total = mark_weight.sum(axis=1, keepdims=True)
    if len(xyz) == 0:
        return np.full((len(mark_weight), *SHAPE), 1 / N_CELLS, dtype=np.float32)
    valid = total[:, 0] > 0
    w = np.zeros(mark_weight.shape, dtype=np.float32)
    w[valid] = mark_weight[valid] / total[valid]
    x, y, z = spatial_axes(xyz, width)
    z_product = (y[:, :, None] * z[:, None, :]).reshape(len(xyz), -1)
    dense = ((w[:, None, :] * x.T) @ z_product).reshape(len(w), *SHAPE)
    dense = dense * (1 - UNIFORM) + UNIFORM / N_CELLS
    dense[~valid] = 1 / N_CELLS
    dense /= dense.sum(axis=(1, 2, 3), keepdims=True)
    return dense


def fields_by_width(frame, date_strings, typical, static_xyz, widths):
    ticks = time_index(frame)
    xyz = frame[source.COORDS].to_numpy(dtype=float)
    energy = frame[source.ENERGY].to_numpy(dtype=float)
    bands = np.searchsorted(BANDS[1:], energy, side="right")
    fields = {width: np.empty((len(MODES)+1, len(date_strings), *SHAPE), dtype=np.float32) for width in widths}
    static = {width: fields_from_parents(static_xyz, np.ones((1, len(static_xyz))), width)[0] for width in widths}
    for i, day in enumerate(date_strings):
        date = pd.Timestamp(str(day))
        start, end = utc_ns(date - pd.Timedelta(days=LOOKBACK)), utc_ns(date)
        a, b = np.searchsorted(ticks, [start, end])
        recent = energy[a:b]
        decay = np.exp(-(end - ticks[a:b]) / (SPEC["history_tau_days"] * source.NS_PER_DAY))
        weights = np.array([decay * (recent < HIGH), decay,
                            decay * (1 + np.log1p(typical[bands[a:b]] / HIGH)),
                            decay * (1 + np.log1p(recent / HIGH)), decay * (recent >= HIGH)])
        for width in widths:
            fields[width][:-1, i] = fields_from_parents(xyz[a:b], weights, width)
            fields[width][-1, i] = static[width]
    return fields


def choose_widths(validation, targets, out):
    names = SPEC["modes"]
    n = int(targets.sum())
    if n == 0:
        raise ValueError("The frozen validation segment contains no qualifying targets")
    scores = np.stack([(-np.log(validation[width] / VOL) * targets).sum(axis=(1,2,3,4), dtype=np.float64) / n
                       for width in WIDTHS])
    pd.DataFrame(scores, columns=names).assign(width_m=WIDTHS, n_events=n).to_csv(out / "validation_grid.csv", index=False)
    tuned = {f"{method}_validated": (method, WIDTHS[np.argmin(scores[:, names.index(method)])])
             for method in SPEC["validation_tuned_controls"]}
    return {**{name: (name, FIXED) for name in names}, **tuned}


def select_fields(candidates, chosen):
    return {tag: candidates[width][SPEC["modes"].index(base)] for tag, (base, width) in chosen.items()}


def paired_summary(daily, date_strings):
    counts = daily.pivot(index="date", columns="method", values="n_events").iloc[:, 0].to_numpy()
    nll = daily.pivot(index="date", columns="method", values="nll_sum")
    rows = []
    offsets = np.arange(len(date_strings))
    for interval, label in [(offsets // 7, "7_day"), (offsets // 14, "14_day"),
                            (pd.factorize(pd.Index(date_strings).str[:7])[0], "month")]:
        denominator = np.bincount(interval, weights=counts)
        draws = np.random.default_rng(SPEC["bootstrap_seed"]).integers(0, len(denominator), (10000, len(denominator)))
        n = denominator[draws].sum(axis=1)
        usable = n > 0
        available = int((denominator > 0).sum())
        for left, right in [("band_mark", "unweighted"), ("raw_mark", "band_mark"), ("band_mark", "recent_ab"),
                            ("band_mark", "direct_cd_validated"), ("band_mark", "long_term_validated")]:
            difference = (nll[left] - nll[right]).to_numpy()
            by_block = np.bincount(interval, weights=difference)
            if available > 1:
                low, high = np.quantile(by_block[draws[usable]].sum(axis=1) / n[usable], [0.025, 0.975])
            else:
                low = high = np.nan
            rows.append({"method": left, "reference": right, "block_unit": label,
                         "blocks": len(denominator), "blocks_with_targets": available,
                         "n_events": int(counts.sum()), "delta_nll": difference.sum() / counts.sum(),
                         "q025": low, "q975": high})
    return pd.DataFrame(rows)


def score(frame, test_dates, targets, test_fields, out):
    daily_rows = []
    events = []
    for day, date in enumerate(test_dates):
        target = frame.loc[(frame["date"] == date) & (frame[source.ENERGY] >= HIGH)]
        truth = flatten_cells(target[source.COORDS].to_numpy(dtype=float))
        if not np.array_equal(np.bincount(truth, minlength=N_CELLS), targets[day].ravel()):
            raise ValueError(f"Catalogue label differs from shared targets on {date}")
        for method, grid in test_fields.items():
            p = grid[day].ravel()
            nll = -np.log(p[truth].astype(np.float64) / VOL)
            ranks = np.empty(N_CELLS, dtype=int)
            ranks[np.argsort(-p, kind="stable")] = np.arange(N_CELLS)
            hit = {f"hits_{budget:g}": ranks[truth] < int(N_CELLS * budget) for budget in SPEC["volume_budgets"]}
            daily_rows.append({"date": date, "method": method, "n_events": len(truth),
                               "nll_sum": nll.sum(), **{key: int(values.sum()) for key, values in hit.items()}})
            if len(truth):
                scored = target[["date", "source_month", "source_row"]].copy()
                scored["method"], scored["cell"], scored["density_nll"] = method, truth, nll
                for key, values in hit.items():
                    scored[key] = values
                events.append(scored)
    days = pd.DataFrame(daily_rows)
    days.to_csv(out / "statistical_daily.csv", index=False)
    if not events:
        raise ValueError("The frozen test segment contains no qualifying targets")
    pd.concat(events, ignore_index=True).to_csv(out / "statistical_events.csv", index=False)
    grouped = days.drop(columns="date").groupby("method", sort=False).sum()
    grouped["density_nll"] = grouped["nll_sum"] / grouped["n_events"]
    for budget in SPEC["volume_budgets"]:
        grouped[f"hit_rate_{budget:g}"] = grouped[f"hits_{budget:g}"] / grouped["n_events"]
    grouped.reset_index().to_csv(out / "statistical_summary.csv", index=False)
    paired_summary(days, test_dates).fillna("").to_csv(out / "statistical_paired.csv", index=False)
    print(grouped.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episode", choices=tuple(SPEC["episodes"]), default="2013")
    args = parser.parse_args()
    episode = SPEC["episodes"][args.episode]
    out = ROOT.parent / f"external_elkcreek_{args.episode}"
    out.mkdir(exist_ok=True)
    if out != ROOT:
        (out / LOCK.name).write_bytes(LOCK.read_bytes())
    months = pd.period_range(episode["first_utc_file"], episode["last_utc_file"], freq="M").astype(str).tolist()
    end_dev = months.index(episode["last_development_utc_file"])+1
    dev = download(months[:end_dev])
    development, dev_duplicates = source.events([table for _, table, _ in dev], episode["validation"][1])
    dates, targets = export_counts(out / "development.npz", development, [("train", episode["train"]),
                                                                            ("validation", episode["validation"])])
    train = development.loc[source.split_days(development, episode["train"])]
    training_j = train[source.ENERGY].to_numpy(dtype=float)
    rings = np.searchsorted(BANDS[1:], training_j, side="right")
    typical = np.array([np.median(training_j[rings == band]) if np.any(rings == band) else BANDS[band]
                        for band in range(len(BANDS))])
    static_xyz = train.loc[train[source.ENERGY] >= HIGH, source.COORDS].to_numpy(dtype=float)
    valid_dates = date_sequence(episode["validation"]).strftime("%Y-%m-%d").to_numpy(dtype=str)
    assert np.array_equal(valid_dates, dates[-len(valid_dates):])
    validation = fields_by_width(development, valid_dates, typical, static_xyz, WIDTHS)
    chosen = choose_widths(validation, targets[-len(valid_dates):], out)
    write_json(out / "statistical_selection.json", {"episode": args.episode, "locked_protocol_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                     "band_median_j": typical.tolist(), "chosen": chosen,
                     "before_test_file_decode": True,
                     "training_c_plus_d": len(static_xyz)})
    valid_fields = select_fields(validation, chosen)
    del validation
    later = download(months[end_dev:])
    whole = dev + later
    catalogue, duplicates = source.events([table for _, table, _ in whole], episode["test"][1])
    test_dates, test_targets = export_counts(out / "test.npz", catalogue, [("test", episode["test"])])
    write_json(out / "catalogue_audit.json", {"episode": args.episode, "source_files": {month: report for month, _, report in whole},
                "development_duplicates_removed": dev_duplicates, "catalogue_duplicates_removed": duplicates,
                "calendar_days": {"train": len(dates)-len(valid_dates), "validation": len(valid_dates), "test": len(test_dates)},
                "n_high_events": {"train": int(targets[:-len(valid_dates)].sum()), "validation": int(targets[-len(valid_dates):].sum()),
                                  "test": int(test_targets.sum())},
                "test_days_with_target": int((test_targets.sum(axis=(1,2,3)) > 0).sum()),
                "test_days_with_any_catalogue_row": int(catalogue.loc[source.split_days(catalogue, episode["test"]), "date"].nunique()),
                "targets_coverage_caveat": "They count observed E>=10000 J events only. No day-level monitor uptime confirmation."})
    test = select_fields(fields_by_width(catalogue, test_dates, typical, static_xyz,
                                        sorted({width for _, width in chosen.values()})), chosen)
    np.savez_compressed(out / "statistical_fields.npz", dates=np.concatenate((valid_dates, test_dates)),
                        **{key: np.concatenate((valid_fields[key], test[key])) for key in test})
    score(catalogue, test_dates, test_targets, test, out)


if __name__ == "__main__":
    main()
