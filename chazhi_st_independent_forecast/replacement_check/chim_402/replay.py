"""Replay three frozen, catalogue-conditional spatial kernels on CHIM 402."""

import hashlib
import importlib.util
import io
import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
LOCK_HASH = "0ac2898630387752b462dd1093076b9f35bd3920cd68b4d1977ec0a9f4e04fe9"
KERNEL = ROOT / "chazhi_st_release_benchmark/external_elkcreek_2013/prepare_and_score.py"
PILOT = ROOT / "chazhi_st_adaptive_octree/adaptive_kde/kernel_adaptation.py"
XYZ = ["X", "Y", "Z"]
DAY_NS = pd.Timedelta(days=1).value


def verified_bytes(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Unexpected SHA256 for {path}")
    return data


def load_module(name, path, expected):
    verified_bytes(path, expected)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_source(spec):
    with urlopen(spec["source_url"], timeout=35) as response:
        source_bytes = response.read()
    if hashlib.sha256(source_bytes).hexdigest() != spec["source_sha256"]:
        raise ValueError("Downloaded source does not match the locked workbook")
    frame = pd.read_excel(io.BytesIO(source_bytes))
    if frame.columns.tolist() != ["日期", "时间", *XYZ, "能量"]:
        raise ValueError("Unexpected CHIM worksheet schema")
    frame = frame.rename(columns={"能量": "energy_j"})
    frame["time"] = pd.to_datetime(frame.pop("日期")) + pd.to_timedelta(frame.pop("时间").astype(str))
    frame["day"] = frame["time"].dt.normalize()
    frame["source_row"] = frame.index + 2
    if not np.isfinite(frame[[*XYZ, "energy_j"]]).all().all() or not frame.energy_j.gt(0).all() or frame.time.isna().any():
        raise ValueError("Missing or invalid event values in the locked source workbook")
    return frame.sort_values("time", kind="stable").reset_index(drop=True)


def dates(bounds):
    return pd.date_range(*bounds, freq="D")


def configure_grid(grid, development, spec):
    step = spec["grid_width_m"]
    pad = spec["padding_m"]
    low = np.floor((development[XYZ].min().to_numpy() - pad) / step) * step
    high = np.ceil((development[XYZ].max().to_numpy() + pad) / step) * step
    grid.EDGES = tuple(np.arange(a, b + step, step) for a, b in zip(low, high, strict=True))
    grid.SHAPE = tuple(len(edges) - 1 for edges in grid.EDGES)
    grid.N_CELLS = int(np.prod(grid.SHAPE))
    grid.VOL = step ** 3
    grid.UNIFORM = spec["uniform_fraction"]
    return low, high


def early_band_medians(development, spec):
    boundaries = np.array(spec["energy_bands_j"], dtype=float)
    energies = development.energy_j.to_numpy()
    bands = np.searchsorted(boundaries[1:], energies, side="right")
    typical = np.array([
        np.median(energies[bands == band]) if np.any(bands == band) else boundary
        for band, boundary in enumerate(boundaries)
    ])
    return boundaries, typical


def replay(grid, pilot, spec, frame, eligible, domain, band_settings):
    low, high = domain
    boundaries, typical = band_settings
    days = frame.day.to_numpy()
    ticks = frame.time.to_numpy(dtype="datetime64[ns]").astype("int64")
    positions = frame[XYZ].to_numpy(dtype=float)
    energies = frame.energy_j.to_numpy()
    in_domain = ((positions >= low) & (positions < high)).all(axis=1)
    target_energy = energies >= spec["high_threshold_j"]
    history_days = spec["lookback_days"]
    tau = DAY_NS * spec["tau_days"]
    width = spec["width_m"]
    budgets = tuple(spec["volume_budgets"])
    score_rows = []
    coverage = []
    exclusions = []
    for day in eligible:
        start = day - pd.Timedelta(days=history_days)
        stop = day + pd.Timedelta(days=1)
        left, middle, right = np.searchsorted(ticks, [start.value, day.value, stop.value])
        if len(np.unique(days[left:right])) != history_days + 1:
            raise ValueError(f"Unsigned daily support in issue history for {day.date()}")
        history = np.arange(left, middle)[in_domain[left:middle]]
        target = np.arange(middle, right)[target_energy[middle:right]]
        outside = target[~in_domain[target]]
        score_index = target[in_domain[target]]
        day_s = day.date().isoformat()
        coverage.append({"date": day_s, "history_rows": middle - left, "history_in_domain": len(history),
                         "target_day_rows": right - middle, "high_source": len(target),
                         "high_in_domain": len(score_index), "high_outside_domain": len(outside)})
        exclusions.extend(frame.iloc[outside][["time", "source_row", *XYZ, "energy_j"]].to_dict("records"))
        if not len(score_index):
            continue
        base = np.exp(-(day.value - ticks[history]) / tau)
        bands = np.searchsorted(boundaries[1:], energies[history], side="right")
        marked = base * (1 + np.log1p(typical[bands] / spec["high_threshold_j"]))
        scale = pilot.scales_from_history(positions[history], base, np.repeat(width, 3), spec["adaptation_alpha"])
        fixed = grid.fields_from_parents(positions[history], np.stack((base, marked)), width)
        adaptive = grid.fields_from_parents(positions[history], marked[None, :], (width * scale)[:, None])
        fields = np.concatenate((fixed, adaptive), axis=0)
        np.testing.assert_allclose(fields.sum(axis=(1, 2, 3), dtype=np.float64), 1, rtol=0, atol=2e-6)
        truth_cells = grid.flatten_cells(positions[score_index])
        event_ids = frame.source_row.iloc[score_index].to_numpy()
        for method, field in zip(spec["methods"], fields, strict=True):
            mass = field.ravel()
            order = np.empty(grid.N_CELLS, dtype=np.int64)
            order[np.argsort(-mass, kind="stable")] = np.arange(grid.N_CELLS)
            nll = -np.log(mass[truth_cells].astype(float) / grid.VOL)
            hits = [order[truth_cells] < int(grid.N_CELLS * budget) for budget in budgets]
            score_rows.extend(
                {"date": day_s, "source_row": event, "cell": int(cell), "method": method, "density_nll": value,
                 "hit_1": int(hit_1), "hit_2p5": int(hit_2p5)}
                for event, cell, value, hit_1, hit_2p5 in zip(event_ids, truth_cells, nll, *hits, strict=True)
            )
    return (pd.DataFrame(score_rows), pd.DataFrame(coverage),
            pd.DataFrame(exclusions, columns=["time", "source_row", *XYZ, "energy_j"]))


def paired(scores, eligible, seed):
    wide = scores.pivot(index=["date", "source_row"], columns="method", values="density_nll")
    issued = pd.to_datetime(wide.index.get_level_values("date"))
    comparisons = (("local_band", "fixed_band"), ("fixed_band", "fixed_unweighted"),
                   ("local_band", "fixed_unweighted"))
    pairs, blocks = [], []
    for rule in ("7d", "14d", "month"):
        all_blocks = eligible.to_period("M") if rule == "month" else (eligible - eligible[0]).days // int(rule[:-1])
        target_blocks = issued.to_period("M") if rule == "month" else (issued - eligible[0]).days // int(rule[:-1])
        keys = pd.Index(all_blocks.unique())
        idx = keys.get_indexer(target_blocks)
        counts = np.bincount(idx, minlength=len(keys))
        draws = np.random.default_rng(seed).integers(len(keys), size=(10000, len(keys)))
        denominator = counts[draws].sum(axis=1)
        for candidate, reference in comparisons:
            changes = wide[candidate] - wide[reference]
            sums = np.bincount(idx, weights=changes, minlength=len(keys))
            samples = sums[draws].sum(axis=1)[denominator > 0] / denominator[denominator > 0]
            lower, upper = np.quantile(samples, (0.025, 0.975))
            pairs.append({"candidate": candidate, "reference": reference, "block": rule, "delta_nll": changes.mean(),
                          "lower": lower, "upper": upper, "blocks": len(keys), "target_blocks": int((counts > 0).sum()),
                          "valid_draws": len(samples), "events": len(changes)})
            for key, n, total in zip(keys, counts, sums, strict=True):
                block_days = eligible[all_blocks == key]
                blocks.append({"candidate": candidate, "reference": reference, "block": rule,
                               "start": block_days[0].date(), "end": block_days[-1].date(), "events": n,
                               "delta_nll": total / n if n else None})
    return pd.DataFrame(pairs), pd.DataFrame(blocks)


def main():
    spec = json.loads(verified_bytes(HERE / "protocol.json", LOCK_HASH))
    grid = load_module("frozen_axis_kernels", KERNEL, spec["kernel_code_sha256"])
    pilot = load_module("frozen_bandwidth_pilot", PILOT, spec["pilot_code_sha256"])
    if [pilot.MIN_SCALE, pilot.MAX_SCALE] != spec["adaptation_clip"]:
        raise ValueError("Adaptive pilot clip no longer matches the lock")
    frame = load_source(spec)
    earlier = dates(spec["development_dates_inclusive"])
    later = dates(spec["later_catalogue_dates_inclusive"])
    eligible = dates(spec["target_dates_inclusive"])
    if eligible[0] != later[spec["lookback_days"]] or eligible[-1] != later[-1]:
        raise ValueError("Target dates do not honor the frozen history warm-up")
    for window in (earlier, later):
        if not window.isin(frame.day).all():
            raise ValueError("Locked window includes a date without any source catalogue record")
    development = frame.loc[frame.day.isin(earlier)]
    domain = configure_grid(grid, development, spec)
    settings = early_band_medians(development, spec)
    scores, coverage, exclusions = replay(grid, pilot, spec, frame, eligible, domain, settings)
    pairs, blocks = paired(scores, eligible, spec["bootstrap_seed"])
    summary = scores.groupby("method", sort=False, as_index=False).agg(
        events=("source_row", "size"), density_nll=("density_nll", "mean"),
        hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"),
    )
    audit = {"source_sha256": spec["source_sha256"], "protocol_sha256": LOCK_HASH,
             "catalog_total_rows": len(frame), "development_rows": len(development),
             "development_days": len(earlier), "later_supported_days": len(later), "eligible_days": len(eligible),
             "domain_low_inclusive_m": domain[0].tolist(), "domain_high_exclusive_m": domain[1].tolist(),
             "grid_shape": list(grid.SHAPE), "voxel_volume_m3": grid.VOL, "grid_volume_m3": grid.VOL * grid.N_CELLS,
             "actual_volume_fractions": [int(grid.N_CELLS * x) / grid.N_CELLS for x in spec["volume_budgets"]],
             "early_band_median_j": settings[1].tolist(), "high_source_targets": int(coverage.high_source.sum()),
             "high_source_positive_days": int(coverage.high_source.gt(0).sum()),
             "high_in_domain_targets": int(coverage.high_in_domain.sum()),
             "high_outside_domain_targets": int(coverage.high_outside_domain.sum())}
    output = HERE / "results"
    output.mkdir(exist_ok=True)
    for name, table in (("summary", summary), ("paired", pairs), ("blocks", blocks), ("coverage", coverage),
                        ("event_scores", scores), ("outside_targets", exclusions)):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(pairs.to_string(index=False))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
