"""Run the two-face midnight forecast replay and export its paired scores."""

import argparse
import csv
from dataclasses import replace
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import gammaln

from catalog import load_site
from spatial import ARMS, SpatialForecast
from temporal import fit_counts


ROOT = Path(__file__).resolve().parent
SITES = ("6306", "1208")
MODELS = {
    "constant": ("constant", "static"),
    "history9": ("history9", "static"),
    "history9_adjusted": ("history9_adjusted", "static"),
    "mining": ("mining", "static"),
    "recent_day": ("recent_day", "day_grid"),
    "recent_exact": ("recent_exact", "exact_time"),
    "mining_recent_day": ("mining_recent_day", "day_grid"),
    "mining_recent_exact": ("mining_recent_exact", "exact_time"),
    "exact_xyz": ("mining_recent_exact", "exact_xyz"),
    "band_xyz": ("mining_recent_exact", "band_xyz"),
    "marked_xyz": ("mining_recent_exact", "marked_xyz"),
    "hawkes_day": ("hawkes_day", "day_grid"),
    "hawkes_exact_dailyfit": ("hawkes_exact_dailyfit", "exact_time"),
    "hawkes": ("hawkes", "exact_time"),
}
DAILY_PAIRS = [
    ("history9", "constant"), ("recent_day", "history9"),
    ("recent_exact", "recent_day"), ("mining", "constant"),
    ("mining_recent_day", "recent_day"), ("mining_recent_day", "mining"),
    ("mining_recent_exact", "mining_recent_day"),
    ("exact_xyz", "mining_recent_exact"), ("band_xyz", "exact_xyz"),
    ("marked_xyz", "band_xyz"), ("marked_xyz", "mining_recent_day"),
    ("hawkes_exact_dailyfit", "hawkes_day"), ("hawkes", "mining_recent_exact"),
    ("hawkes", "recent_exact"),
]
SPATIAL_PAIRS = [
    ("day_grid", "static"), ("exact_time", "day_grid"),
    ("exact_position", "day_grid"), ("exact_xyz", "exact_time"),
    ("exact_xyz", "day_grid"), ("band_xyz", "exact_xyz"),
    ("marked_xyz", "band_xyz"), ("marked_xyz", "day_grid"),
]


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path.name}")
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def local_dir(path):
    path = path.resolve()
    if not path.is_relative_to(ROOT):
        raise ValueError("Results and predictions must stay in the experiment directory")
    path.mkdir(parents=True, exist_ok=True)
    return path


def omit_blasts(site):
    keep = ~site.explicit_blast
    return replace(site, **{key: getattr(site, key)[keep] for key in (
        "event_ids", "times", "xyz", "voxels", "energy_j", "explicit_blast"
    )})


def probability_field(path, forecast, day, arm, mu):
    p_xyz = forecast.field(day, arm)
    if not np.isclose(p_xyz.sum(), 1.0, atol=1e-10, rtol=0) or p_xyz.min() <= 0:
        raise ValueError("Invalid XYZ probability mass")
    a, b = forecast.cd_by_day[day:day + 2]
    cell = forecast.cells[a:b]
    if len(cell):
        expected = forecast.observed_mass(arm, [day])[a:b]
        np.testing.assert_allclose(p_xyz[tuple(cell.T)], expected, rtol=2e-9, atol=3e-15)
    np.savez_compressed(path, p_xyz=p_xyz.astype(np.float32),
                        x_edges_m=forecast.site.edges[0], y_edges_m=forecast.site.edges[1],
                        z_edges_m=forecast.site.edges[2], mu_cd=mu,
                        issue_date=forecast.site.dates[day].isoformat(), spatial_arm=arm)
    return {"file": path.name, "date": forecast.site.dates[day].isoformat(), "shape_xyz": list(p_xyz.shape),
            "mass_sum_float64": float(p_xyz.sum()), "mu_cd": float(mu), "verified_voxels": b - a}


def score_site(site, results, mode):
    if not (np.all(np.isfinite(site.energy_j)) and np.all(site.energy_j >= 0)):
        raise ValueError(f"Invalid raw J in {site.name}")
    if np.any(np.diff(site.times) < 0) or len(set(site.event_ids)) != len(site.event_ids):
        raise ValueError(f"Unsorted or non-unique event keys in {site.name}")
    spatial = SpatialForecast(site)
    spatial_meta = spatial.choose()
    rates, temporal_meta = fit_counts(site)
    active_models = {key: pair for key, pair in MODELS.items() if pair[0] in rates}
    main_days = np.flatnonzero(site.primary & np.isin(site.split, ["validation", "evaluation"]))
    log_p = {arm: -np.log(spatial.observed_mass(arm, main_days)) for arm in ("static", *ARMS)}
    volumes = np.prod([
        np.diff(edge)[spatial.cells[:, axis]] for axis, edge in enumerate(site.edges)
    ], axis=0)
    daily, events, coverage = [], [], []
    for day in range(len(site.dates)):
        a, b = spatial.cd_by_day[day:day + 2]
        coverage.append({"site": site.name, "date": site.dates[day].isoformat(), "split": site.split[day],
                         "observed_proxy": int(site.observed[day]), "target_ok": int(site.target_ok[day]),
                         "primary": int(site.primary[day]), "strict": int(site.strict[day]),
                         "n_catalog": int(spatial.by_day[day + 1] - spatial.by_day[day]), "n_cd": int(b - a),
                         "n_explicit_blast_cd": int(np.count_nonzero(site.explicit_blast[spatial.cd_indices[a:b]]))})
    for cohort in ("primary", "strict") if mode == "all" else (mode,):
        days = main_days[site.strict[main_days]] if cohort == "strict" else main_days
        for day in days:
            a, b = spatial.cd_by_day[day:day + 2]
            n = int(b - a)
            _, in_voxel = np.unique(spatial.cells[a:b], axis=0, return_counts=True)
            correction = float(gammaln(in_voxel + 1).sum() - gammaln(n + 1))
            common = {"site": site.name, "cohort": cohort, "split": site.split[day],
                      "date": site.dates[day].isoformat()}
            for method, (count, arm) in active_models.items():
                mu = float(rates[count][day])
                if not np.isfinite(mu) or mu <= 0:
                    raise ValueError(f"Nonpositive daily mean for {site.name}/{day}/{method}")
                count_nll = mu - n * np.log(mu) + gammaln(n + 1)
                spatial_nll = float(log_p[arm][a:b].sum())
                daily.append({**common, "method": method, "n_cd": n, "mu": mu,
                              "count_nll": count_nll, "joint_nll": count_nll + spatial_nll + correction,
                              "spatial_mass_nll": spatial_nll, "factorial_correction": correction,
                              "count_arm": count, "spatial_arm": arm})
            for method, score in log_p.items():
                for i in range(a, b):
                    ix, iy, iz = spatial.cells[i]
                    parent_index = spatial.cd_indices[i]
                    events.append({**common, "event_id": site.event_ids[parent_index], "method": method,
                                   "spatial_nll": score[i], "voxel_volume_m3": volumes[i],
                                   "ix": ix, "iy": iy, "iz": iz, "energy_j": site.energy_j[parent_index]})
    case = None
    if mode == "all":
        day = next(day for day in main_days if site.split[day] == "evaluation"
                   and spatial.cd_by_day[day + 1] > spatial.cd_by_day[day])
        case = probability_field(results / f"{site.name}_example_xyz.npz", spatial, day, "marked_xyz",
                                 rates[MODELS["marked_xyz"][0]][day])
    return daily, events, coverage, {"catalog": site.meta, "source_hashes": site.source_hashes,
                                     "spatial": spatial_meta, "temporal": temporal_meta, "example_xyz": case}


def summarize(rows, metric, unit):
    grouped = {}
    for row in rows:
        key = tuple(row[field] for field in ("site", "cohort", "split", "method"))
        grouped.setdefault(key, []).append(row)
    output = []
    for key, records in sorted(grouped.items()):
        label = dict(zip(("site", "cohort", "split", "method"), key))
        count_info = {}
        if unit == "day":
            count_info = {"observed_cd": sum(row["n_cd"] for row in records),
                          "expected_cd": np.sum([row["mu"] for row in records]),
                          "mae": np.mean([abs(row["n_cd"] - row["mu"]) for row in records]),
                          "joint_nll_per_day": np.mean([row["joint_nll"] for row in records])}
        output.append({**label, "n": len(records), metric: np.mean([row[metric] for row in records]), **count_info})
    return output


def paired(rows, metrics, pairs, event_level):
    groups = {}
    key_columns = ("site", "cohort", "split", "method")
    for row in rows:
        key = tuple(row[field] for field in key_columns)
        match_key = (row["date"], row["event_id"]) if event_level else (row["date"],)
        groups.setdefault(key, {})[match_key] = row
    output = []
    rng = np.random.default_rng(63061208)
    for site, cohort, split in sorted({key[:3] for key in groups}):
        label = {"site": site, "cohort": cohort, "split": split}
        for arm, ref in pairs:
            left = groups.get((site, cohort, split, arm))
            right = groups.get((site, cohort, split, ref))
            if left is None or right is None:
                continue
            if left.keys() != right.keys():
                raise ValueError(f"Unpaired keys in {site}/{cohort}/{split}/{arm}/{ref}")
            keys = sorted(left)
            days = np.array([date.fromisoformat(key[0]).toordinal() for key in keys])
            for metric in metrics:
                delta = np.array([left[key][metric] - right[key][metric] for key in keys])
                for block_days in (14, 28):
                    _, block = np.unique((days - days.min()) // block_days, return_inverse=True)
                    totals = np.bincount(block, weights=delta)
                    sizes = np.bincount(block)
                    sample = rng.integers(len(sizes), size=(5000, len(sizes)))
                    estimate = totals[sample].sum(axis=1) / sizes[sample].sum(axis=1)
                    lo, hi = np.quantile(estimate, [0.025, 0.975]) if len(sizes) >= 4 else ("", "")
                    output.append({**label, "method": arm, "reference": ref, "metric": metric,
                                   "n": len(keys), "delta": delta.mean(), "lo95": lo, "hi95": hi,
                                   "block_days": block_days, "blocks_with_scores": len(sizes)})
    return output


def predict(args, results):
    if args.site is None:
        raise ValueError("--site is required with --predict-date")
    metadata = json.loads((results / "run_metadata.json").read_text(encoding="utf-8"))
    site = load_site(args.site)
    settings = metadata["sites"][args.site]["spatial"]
    if site.source_hashes != metadata["sites"][args.site]["source_hashes"]:
        raise ValueError("The source snapshots changed since this run")
    forecast = SpatialForecast(site)
    forecast.settings = (settings["bandwidth_xy_m"], settings["decay_days"], settings["static_fraction"])
    day = site.dates.index(args.predict_date)
    with (results / "daily_scores.csv").open(encoding="utf-8", newline="") as file:
        row = next((row for row in csv.DictReader(file) if row["site"] == args.site
                    and row["date"] == args.predict_date.isoformat() and row["method"] == args.method
                    and row["cohort"] == "primary"), None)
    if row is None:
        raise ValueError("No scored primary forecast for that date and method")
    path = results / f"{args.site}_{args.predict_date}_{args.method}_xyz.npz"
    print(json.dumps(probability_field(path, forecast, day, row["spatial_arm"], float(row["mu"])), default=int))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "v1")
    parser.add_argument("--site", choices=SITES)
    parser.add_argument("--predict-date", type=date.fromisoformat)
    parser.add_argument("--method", choices=MODELS, default="marked_xyz")
    parser.add_argument("--no-blast-sensitivity", action="store_true")
    args = parser.parse_args()
    results = local_dir(args.results)
    if args.predict_date:
        predict(args, results)
        return
    input_hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in
                    ("catalog.py", "spatial.py", "temporal.py", "run_experiment.py")}
    metadata = {"protocol": "protocol.md", "code_sha256": input_hashes, "models": MODELS, "sites": {}}
    daily, events, coverage = [], [], []
    for name in ([args.site] if args.site else SITES):
        print(f"{name}: loading catalog and running primary + strict", flush=True)
        site = load_site(name)
        site_daily, site_events, site_coverage, meta = score_site(site, results, "all")
        metadata["sites"][name] = meta
        events.extend(site_events)
        daily.extend(site_daily)
        coverage.extend(site_coverage)
        if name == "1208" and not args.no_blast_sensitivity and site.explicit_blast.any():
            print("1208: refitting after excluding explicit blast / presplit entries", flush=True)
            extra_daily, extra_events, _, extra = score_site(omit_blasts(site), results, "exclude_explicit_blast")
            events.extend(extra_events)
            daily.extend(extra_daily)
            meta["exclude_explicit_blast"] = {"removed_events": int(site.explicit_blast.sum()),
                                               "spatial": extra["spatial"], "temporal": extra["temporal"]}
    write_csv(results / "daily_scores.csv", daily)
    write_csv(results / "event_scores.csv", events)
    write_csv(results / "cohort.csv", coverage)
    write_csv(results / "daily_summary.csv", summarize(daily, "count_nll", "day"))
    write_csv(results / "spatial_summary.csv", summarize(events, "spatial_nll", "event"))
    write_csv(results / "paired_daily.csv", paired(daily, ("count_nll", "joint_nll"), DAILY_PAIRS, False))
    write_csv(results / "paired_spatial.csv", paired(events, ("spatial_nll",), SPATIAL_PAIRS, True))
    (results / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, default=int) + "\n",
                                                encoding="utf-8")
    print(f"Wrote {len(daily)} daily and {len(events)} event score rows to {results}", flush=True)


if __name__ == "__main__":
    main()
