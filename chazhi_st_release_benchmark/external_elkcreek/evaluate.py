"""External Elk Creek event-location replay with a locked shared kernel."""

import hashlib
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial.distance import cdist
from scipy.special import ndtr


ROOT = Path(__file__).resolve().parent
PROTOCOL = ROOT / "protocol.json"
SPEC = json.loads(PROTOCOL.read_text(encoding="utf-8"))
OUT = ROOT / "results"
ZONE = SPEC["local_zone"]
BOX = np.asarray(SPEC["region_xyz_m"], dtype=float)
THRESHOLD = SPEC["target_energy_min_J"]
BANDS = np.asarray(SPEC["energy_band_boundaries_J"], dtype=float)
UNIFORM = SPEC["background_uniform_fraction"]
METHODS = tuple(SPEC["methods"])
COORDS = ["Location X", "Location Y", "Location Z"]
ENERGY = "totalRadiatedEnergy"
ERROR = "Location Error"
TYPE = "Classification Tag"
COLUMNS = ["Date", *COORDS, ENERGY, ERROR, TYPE]
COMMIT = SPEC["source_commit"]
BASE = f"https://raw.githubusercontent.com/niosh-mining/elkcreek/{COMMIT}"
NS_PER_DAY = 86400 * 10**9


def write_json(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def download_month(month):
    path = f"data/raw/events/rocksigma_events/{month}_rocksigma.parquet"
    url = f"{BASE}/{path}"
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "ElkCreekResearchReplay"}), timeout=45) as response:
                data = response.read()
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)

    table = pq.read_table(io.BytesIO(data), columns=COLUMNS).to_pandas()
    table["time_utc"] = pd.to_datetime(table["Date"], format="mixed", utc=True, errors="coerce")
    table["source_month"] = month
    table["source_row"] = np.arange(len(table))
    finite = np.isfinite(table[[*COORDS, ENERGY, ERROR]].to_numpy(dtype=float)).all(axis=1)
    report = {
        "url": url,
        "sha256": hashlib.sha256(data).hexdigest(),
        "bytes": len(data),
        "rows": len(table),
    }
    accepted = table.loc[
        finite & table["time_utc"].notna() & (table[TYPE] == "e") & (table[ENERGY] > 0)
        & (table[ERROR] >= 0) & (table[ERROR] < SPEC["location_error_below_m"])
        & np.logical_and(table[COORDS].to_numpy() >= BOX[:, 0], table[COORDS].to_numpy() <= BOX[:, 1]).all(axis=1),
        ["time_utc", *COORDS, ENERGY, ERROR, "source_month", "source_row"],
    ]
    return month, accepted, report


def events(frames, end):
    cut = pd.concat(frames, ignore_index=True)
    cut = cut.loc[cut["time_utc"] < pd.Timestamp(end, tz=ZONE)].copy()
    old_count = len(cut)
    cut = cut.drop_duplicates(["time_utc", *COORDS, ENERGY], keep="first").sort_values("time_utc", kind="stable")
    cut["date"] = cut["time_utc"].dt.tz_convert(ZONE).dt.strftime("%Y-%m-%d")
    return cut.reset_index(drop=True), old_count - len(cut)


def band_ids(energy):
    return np.searchsorted(BANDS[1:], energy, side="right")


def split_days(frame, bounds):
    return frame["date"].ge(bounds[0]) & frame["date"].lt(bounds[1])


def bandwidth_scores(frame, date_bounds, bandwidths, typical):
    utc_time = frame["time_utc"].to_numpy(dtype="datetime64[ns]").astype("int64")
    coords = frame[COORDS].to_numpy(dtype=float)
    energy = frame[ENERGY].to_numpy(dtype=float)
    selected = frame.loc[split_days(frame, date_bounds) & frame[ENERGY].ge(THRESHOLD)]
    results = {bandwidth: [] for bandwidth in bandwidths}
    box_volume = float(np.prod(BOX[:, 1] - BOX[:, 0]))

    for day, target in selected.groupby("date", sort=False):
        date = pd.Timestamp(day)
        issue = date.tz_localize(ZONE).value
        window_start = (date - pd.Timedelta(days=SPEC["history_days"])).tz_localize(ZONE).value
        low, high = np.searchsorted(utc_time, [window_start, issue], side="left")
        history = coords[low:high]
        marks = energy[low:high]
        decay = np.exp(-(issue - utc_time[low:high]) / (SPEC["temporal_exponential_tau_days"] * NS_PER_DAY))
        weights = np.column_stack((
            decay * (marks < THRESHOLD),
            decay,
            decay * (1 + np.log1p(marks / THRESHOLD)),
            decay * (1 + np.log1p(typical[band_ids(marks)] / THRESHOLD)),
        ))
        totals = weights.sum(axis=0)
        usable = totals > 0
        weights[:, usable] /= totals[usable]
        squared = cdist(coords[target.index], history, "sqeuclidean")

        for width in bandwidths:
            if len(history):
                mass = np.prod(ndtr((BOX[:, 1] - history) / width) - ndtr((BOX[:, 0] - history) / width), axis=1)
                kernel = np.exp(-squared / (2 * width**2)) / (mass * (np.sqrt(2 * np.pi) * width)**3)
                density = (1 - UNIFORM) * (kernel @ weights) + UNIFORM / box_volume
            else:
                density = np.empty((len(target), len(METHODS)))
            density[:, ~usable] = 1 / box_volume
            if not np.all(np.isfinite(density) & (density > 0)):
                raise RuntimeError(f"Invalid density for {day} and {width} m")

            event_rows = target[["date", "time_utc", "source_month", "source_row", ENERGY, ERROR]].copy()
            event_rows["window_events"] = len(history)
            event_rows["window_ab_events"] = int(np.count_nonzero(marks < THRESHOLD))
            event_rows[[f"nll_{method}" for method in METHODS]] = -np.log(density)
            results[width].append(event_rows)

    return {width: pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
            for width, frames in results.items()}


def paired(test):
    months = pd.date_range(*SPEC["test"], inclusive="left", freq="MS").strftime("%Y-%m")
    calendar_days = pd.date_range(*SPEC["test"], inclusive="left", freq="D")
    fourteen_day_blocks = range((len(calendar_days) + 13) // 14)
    results = []
    daily = []
    for left, right in [SPEC["primary_comparison"], *SPEC["secondary_comparisons"]]:
        comparison = f"{left}-{right}"
        delta = test[f"nll_{left}"] - test[f"nll_{right}"]
        dates = pd.to_datetime(test["date"])
        work = pd.DataFrame({
            "local_date": test["date"],
            "month": test["date"].str[:7],
            "block14": (dates - pd.Timestamp(SPEC["test"][0])).dt.days // 14,
            "delta": delta,
        })
        days = work.groupby("local_date", sort=True)["delta"].agg(["count", "mean"])
        daily.extend(dict(comparison=comparison, date=day, **row.to_dict()) for day, row in days.iterrows())
        for unit, expected in (("month", months), ("block14", fourteen_day_blocks)):
            block = work.groupby(unit)["delta"].agg(["sum", "count"]).reindex(expected, fill_value=0)
            rng = np.random.default_rng(SPEC["random_seed"])
            indices = rng.integers(0, len(block), size=(10000, len(block)))
            n = block["count"].to_numpy()[indices].sum(axis=1)
            total = block["sum"].to_numpy()[indices].sum(axis=1)
            sample = total[n > 0] / n[n > 0]
            q025, q975 = np.quantile(sample, [0.025, 0.975])
            results.append({"comparison": comparison, "blocks": unit, "n_blocks": len(block),
                            "n_blocks_with_targets": int((block["count"] > 0).sum()),
                            "n_events": len(delta), "delta_nll": delta.mean(), "q025": q025, "q975": q975})
    return pd.DataFrame(results), pd.DataFrame(daily)


def main():
    OUT.mkdir(exist_ok=True)
    months = pd.period_range(*SPEC["utc_monthly_files_first_last"], freq="M").astype(str).tolist()
    # May/June local-day validation needs the first UTC hours of July.
    boundary_month = pd.Timestamp(SPEC["validation"][1], tz=ZONE).tz_convert("UTC").strftime("%Y-%m")
    development_months = [month for month in months if month <= boundary_month]
    with ThreadPoolExecutor(max_workers=4) as executor:
        development = list(executor.map(download_month, development_months))
    before, dev_duplicates = events([frame for _, frame, _ in development], SPEC["validation"][1])
    training = before.loc[split_days(before, SPEC["train"]), ENERGY].to_numpy(dtype=float)
    labels = band_ids(training)
    typical = np.array([np.median(training[labels == band]) if np.any(labels == band) else BANDS[band]
                        for band in range(len(BANDS))])
    widths = SPEC["validation_bandwidth_grid_m"]
    validation = bandwidth_scores(before, SPEC["validation"], widths, typical)
    if len(validation[widths[0]]) < SPEC["minimum_validation_high_events"]:
        raise RuntimeError("Insufficient validation high-energy events under the locked quality and time criteria")
    validation_summary = pd.DataFrame(
        [{"bandwidth_m": width, "n_events": len(rows), **rows.filter(regex="^nll_").mean().to_dict()}
         for width, rows in validation.items()]
    )
    width = min(widths, key=lambda value: validation[value]["nll_unweighted"].mean())
    selection = {
        "protocol_sha256": hashlib.sha256(PROTOCOL.read_bytes()).hexdigest(),
        "catalog_commit": COMMIT,
        "band_representative_energy_j": typical.tolist(),
        "selected_shared_bandwidth_m": width,
        "validation_events": len(validation[width]),
        "validation_positive_days": int(validation[width]["date"].nunique()),
        "development_files": {month: report for month, _, report in development},
    }
    validation_summary.to_csv(OUT / "validation_bandwidth.csv", index=False)
    write_json(OUT / "selection_frozen.json", selection)
    print("Frozen bandwidth", width, "m; validation C+D", len(validation[width]), flush=True)

    with ThreadPoolExecutor(max_workers=4) as executor:
        holdout = list(executor.map(download_month, [month for month in months if month > boundary_month]))
    all_months = development + holdout
    catalog, test_duplicates = events([frame for _, frame, _ in all_months], SPEC["test"][1])
    test = bandwidth_scores(catalog, SPEC["test"], [width], typical)[width]
    if (len(test) < SPEC["minimum_test_high_events"]
            or test["date"].str[:7].nunique() < SPEC["minimum_test_positive_months"]):
        raise RuntimeError("Insufficient holdout high-energy events or distinct months under the locked criteria")
    scores, by_date = paired(test)
    metrics = pd.DataFrame({"method": METHODS, "mean_nll": test.filter(regex="^nll_").mean().to_numpy(),
                            "n_events": len(test)})
    metrics.to_csv(OUT / "test_metrics.csv", index=False)
    scores.to_csv(OUT / "paired_blocks.csv", index=False)
    by_date.to_csv(OUT / "paired_dates.csv", index=False)
    test.to_csv(OUT / "test_event_scores.csv", index=False)
    monthly = test.assign(month=test["date"].str[:7]).groupby("month").agg(
        events=("date", "size"), positive_days=("date", "nunique"), **{
            f"nll_{method}": (f"nll_{method}", "mean") for method in METHODS
        })
    monthly.to_csv(OUT / "test_monthly.csv")
    write_json(OUT / "catalog_audit.json", {
        "source_files": {month: report for month, _, report in all_months},
        "deduplicated_exact_development_rows": dev_duplicates,
        "deduplicated_exact_full_rows": test_duplicates,
        "eligible_training_events": len(training),
        "eligible_training_high_events": int(np.count_nonzero(training >= THRESHOLD)),
        "eligible_test_events": int(split_days(catalog, SPEC["test"]).sum()),
        "test_high_events": len(test),
        "test_positive_days": int(test["date"].nunique()),
        "holdout_days": len(pd.date_range(*SPEC["test"], inclusive="left", freq="D")),
        "zero_history_targets": int((test["window_events"] == 0).sum()),
        "zero_ab_history_targets": int((test["window_ab_events"] == 0).sum()),
        "coverage_caveat": "Zero catalog entries do not establish network uptime. This is conditional space scoring.",
    })
    print(metrics.to_string(index=False))
    print(scores.to_string(index=False))


if __name__ == "__main__":
    main()
