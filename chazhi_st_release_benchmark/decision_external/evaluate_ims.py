"""Independent chronological replay of the early public Elk Creek IMS catalogue."""

import hashlib
import importlib.util
import io
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression


HERE = Path(__file__).resolve().parent
LOCK = HERE / "protocol.json"
SPEC = json.loads(LOCK.read_text(encoding="utf-8"))
ROOT = HERE.parent / "external_elkcreek_2013"
ZONE = SPEC["timezone"]
HIGH = SPEC["energy_threshold_j"]
SLOT_ENERGY = np.array(SPEC["fixed_band_representatives_j"])
WIDTHS = SPEC["width_candidates_m"]
COLS = ["Date", "Location X", "Location Y", "Location Z", "Energy Total", "Imported Tag", "Location Residual"]
PIN = SPEC["source_commit"]
URL = f"https://raw.githubusercontent.com/niosh-mining/elkcreek/{PIN}/data/raw/events/ims_events"
DAY_NS = 86_400_000_000_000


def import_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


common = import_path("common_elkreplay", ROOT / "prepare_and_score.py")
grid = import_path("grid_elkreplay", ROOT / "grid_kernels.py")
COORDS = common.source.COORDS
ENERGY = common.source.ENERGY
assert tuple(tuple(axis[[0, -1]]) for axis in common.EDGES) == tuple(tuple(s[:2]) for s in SPEC["grid_edge_spec_m"])
assert common.ZONE == ZONE and common.HIGH == HIGH and common.LOOKBACK == SPEC["lookback_completed_local_days"]
CELL_FEATURES = np.stack(np.meshgrid(*(0.5 * (s[:-1] + s[1:]) for s in common.EDGES), indexing="ij"), axis=-1).reshape(-1, 3)


def download(month):
    url = f"{URL}/{month}_ims.parquet"
    with urlopen(url, timeout=30) as stream:
        blob = stream.read()
    raw = pq.read_table(io.BytesIO(blob), columns=COLS).to_pandas()
    ts = pd.to_datetime(raw["Date"], format="mixed", utc=True, errors="raise")
    numeric = raw[[*COORDS, "Energy Total", "Location Residual"]].to_numpy(dtype=float)
    xyz = numeric[:, :3]
    usable = (np.isfinite(numeric).all(axis=1) & (numeric[:, 3] > 0) &
              (numeric[:, 4] >= 0) & (numeric[:, 4] < 30) & raw["Imported Tag"].isin(["Auto", "Manual"]).to_numpy())
    for axis, edge in enumerate(common.EDGES):
        usable &= (xyz[:, axis] >= edge[0]) & (xyz[:, axis] <= edge[-1])
    frame = raw.loc[usable, [*COORDS, "Energy Total"]].rename(columns={"Energy Total": ENERGY})
    frame["time_utc"] = ts[usable].array
    meta = {"url": url, "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "archive_rows": len(raw),
            "qualified_rows": len(frame), "first_utc": str(ts.min()), "last_utc": str(ts.max())}
    return month, frame, meta


def frames(months):
    with ThreadPoolExecutor(max_workers=4) as executor:
        return list(executor.map(download, months))


def combine(parts, end_day):
    result = pd.concat([frame for _, frame, _ in parts], ignore_index=True)
    result = result[result["time_utc"] < pd.Timestamp(end_day, tz=ZONE)]
    result = result.drop_duplicates(["time_utc", *COORDS, ENERGY]).sort_values("time_utc", kind="stable")
    return result.reset_index(drop=True)


def previous_share(high, total):
    return logit((np.asarray(high) + 0.5) / (np.asarray(total) + 1.0))


def mark_features(xyz, recent_share):
    center = np.array([11300.0, 5350.0, 1750.0])
    spans = np.array([1500.0, 1150.0, 350.0])
    yz = ((xyz - center) / spans)[:, [0, 2]]
    return np.column_stack([yz, np.broadcast_to(recent_share, len(yz))])


def timestamp_catalog(catalogue):
    return (common.time_index(catalogue), catalogue[COORDS].to_numpy(dtype=float), catalogue[ENERGY].to_numpy(dtype=float),
            catalogue["time_utc"].dt.tz_convert(ZONE).dt.tz_localize(None).dt.strftime("%Y-%m-%d").to_numpy())


def portion(ticks, day):
    date = pd.Timestamp(str(day))
    a, b = np.searchsorted(ticks, [common.utc_ns(date - pd.Timedelta(days=9)), common.utc_ns(date)])
    return slice(a, b), common.utc_ns(date)


def fit_marks(catalogue):
    ticks, xyz, energy, local_dates = timestamp_catalog(catalogue)
    features = []
    labels = []
    for date in common.date_sequence(SPEC["train"]):
        day = date.strftime("%Y-%m-%d")
        in_day = local_dates == day
        recent, _ = portion(ticks, day)
        share = previous_share((energy[recent] >= HIGH).sum(), len(energy[recent]))
        if in_day.any():
            features.append(mark_features(xyz[in_day], share))
            labels.append(energy[in_day] >= HIGH)
    label = np.concatenate(labels)
    model = LogisticRegression(C=0.1, max_iter=1000).fit(np.concatenate(features), label)
    return model, {"training_events": int(len(label)), "training_high_events": int(label.sum()),
                   "x_z_past_share_coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0])}


def conditional(field, model, shares):
    static = mark_features(CELL_FEATURES, 0) @ model.coef_[0] + model.intercept_[0]
    p_high = np.maximum(1e-4, expit(static + np.asarray(shares)[:, None] * model.coef_[0, 2]))
    weighted = field.reshape(len(shares), -1) * p_high
    return (weighted / weighted.sum(axis=1, keepdims=True)).reshape(field.shape).astype(np.float32)


def exact_fields(catalogue, dates, train_points, width, model):
    ticks, xyz, energy, _ = timestamp_catalog(catalogue)
    fitted = common.fields_from_parents(train_points, np.ones((1, len(train_points))), width)[0]
    fields = {name: [] for name in ("exact_ab", "exact_unweighted", "exact_cd", "exact_static", "exact_band", "exact_raw")}
    shares = []
    for day in dates:
        recent, end = portion(ticks, day)
        e = energy[recent]
        decay = np.exp(-(end - ticks[recent]) / (3 * DAY_NS))
        bands = np.searchsorted(SPEC["band_edges_j"], e, side="right")
        w = np.array([decay * (e < HIGH), decay, decay * (e >= HIGH),
                      decay * (1 + np.log1p(SLOT_ENERGY[bands] / HIGH)), decay * (1 + np.log1p(e / HIGH))])
        daily = common.fields_from_parents(xyz[recent], w, width)
        for name, pred in zip(("exact_ab", "exact_unweighted", "exact_cd", "exact_band", "exact_raw"), daily, strict=True):
            fields[name].append(pred)
        fields["exact_static"].append(fitted)
        shares.append(previous_share((e >= HIGH).sum(), len(e)))
    fields = {name: np.stack(value) for name, value in fields.items()}
    fields["exact_raw_dynamic"] = conditional(fields["exact_raw"], model, shares)
    return fields


def voxel_history(archive):
    with np.load(archive, allow_pickle=False) as file:
        history = file["history"]
        decayed = np.tensordot(history, np.exp(-np.arange(9, 0, -1) / 3), axes=(1, 0))
        n = history.sum(axis=(1, 3, 4, 5))
        return file["dates"].astype(str), file["cohort"].astype(str), decayed, previous_share(n[:, 2:].sum(1), n.sum(1))


def voxel_fields(history, shares, target_train, width, model):
    fields = grid.forecast(history, target_train, width)
    fields["grid_band_dynamic"] = conditional(fields["grid_band"], model, shares)
    return fields


def loss(p, target):
    return float(-(np.log(p) * target).sum(dtype=float) / target.sum())


def choose_width(make_fields, unweighted, target):
    losses = {w: loss(make_fields(w)[unweighted], target) for w in WIDTHS}
    return min(losses, key=losses.__getitem__), losses


def score_fields(predictions, targets, dates):
    rows = []
    budgets = np.floor(np.array([0.01, 0.025, 0.05]) * common.N_CELLS).astype(int)
    for method, fields in predictions.items():
        for date, field, target in zip(dates, fields, targets, strict=True):
            p, y = field.ravel(), target.ravel()
            order = np.argsort(-p, kind="stable")
            hits = [int(y[order[:limit]].sum()) for limit in budgets]
            rows.append({"date": str(date), "method": method, "n_events": int(y.sum()),
                         "nll": float((-np.log(p / common.VOL) * y).sum(dtype=float)),
                         "hit_1pct": hits[0], "hit_2p5pct": hits[1], "hit_5pct": hits[2]})
    return pd.DataFrame(rows)


def intervals(daily, baseline):
    counts = daily.pivot(index="date", columns="method", values="n_events").iloc[:, 0].to_numpy()
    dates = pd.to_datetime(daily["date"].unique())
    names = [("grid_band_dynamic", baseline), ("grid_band", "grid_unweighted"),
             ("grid_band_dynamic", "grid_band"), ("exact_raw_dynamic", "exact_unweighted"),
             ("exact_raw", "exact_unweighted"), ("exact_raw_dynamic", "exact_raw")]
    rows = []
    for label, groups in (("month", dates.strftime("%Y-%m")), ("14-day", (dates - dates[0]).days // 14),
                          ("7-day", (dates - dates[0]).days // 7)):
        _, code = np.unique(groups, return_inverse=True)
        blocks = np.bincount(code, weights=counts)
        pulls = np.random.default_rng(6306).integers(0, len(blocks), (5000, len(blocks)))
        denom = blocks[pulls].sum(axis=1)
        for candidate, ctrl in names:
            for metric in ("nll", "hit_1pct", "hit_2p5pct", "hit_5pct"):
                sums = daily.pivot(index="date", columns="method", values=metric)
                delta = (sums[candidate] - sums[ctrl]).to_numpy()
                score = np.bincount(code, weights=delta)
                lo, hi = np.quantile(score[pulls[denom > 0]].sum(1) / denom[denom > 0], [0.025, 0.975])
                rows.append({"candidate": candidate, "reference": ctrl, "metric": metric, "block": label,
                             "n_blocks": len(blocks), "positive_blocks": int((blocks > 0).sum()),
                             "events": counts.sum(), "delta_per_event": delta.sum() / counts.sum(), "lo95": lo, "hi95": hi})
    return pd.DataFrame(rows)


def main():
    development_months = SPEC["months"][:5]  # March UTC boundary is needed for February local.
    dev_parts = frames(development_months)
    dev = combine(dev_parts, SPEC["validation"][1])
    development = HERE / "development.npz"
    _, dev_target = common.export_counts(development, dev, [("train", SPEC["train"]), ("validation", SPEC["validation"])])
    dev_dates, cohort, dev_history, dev_share = voxel_history(development)
    is_train, is_val = cohort == "train", cohort == "validation"
    val_targets = dev_target[is_val]
    if val_targets.sum() < 10:
        raise ValueError(f"Locked development validation has only {val_targets.sum()} high events")
    model, mark_audit = fit_marks(dev)
    train_t = common.utc_ns(pd.Timestamp(SPEC["train"][0])), common.utc_ns(pd.Timestamp(SPEC["train"][1]))
    t, a, e, _ = timestamp_catalog(dev)
    train_xyz = a[(t >= train_t[0]) & (t < train_t[1]) & (e >= HIGH)]
    train_counts, val_dates = dev_target[is_train].sum(axis=0), dev_dates[is_val]
    validation_exact = lambda w: exact_fields(dev, val_dates, train_xyz, w, model)
    validation_grid = lambda w: voxel_fields(dev_history[is_val], dev_share[is_val], train_counts, w, model)
    exact_width, exact_losses = choose_width(validation_exact, "exact_unweighted", val_targets)
    grid_width, grid_losses = choose_width(validation_grid, "grid_unweighted", val_targets)
    validated = {**validation_exact(exact_width), **validation_grid(grid_width)}
    validation_nll = {k: loss(v, val_targets) for k, v in validated.items()}
    best_simple = min(("grid_recent_ab", "grid_unweighted", "grid_direct_cd", "grid_static"), key=validation_nll.__getitem__)
    selection = {"grid_width_m": grid_width, "exact_width_m": exact_width, "grid_validation_width_nll": grid_losses,
                 "exact_validation_width_nll": exact_losses, "validation_mass_nll": validation_nll, "marks": mark_audit,
                 "validation_selected_grid_simple": best_simple, "protocol_sha256": hashlib.sha256(LOCK.read_bytes()).hexdigest(),
                 "validation_high_events": int(val_targets.sum()), "train_high_events": int(train_counts.sum())}
    lock_path = HERE / "validated_selection.json"
    encoded = json.dumps(selection, indent=2, sort_keys=True) + "\n"
    if lock_path.exists() and lock_path.read_text(encoding="utf-8") != encoded:
        raise ValueError("Validation selection differs from the earlier lock")
    lock_path.write_text(encoded, encoding="utf-8")
    print(json.dumps(selection, ensure_ascii=False), flush=True)

    parts = dev_parts + frames(SPEC["months"][5:])
    catalogue = combine(parts, SPEC["test"][1])
    test_path = HERE / "test.npz"
    _, target = common.export_counts(test_path, catalogue, [("test", SPEC["test"])])
    dates, _, test_hist, test_share = voxel_history(test_path)
    positives = target.sum(axis=(1, 2, 3)) > 0
    n_test = int(target.sum())
    month_count = int(len(np.unique(dates[positives].astype("datetime64[M]"))))
    support = {"sources": {month: meta for month, _, meta in parts}, "eligible_catalogue_rows": len(catalogue),
               "test_high_events": n_test, "test_positive_days": int(positives.sum()), "test_positive_months": month_count,
               "test_qualified": bool(n_test >= 50 and month_count >= 3)}
    (HERE / "support.json").write_text(json.dumps(support, indent=2) + "\n", encoding="utf-8")
    if not support["test_qualified"]:
        print(f"External conditional replication ineligible under lock: {n_test} high, {month_count} positive months.", flush=True)
        return
    predictions = {**exact_fields(catalogue, dates, train_xyz, exact_width, model),
                   **voxel_fields(test_hist, test_share, train_counts, grid_width, model)}
    np.savez_compressed(HERE / "statistical_fields.npz", dates=np.r_[val_dates, dates],
                        **{k: np.concatenate([validated[k], value]).astype(np.float32) for k, value in predictions.items()})
    daily = score_fields(predictions, target, dates)
    daily.to_csv(HERE / "daily.csv", index=False)
    summarized = daily.groupby("method", sort=False).sum(numeric_only=True).reset_index()
    summarized["density_nll_per_event"] = summarized["nll"] / summarized["n_events"]
    summarized.to_csv(HERE / "summary.csv", index=False)
    intervals(daily, best_simple).to_csv(HERE / "paired.csv", index=False)
    print(summarized.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
