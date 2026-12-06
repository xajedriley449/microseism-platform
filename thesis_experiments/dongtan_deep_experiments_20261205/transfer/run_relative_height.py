"""Test whether a history-relative high-energy height pattern transfers between faces."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

from run_rolling_transfer import ROOT, _paired_14day_interval, _write, _sha


ORDER = (6304, 6305, 6303, 6306)
THRESHOLDS = {"C+D": 10_000, "D": 100_000}
WEIGHTS = (0.0, 0.25, 0.5, 1.0)
CUTS = np.linspace(0, 1, 6)
Z_BINS = np.arange(-1100.0, 405.0, 5.0)
HISTORY = ROOT / "dongtan_followup_20261204/transfer/results/historical_catalogue_audit.csv"
CACHE = ROOT / "dongtan_multilevel_coupling_20261205/coupling/results_convgru"
PROJECT = ROOT / "chazhi_6306_new6"


def read_data():
    historical = pd.read_csv(HISTORY, parse_dates=["day"])
    main = pd.read_csv(PROJECT / "data/source/events_local.csv")
    ext = pd.read_csv(PROJECT / "results/6306_frozen_temporal_extension_v1/extension_events_local.csv")
    current = pd.concat([main, ext], ignore_index=True).assign(face=6306)
    current["day"] = pd.to_datetime(current["timestamp"].str[:10])
    return {face: historical.loc[historical["in_map"] & historical["face"].eq(face)].copy()
            if face != 6306 else current.loc[current["in_study_domain"]].copy() for face in ORDER}


def histogram(events, day, threshold):
    age = (day - events["day"]).dt.days
    chosen = age.between(2, 120) & events["energy_j"].between(100, threshold, inclusive="left")
    if int(chosen.sum()) < 30:
        return None
    assert events.loc[chosen, "day"].max() <= day - pd.Timedelta(days=2)
    weights = np.exp(-(age[chosen] - 2) / 60.0)
    weighted = np.histogram(events.loc[chosen, "z_m"], bins=Z_BINS, weights=weights)[0]
    smooth = gaussian_filter1d(weighted, sigma=3, mode="constant")
    return 0.99 * smooth / smooth.sum() + 0.01 / len(smooth)


def factors(density, log_ratio, z_edges):
    reference = (np.cumsum(density) - density / 2)
    height = (z_edges[:-1] + z_edges[1:]) / 2
    cdf = np.interp(height, (Z_BINS[:-1] + Z_BINS[1:]) / 2, reference, left=0, right=1)
    index = np.searchsorted(CUTS[1:-1], cdf)
    return np.asarray(log_ratio)[index]


def daily_targets(site, threshold):
    selected = site.loc[site["energy_j"].ge(threshold)]
    for day, events in selected.groupby("day"):
        p = histogram(site, day, threshold=10_000)
        cells = np.searchsorted(Z_BINS, events["z_m"], side="right") - 1
        assert (0 <= cells).all() and (cells < len(Z_BINS) - 1).all()
        if p is not None:
            yield events, p, cells


def fit(donors, data, threshold):
    fits = []
    for face in donors:
        observed = np.zeros(len(CUTS) - 1)
        for _, p, cells in daily_targets(data[face], threshold):
            quantile_mid = np.cumsum(p) - p / 2
            observed += np.bincount(np.searchsorted(CUTS[1:-1], quantile_mid[cells]), minlength=len(observed))
        assert observed.sum() > 0
        fits.append((observed + 4) / (observed.sum() + 4 * len(observed)))
    return np.log(np.mean(fits, axis=0) / np.diff(CUTS))


def score_1d(data, face, donors, threshold, fitted, weights):
    rows = []
    for target, p, cell in daily_targets(data[face], threshold):
        adjustment = factors(p, fitted, Z_BINS)
        for weight in weights:
            pp = p * np.exp(weight * adjustment)
            pp /= pp.sum()
            rows.append(target[["event_id", "day", "z_m", "energy_j"]].assign(face=face, donors=",".join(map(str, donors)),
                weight=weight, baseline_nll=-np.log(p[cell] / 5), adjusted_nll=-np.log(pp[cell] / 5)))
    return pd.concat(rows, ignore_index=True)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    data = read_data()
    hist_scores, stored = [], {}
    with np.load(CACHE / "axes.npz") as source:
        z_edges = source["z_edges"]
    daily = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    probabilities = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    d6306 = data[6306]
    for label, threshold in THRESHOLDS.items():
        internal = []
        for i, face in enumerate(ORDER[1:-1], 1):
            donors = ORDER[:i]
            conditional = fit(donors, data, threshold)
            internal.append(score_1d(data, face, donors, threshold, conditional, WEIGHTS).assign(threshold=label))
        tune = pd.concat(internal, ignore_index=True)
        selected = tune.groupby(["face", "weight"])["adjusted_nll"].mean().groupby("weight").mean().sort_index().idxmin()
        donor_ratio = fit(ORDER[:-1], data, threshold)
        stored[label] = {"weight":float(selected), "donor_log_ratio":donor_ratio.tolist(), "internal": [6305, 6303]}
        hist_scores.extend(internal)
    _write(out / "frozen.json", stored)
    pd.concat(hist_scores, ignore_index=True).to_csv(out / "internal_1d_scores.csv", index=False, encoding="utf-8-sig")
    rows = []
    for day, p in zip(daily, probabilities, strict=True):
        date = pd.Timestamp(day["date"])
        q = p.astype(np.float64)
        recent = histogram(d6306, date, threshold=10_000)
        for label, spec in stored.items():
            if recent is None:
                correction = np.zeros(len(z_edges) - 1)
            else:
                correction = factors(recent, spec["donor_log_ratio"], z_edges)
            for weight, mode in ((spec["weight"], "selected"), (0.5, "fixed_diagnostic")):
                proposed = q * np.exp(weight * correction[:, None, None])
                xy = q.sum(axis=0)
                proposed *= (xy / np.maximum(proposed.sum(axis=0), 1e-300))[None]
                np.testing.assert_allclose(proposed.sum(axis=0), xy, rtol=0, atol=1e-13)
                for event in day["events"]:
                    if label == "D" and event["band"] != 3:
                        continue
                    z, y, x = event["cell"]
                    nll = -np.log(q[z,y,x] / xy[y,x] / np.diff(z_edges)[z])
                    new_nll = -np.log(proposed[z,y,x] / xy[y,x] / np.diff(z_edges)[z])
                    rows.append({"event_id":event["event_id"], "day":date, "split":day["split"], "threshold":label,
                                 "mode":mode, "weight":weight, "reference":nll, "candidate":new_nll,
                                 "supported":recent is not None})
    scores = pd.DataFrame(rows)
    totals = []
    for (split, threshold, mode), group in scores.groupby(["split", "threshold", "mode"]):
        group = group.reset_index(drop=True)
        delta = group["candidate"] - group["reference"]
        interval = _paired_14day_interval(group, group["day"].min(), delta)
        totals.append({"split":split,"threshold":threshold,"mode":mode,"events":len(group),
                       "supported":int(group["supported"].sum()),"weight":group["weight"].iloc[0],
                       "reference_cond_z_nll":group["reference"].mean(),"candidate_cond_z_nll":group["candidate"].mean(),
                       "delta":delta.mean(),"ci_low":interval[0] if interval else np.nan,"ci_high":interval[1] if interval else np.nan})
    scores.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    result = pd.DataFrame(totals)
    result.to_csv(out / "summary.csv", index=False)
    _write(out / "checked_outputs.json", {f.name:_sha(f) for f in out.iterdir() if f.is_file()})
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
