"""Evaluate paired route forecasts without altering dates, observations, or score terms."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = ("observed", "mu", "count", "space", "correction", "joint")
SCORES = ("joint_nll", "count_nll", "spatial_mass_nll", "brier_any", "brier_multi")


def read_forecast(config, manifest):
    path = (manifest.parent / config["csv"]).resolve(strict=True)
    columns = config["columns"]
    forecast = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if any(row[key] != value for key, value in config.get("where", {}).items()):
                continue
            date = row["date"]
            if date in forecast:
                raise ValueError(f"Duplicate date {date} in {path}")
            values = np.array([float(row[columns[key]]) for key in NAMES])
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite score in {path} on {date}")
            n, mu, count, space, correction, joint = values
            if n != int(n) or n < 0 or mu <= 0 or not np.isclose(count + space + correction, joint, atol=1e-8, rtol=0):
                raise ValueError(f"Invalid joint score decomposition in {path} on {date}")
            if n == 0 and (abs(space) > 1e-8 or abs(correction) > 1e-8):
                raise ValueError(f"Spatial score on zero-event date {date}")
            forecast[date] = values
    if not forecast:
        raise ValueError(f"No dates selected from {path}")
    return forecast, {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def point_scores(rows):
    obs, mu, count, space, _, joint = rows.T
    p0 = np.exp(-mu)
    brier_any = (1 - p0 - (obs > 0)) ** 2
    brier_multi = (1 - p0 * (1 + mu) - (obs >= 2)) ** 2
    return np.stack((joint, count, space, brier_any, brier_multi), axis=1)


def blocked(dates, difference):
    numeric_days = dates.astype("datetime64[D]").astype(int)
    blocks = {"calendar_month": dates.astype("datetime64[M]"),
              "14_day": (numeric_days - numeric_days[0]) // 14,
              "7_day": (numeric_days - numeric_days[0]) // 7}
    for kind, keys in blocks.items():
        _, ids = np.unique(keys, return_inverse=True)
        size = np.bincount(ids)
        lo, hi = [None] * difference.shape[1], [None] * difference.shape[1]
        if len(size) >= 2:
            sums = np.stack([np.bincount(ids, weights=score) for score in difference.T], axis=1)
            draw = np.random.default_rng(42).integers(0, len(size), (10000, len(size)))
            sample = sums[draw].sum(axis=1) / size[draw].sum(axis=1)[:, None]
            lo, hi = np.quantile(sample, (0.025, 0.975), axis=0)
        yield kind, len(size), lo, hi


def compare(case, name, candidate, reference):
    if candidate.keys() != reference.keys() or len(reference) != case["days"]:
        raise ValueError(f"Date sets or declared cohort size differ: {case['cohort']} / {name}")
    dates = np.array(sorted(reference))
    a = np.stack([candidate[day] for day in dates])
    b = np.stack([reference[day] for day in dates])
    n = a[:, 0]
    if not np.array_equal(n, b[:, 0]) or int(n.sum()) != case["events"]:
        raise ValueError(f"Observed counts differ: {case['cohort']} / {name}")
    if not np.allclose(a[:, 4], b[:, 4], atol=1e-9, rtol=0):
        raise ValueError(f"Observed voxel factorial correction differs: {case['cohort']} / {name}")

    left, right = point_scores(a), point_scores(b)
    difference = left - right
    paired = []
    for kind, block_count, lower, upper in blocked(dates, difference):
        for i, score in enumerate(SCORES):
            paired.append({"site": case["site"], "cohort": case["cohort"], "reference": name,
                           "days": len(dates), "events": int(n.sum()), "metric": score,
                           "candidate": float(left[:, i].mean()), "reference_value": float(right[:, i].mean()),
                           "delta": float(difference[:, i].mean()), "block": kind, "n_blocks": block_count,
                           "lo95": lower[i], "hi95": upper[i]})
    coverage = {"site": case["site"], "cohort": case["cohort"], "reference": name,
                "days": len(dates), "events": int(n.sum()), "positive_days": int(np.count_nonzero(n)),
                "first_day": str(dates[0]), "last_day": str(dates[-1]),
                "candidate_sum_mu": float(a[:, 1].sum()), "reference_sum_mu": float(b[:, 1].sum())}
    return paired, coverage


def run(manifest):
    specification = json.loads(manifest.read_text(encoding="utf-8"))
    combined = []
    audit = []
    for case in specification["cases"]:
        candidate, candidate_source = read_forecast(case["candidate"], manifest)
        for ref in case["references"]:
            reference, reference_source = read_forecast(ref, manifest)
            scores, scope = compare(case, ref["name"], candidate, reference)
            combined.extend(scores)
            audit.append({**scope, "candidate_source": candidate_source, "reference_source": reference_source})
    with (HERE / "paired_daily_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    record = {"evidence_lock_sha256": hashlib.sha256((HERE / "evidence_lock.json").read_bytes()).hexdigest(),
              "score_sources_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(), "paired_coverage": audit}
    (HERE / "pair_audit.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(audit)} same-date forecast pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    run(parser.parse_args().manifest.resolve(strict=True))
