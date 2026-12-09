"""Independently check local calendars, fixed labels and aggregate scoring."""

from collections import defaultdict
import csv
from datetime import date, timedelta
from hashlib import file_digest
from itertools import product
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
PERIODS = {
    "validation": (date(2022, 1, 1), 365, None, None),
    "evaluation": (date(2023, 1, 1), 383, 139, 276),
    "extension": (date(2024, 1, 19), 93, 10, 85),
}
ARMS = {"A": ("kde", "recent"), "B": ("triview", "recent"),
        "C": ("kde", "chronos"), "D": ("triview", "chronos")}
SCORES = ("brier", "binary_log_loss", "count_nll", "cumulative_bias")


def table(path, *keys):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(row[key] for key in keys): row for row in rows}
    if len(rows) != len(result):
        raise ValueError(f"Duplicate keys in {path.name}")
    return result


def check_close(value, expected):
    if not math.isclose(float(value), expected, abs_tol=1e-12, rel_tol=1e-10):
        raise ValueError(f"Aggregate replay mismatch: {value} != {expected}")


def loss(mu, rate, count, method):
    if method == "poisson":
        mean = mu
        chance = -math.expm1(-mu)
        log_pmf = -mu - math.lgamma(count + 1)
        if count:
            log_pmf += count * math.log(mu)
    else:
        alpha, beta = float(rate["alpha"]), float(rate["beta"])
        mean = mu * alpha / beta
        odds = mu / beta
        chance = -math.expm1(-alpha * math.log1p(odds))
        shape_gain = math.fsum(math.log(alpha + i) for i in range(count))
        log_pmf = shape_gain - math.lgamma(count + 1) - (alpha + count) * math.log1p(odds)
        if count:
            log_pmf += count * math.log(odds)
    observed = int(count > 0)
    observed_chance = chance if observed else 1 - chance
    return (count, mean, (chance - observed) ** 2, -math.log(observed_chance), -log_pmf, mean - count)


def hashes_match(spatial_dir, temporal_dir):
    manifest = json.loads((spatial_dir / "manifest.json").read_text(encoding="utf-8"))
    receipt = json.loads((temporal_dir / "verification.json").read_text(encoding="utf-8"))
    sources = dict(manifest["sources"])
    for name, digest in receipt["source_sha256"].items():
        if name in sources and sources[name] != digest:
            raise ValueError(f"Spatial and temporal input hashes differ: {name}")
        sources[name] = digest
    for name, digest in sources.items():
        with (HERE.parent / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Frozen input changed: {name}")
    for name, digest in receipt["output_sha256"].items():
        with (temporal_dir / name).open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Time verification output changed: {name}")
    return len(sources)


def verify():
    spatial = HERE / "results/spatial"
    temporal = HERE / "results/temporal"
    evaluation = HERE / "results/evaluation"
    rates = table(temporal / "rates.csv", "split", "date", "head")
    regions = table(spatial / "regions.csv", "split", "date", "region_design", "budget", "space")
    summaries = table(evaluation / "summary.csv", "split", "region_design", "budget", "method", "arm")
    count_summaries = table(evaluation / "count_summary.csv", "split", "method", "head")
    paired = table(evaluation / "paired_ci.csv", "split", "region_design", "budget", "method", "contrast", "metric")
    fixed = defaultdict(set)
    totals = defaultdict(list)
    domain_totals = defaultdict(list)
    for phase, (start, days, events, zero_days) in PERIODS.items():
        daily_counts = []
        for offset in range(days):
            day = start + timedelta(days=offset)
            key = phase, day.isoformat()
            daily = {head: rates[key + (head,)] for head in ("recent", "chronos")}
            expected_cutoff = (day - timedelta(days=2)).isoformat()
            if any(r["asof"] != expected_cutoff for r in daily.values()):
                raise ValueError(f"Unexpected cutoff on {day}")
            if daily["recent"]["observed"] != daily["chronos"]["observed"]:
                raise ValueError(f"Observation mismatch on {day}")
            observed = int(daily["recent"]["observed"])
            daily_counts.append(observed)
            if phase == "validation":
                continue
            for method, (head, r) in product(("poisson", "gamma"), daily.items()):
                domain_totals[phase, method, head].append(loss(float(r["rate"]), r, observed, method))
            for design, budget, method, (arm, (space, head)) in product(
                ("fixed", "own"), ("1", "5"), ("poisson", "gamma"), ARMS.items()
            ):
                r = daily[head]
                region = regions[key + (design, budget, space)]
                hits = int(region["hits"])
                mass, volume = float(region["mass"]), float(region["volume_fraction"])
                if not (0 <= hits <= observed and 0 <= mass <= 1 and 0 < volume <= float(budget) / 100):
                    raise ValueError(f"Invalid regional observation or geometry on {day}")
                if design == "fixed":
                    fixed[budget].add((region["mask_sha256"], volume))
                    if hits != int(regions[key + (design, budget, "kde")]["hits"]):
                        raise ValueError(f"Fixed-mask targets disagree on {day}")
                totals[phase, design, budget, method, arm].append(loss(mass * float(r["rate"]), r, hits, method))
        if phase != "validation" and (sum(daily_counts), daily_counts.count(0)) != (events, zero_days):
            raise ValueError(f"Unexpected full-domain observation totals in {phase}")

    if len(rates) != 1682 or len(regions) != 3808 or any(len(values) != 1 for values in fixed.values()):
        raise ValueError("Unexpected calendar, regional row count or fixed mask")
    for source, aggregate in ((totals, summaries), (domain_totals, count_summaries)):
        if source.keys() != aggregate.keys():
            raise ValueError("Aggregate keys differ from reconstructed predictions")
        for key, predictions in source.items():
            summary = aggregate[key]
            for name, values in zip(("observed_events", "predicted_events", *SCORES), zip(*predictions, strict=True), strict=True):
                if name in summary:
                    total = math.fsum(values)
                    check_close(summary[name], total / len(predictions) if name in SCORES[:3] else total)
    if len(paired) != 384:
        raise ValueError("Incomplete paired interval table")
    for (*key, contrast, metric), row in paired.items():
        score = {arm: float(summaries[(*key, arm)][metric]) for arm in ARMS}
        if contrast == "(D-C)-(B-A)":
            expected = (score["D"] - score["C"]) - (score["B"] - score["A"])
        else:
            first, second = contrast.split("-")
            expected = score[first] - score[second]
        check_close(row["delta"], expected)
        for scheme in ("14day", "month"):
            if not float(row[f"lo_{scheme}"]) <= float(row[f"hi_{scheme}"]):
                raise ValueError(f"Invalid interval for {contrast}, {metric}")
    print(f"Verified 841 paired dates, 3808 region rows, 64 regional summaries, eight domain summaries, "
          f"384 paired contrasts and {hashes_match(spatial, temporal)} frozen input hashes.")


if __name__ == "__main__":
    verify()
