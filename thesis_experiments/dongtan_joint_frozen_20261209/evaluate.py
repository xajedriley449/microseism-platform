"""Evaluate frozen 6306 rates and region summaries without fitting either head."""

import argparse
import csv
from datetime import date, timedelta
import hashlib
import json
from math import expm1, isfinite, lgamma, log, log1p
from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
EPSILON = 1e-12
PERIODS = {
    "evaluation": (date(2023, 1, 1), date(2024, 1, 18)),
    "extension": (date(2024, 1, 19), date(2024, 4, 20)),
}
PERIOD_OBSERVATIONS = {"evaluation": 139, "extension": 10}
DESIGNS = ("fixed", "own")
BUDGETS = (1, 5)
SPACES = ("kde", "triview")
METHODS = ("poisson", "gamma")
ARMS = {"A": ("kde", "recent"), "B": ("triview", "recent"),
        "C": ("kde", "chronos"), "D": ("triview", "chronos")}
STRICT_ARMS = {"A_strict": ("kde", "recent_strict"), "B_strict": ("triview", "recent_strict")}
METRICS = ("binary_log_loss", "brier", "count_nll", "count_error")
MAIN_CONTRASTS = (
    ("B-A", "space_recent", {"B": 1, "A": -1}),
    ("D-C", "space_chronos", {"D": 1, "C": -1}),
    ("C-A", "time_kde", {"C": 1, "A": -1}),
    ("D-B", "time_triview", {"D": 1, "B": -1}),
    ("D-A", "joint", {"D": 1, "A": -1}),
    ("(D-C)-(B-A)", "interaction", {"D": 1, "C": -1, "B": -1, "A": 1}),
)
STRICT_CONTRASTS = (
    ("C-A_strict", "strict_time_kde", {"C": 1, "A_strict": -1}),
    ("D-B_strict", "strict_time_triview", {"D": 1, "B_strict": -1}),
)
REGION_FIELDS = {"date", "split", "region_design", "budget", "space", "mass", "hits",
                 "volume_fraction", "mask_sha256"}
RATE_FIELDS = {"date", "split", "head", "rate", "alpha", "beta", "observed", "asof"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_records(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        require(fields <= set(reader.fieldnames or ()), f"Missing columns in {path.name}: {fields - set(reader.fieldnames or ())}")
        records = list(reader)
    require(records, f"No data in {path.name}")
    return records


def parse_count(value):
    result = float(value)
    require(isfinite(result) and result >= 0 and result.is_integer(), f"Invalid event count: {value}")
    return int(result)


def continuous_days(start, end):
    return [start + timedelta(days=offset) for offset in range((end - start).days + 1)]


def prepare_inputs(region_rows, rate_rows, *, strict_calendar=True):
    known_heads = {"recent", "chronos", "recent_strict"}
    time = {}
    for row in rate_rows:
        split, head, day = row["split"], row["head"], date.fromisoformat(row["date"])
        require(split in (*PERIODS, "validation") and head in known_heads, f"Unexpected rate split/head: {split}/{head}")
        asof = date.fromisoformat(row["asof"])
        require(asof == day - timedelta(days=2), f"Invalid D-2 cutoff: {split}/{head}/{day}")
        rate, alpha, beta = (float(row[key]) for key in ("rate", "alpha", "beta"))
        valid = isfinite(rate) and rate >= 0 and all(isfinite(x) and x > 0 for x in (alpha, beta))
        require(valid, f"Invalid rate or Gamma parameter: {split}/{head}/{day}")
        key = split, day, head
        require(key not in time, f"Duplicate rate key: {key}")
        time[key] = dict(rate=rate, alpha=alpha, beta=beta, observed=parse_count(row["observed"]), asof=asof)

    space = {}
    for row in region_rows:
        split, day, design, model = row["split"], date.fromisoformat(row["date"]), row["region_design"], row["space"]
        budget = parse_count(row["budget"])
        require(split in PERIODS and design in DESIGNS and model in SPACES and budget in BUDGETS,
                f"Unexpected region key: {split}/{day}/{design}/{budget}/{model}")
        hits, mass, fraction = parse_count(row["hits"]), float(row["mass"]), float(row["volume_fraction"])
        require(isfinite(mass) and 0 <= mass <= 1, f"Invalid probability mass: {split}/{day}/{design}/{model}")
        require(isfinite(fraction) and 0 < fraction <= budget / 100 + 1e-12,
                f"Invalid physical volume fraction: {split}/{day}/{design}/{model}")
        mask = row["mask_sha256"].lower()
        require(re.fullmatch(r"[0-9a-f]{64}", mask), f"Invalid region digest: {split}/{day}/{design}/{model}")
        total_aliases = ("observed", "events", "observed_count", "total_count", "global_count", "domain_count")
        declared_counts = {parse_count(row[field]) for field in total_aliases if row.get(field) not in (None, "")}
        require(len(declared_counts) <= 1, f"Inconsistent spatial full-domain counts: {split}/{day}")
        if row.get("asof_date"):
            require(date.fromisoformat(row["asof_date"]) == day - timedelta(days=2),
                    f"Invalid spatial D-2 cutoff: {split}/{day}")
        key = split, day, design, budget, model
        require(key not in space, f"Duplicate spatial key: {key}")
        space[key] = dict(mass=mass, hits=hits, volume_fraction=fraction, mask_sha256=mask,
                          domain_observed=next(iter(declared_counts), None))

    has_strict = any(head == "recent_strict" and split in PERIODS for split, _, head in time)
    heads = ("recent", "chronos", "recent_strict") if has_strict else ("recent", "chronos")
    calendars = {}
    fixed_masks = {}
    for split, (start, end) in PERIODS.items():
        temporal_days = {day for phase, day, _ in time if phase == split}
        spatial_days = {day for phase, day, *_ in space if phase == split}
        require(temporal_days and temporal_days == spatial_days,
                f"Spatial and temporal calendars disagree in {split}")
        days = sorted(temporal_days)
        expected = continuous_days(start, end) if strict_calendar else continuous_days(days[0], days[-1])
        require(days == expected, f"Incomplete or out-of-scope calendar in {split}")
        calendars[split] = days
        for day in days:
            for head in heads:
                require((split, day, head) in time, f"Missing rate: {split}/{day}/{head}")
            observed = time[split, day, "recent"]["observed"]
            require(all(time[split, day, head]["observed"] == observed for head in heads),
                    f"Observation mismatch across heads: {split}/{day}")
            for design in DESIGNS:
                for model in SPACES:
                    for budget in BUDGETS:
                        key = split, day, design, budget, model
                        require(key in space, f"Missing region: {key}")
                        row = space[key]
                        require(row["hits"] <= observed and row["domain_observed"] in (None, observed),
                                f"Spatial observation disagrees with the time archive: {key}")
                    small = space[split, day, design, 1, model]
                    large = space[split, day, design, 5, model]
                    require(small["hits"] <= large["hits"] and small["mass"] <= large["mass"] + 1e-12,
                            f"Region outcomes are nonmonotonic across budgets: {split}/{day}/{design}/{model}")
            for budget in BUDGETS:
                kde = space[split, day, "fixed", budget, "kde"]
                tri = space[split, day, "fixed", budget, "triview"]
                same = (kde["mask_sha256"] == tri["mask_sha256"] and kde["hits"] == tri["hits"]
                        and abs(kde["volume_fraction"] - tri["volume_fraction"]) <= 1e-12)
                require(same, f"Fixed mask or observed labels disagree: {split}/{day}/{budget}")
                frozen = fixed_masks.setdefault(budget, (kde["mask_sha256"], kde["volume_fraction"]))
                require(kde["mask_sha256"] == frozen[0] and abs(kde["volume_fraction"] - frozen[1]) <= 1e-12,
                        f"Physical fixed mask changes across dates: {split}/{day}/{budget}")
        if strict_calendar:
            count = sum(time[split, day, "recent"]["observed"] for day in days)
            require(count == PERIOD_OBSERVATIONS[split], f"Frozen full-domain observed total disagrees in {split}")
    return space, time, calendars, heads


def score(raw_mean, alpha, beta, observed, method):
    present = observed > 0
    log_factorial = lgamma(observed + 1)
    if method == "poisson":
        predictive_mean = raw_mean
        probability = -expm1(-raw_mean)
        count_nll = raw_mean + log_factorial
        if present:
            count_nll -= observed * log(max(raw_mean, EPSILON))
    elif method == "gamma":
        exposure = log1p(raw_mean / beta)
        predictive_mean = raw_mean * alpha / beta
        probability = -expm1(-alpha * exposure)
        count_nll = alpha * exposure + log_factorial + lgamma(alpha) - lgamma(alpha + observed)
        if present:
            count_nll -= observed * log(max(raw_mean / (beta + raw_mean), EPSILON))
    else:
        raise ValueError(f"Unknown count distribution: {method}")
    clipped = min(max(probability, EPSILON), 1 - EPSILON)
    binary_log_loss = -log(clipped) if present else -log1p(-clipped)
    return dict(raw_mean=raw_mean, predictive_mean=predictive_mean, probability=probability, observed=observed,
                observed_any=int(present), binary_log_loss=binary_log_loss, brier=(probability - present) ** 2,
                count_nll=count_nll, count_error=predictive_mean - observed)


class BlockBootstrap:
    """Use common block draws across all arm differences for a split."""

    def __init__(self, days, draws, seed):
        self.groups = {}
        for name in ("14day", "month"):
            labels = [(day - days[0]).days // 14 if name == "14day" else (day.year, day.month) for day in days]
            _, inverse, sizes = np.unique(labels, axis=0, return_inverse=True, return_counts=True)
            sampled = np.random.default_rng(seed).integers(len(sizes), size=(draws, len(sizes)))
            self.groups[name] = inverse, sizes, sampled, sizes[sampled].sum(axis=1)

    def interval(self, values, *, totals=False):
        intervals = {}
        for name, (inverse, sizes, sampled, sample_sizes) in self.groups.items():
            block_sums = np.bincount(inverse, weights=values, minlength=len(sizes))
            resampled = block_sums[sampled].sum(axis=1) / sample_sizes
            if totals:
                resampled *= len(values)
            low, high = np.quantile(resampled, (0.025, 0.975))
            intervals.update({f"lo_{name}": float(low), f"hi_{name}": float(high), f"blocks_{name}": len(sizes)})
        return intervals


def paired_scores(days, daily, contrasts, bootstrap, group, metrics):
    paired = []
    for label, effect, coefficients in contrasts:
        if group.get("region_design") == "own" and effect == "interaction":
            scope = "compare_time_effects_across_selected_regions"
        elif group.get("region_design") == "own" and effect in ("space_recent", "space_chronos", "joint"):
            scope = "region_selection_and_probability"
        else:
            scope = "common_observed_outcome"
        for metric in metrics:
            delta = np.zeros(len(days))
            for arm, coefficient in coefficients.items():
                rows = daily[arm]
                require([row["date"] for row in rows] == days, f"Unpaired daily rows in {group}/{arm}")
                delta += coefficient * np.array([row[metric] for row in rows])
            totals = metric == "count_error"
            estimate = delta.sum() if totals else delta.mean()
            paired.append({**group, "contrast": label, "effect": effect, "comparison_scope": scope,
                           "metric": "cumulative_bias" if totals else metric,
                           "days": len(days), "delta": float(estimate), **bootstrap.interval(delta, totals=totals)})
    return paired


def summarize(rows, group, bootstrap, metrics):
    days = len(rows)
    observed = sum(row["observed"] for row in rows)
    summary = {**group, "days": days, "observed_events": observed,
               "observed_positive_days": sum(row["observed_any"] for row in rows),
               "raw_expected_events": sum(row["raw_mean"] for row in rows),
               "predicted_events": sum(row["predictive_mean"] for row in rows),
               "sum_probability": sum(row["probability"] for row in rows)}
    for metric in metrics:
        values = np.array([row[metric] for row in rows])
        totals = metric == "count_error"
        name = "cumulative_bias" if totals else metric
        summary[name] = float(values.sum() if totals else values.mean())
        for label, value in bootstrap.interval(values, totals=totals).items():
            summary[f"{name}_{label}"] = value
    return summary


def region_overlap(records, split, days, design, budget):
    kde = [records[split, day, design, budget, "kde"] for day in days]
    tri = [records[split, day, design, budget, "triview"] for day in days]
    hk = np.array([row["hits"] for row in kde])
    ht = np.array([row["hits"] for row in tri])
    yk, yt = hk > 0, ht > 0
    same = sum(k["mask_sha256"] == t["mask_sha256"] for k, t in zip(kde, tri, strict=True))
    return dict(split=split, region_design=design, budget=budget, days=len(days), same_mask_days=same,
                different_mask_days=len(days) - same, both_positive=int(np.sum(yk & yt)),
                both_zero=int(np.sum(~yk & ~yt)), kde_only_positive=int(np.sum(yk & ~yt)),
                triview_only_positive=int(np.sum(~yk & yt)), binary_disagreement_days=int(np.sum(yk != yt)),
                count_disagreement_days=int(np.sum(hk != ht)), kde_hit_events=int(hk.sum()),
                triview_hit_events=int(ht.sum()))


def evaluate(spatial_rows, time_rows, *, draws=5000, seed=6306, strict_calendar=True):
    require(draws >= 1, "Bootstrap draws must be positive")
    space, time, calendars, heads = prepare_inputs(spatial_rows, time_rows, strict_calendar=strict_calendar)
    arms = {**ARMS, **STRICT_ARMS} if "recent_strict" in heads else ARMS
    contrasts = MAIN_CONTRASTS + STRICT_CONTRASTS if "recent_strict" in heads else MAIN_CONTRASTS
    count_contrasts = [("chronos-recent", "time", {"chronos": 1, "recent": -1})]
    if "recent_strict" in heads:
        count_contrasts.append(("chronos-recent_strict", "strict_time", {"chronos": 1, "recent_strict": -1}))
    count_metrics = ("count_nll", "count_error")
    output = {k: [] for k in ("daily", "summary", "paired_ci", "label_overlap", "count_daily", "count_summary", "count_paired_ci")}
    for split, days in calendars.items():
        bootstrap = BlockBootstrap(days, draws, seed)
        domain_observed = sum(time[split, day, "recent"]["observed"] for day in days)
        for method in METHODS:
            count_group = dict(split=split, method=method)
            count_daily = {}
            for head in heads:
                rows = []
                for day in days:
                    rate = time[split, day, head]
                    metrics = score(rate["rate"], rate["alpha"], rate["beta"], rate["observed"], method)
                    rows.append({**count_group, "head": head, "date": day, "asof": rate["asof"],
                                 "mu": rate["rate"], "alpha": rate["alpha"], "beta": rate["beta"], **metrics})
                count_daily[head] = rows
                output["count_daily"].extend(rows)
                output["count_summary"].append(summarize(rows, {**count_group, "head": head}, bootstrap, count_metrics))
            output["count_paired_ci"].extend(paired_scores(days, count_daily, count_contrasts, bootstrap, count_group, count_metrics))

        for design in DESIGNS:
            for budget in BUDGETS:
                output["label_overlap"].append(region_overlap(space, split, days, design, budget))
                for method in METHODS:
                    group = dict(split=split, region_design=design, budget=budget, method=method)
                    daily = {}
                    for arm, (model, head) in arms.items():
                        tags = dict(arm=arm, space=model, head=head)
                        rows = []
                        for day in days:
                            reg, rate = space[split, day, design, budget, model], time[split, day, head]
                            metrics = score(rate["rate"] * reg["mass"], rate["alpha"], rate["beta"], reg["hits"], method)
                            rows.append({**group, **tags, "date": day, "asof": rate["asof"],
                                         "mu": rate["rate"], "alpha": rate["alpha"], "beta": rate["beta"],
                                         "domain_observed": rate["observed"], "mass": reg["mass"],
                                         "volume_fraction": reg["volume_fraction"], "mask_sha256": reg["mask_sha256"], **metrics})
                        daily[arm] = rows
                        output["daily"].extend(rows)
                        summary = summarize(rows, {**group, **tags}, bootstrap, METRICS)
                        summary["domain_observed_events"] = domain_observed
                        summary["hit_event_fraction"] = summary["observed_events"] / domain_observed if domain_observed else None
                        summary["mean_actual_volume_fraction"] = sum(row["volume_fraction"] for row in rows) / len(days)
                        output["summary"].append(summary)
                    output["paired_ci"].extend(paired_scores(days, daily, contrasts, bootstrap, group, METRICS))
    return output


def write_results(out, results, protocol):
    out.mkdir(parents=True, exist_ok=True)
    for label, rows in results.items():
        with (out / f"{label}.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spatial", type=Path, default=HERE / "results/spatial/regions.csv")
    parser.add_argument("--temporal", type=Path, default=HERE / "results/temporal/rates.csv")
    parser.add_argument("--out", type=Path, default=HERE / "results/evaluation")
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=6306)
    args = parser.parse_args()
    inputs = (args.spatial, args.temporal)
    results = evaluate(read_records(args.spatial, REGION_FIELDS), read_records(args.temporal, RATE_FIELDS),
                       draws=args.draws, seed=args.seed)
    protocol = {
        "arms": ARMS,
        "strict_sensitivity_arms": STRICT_ARMS if any(row["head"] == "recent_strict" for row in results["daily"]) else {},
        "periods": {split: [start.isoformat(), end.isoformat()] for split, (start, end) in PERIODS.items()},
        "draws": args.draws,
        "seed": args.seed,
        "log_epsilon": EPSILON,
        "intervals": "95% percentile paired bootstrap within each split; non-overlapping 14-day blocks from first day and calendar-month blocks; reweight by sampled day count; cumulative bias uses the original split day count",
        "count_bias_sign": "forecast predictive mean minus observed count",
        "gamma": "rate parameterization; E[N]=raw_mean*alpha/beta; P(N>=1)=1-(1+raw_mean/beta)^(-alpha); use each head's archived alpha and beta",
        "own_region_interpretation": "cross-space contrasts combine region selection and probability and may compare different outcomes; time contrasts within a space fix the masks and labels",
        "inputs_sha256": dict(zip(("spatial", "temporal"), (hashlib.sha256(item.read_bytes()).hexdigest() for item in inputs), strict=True)),
        "local_daily_files": ["daily.csv", "count_daily.csv"],
    }
    write_results(args.out, results, protocol)
    print(f"Wrote {len(results['daily'])} regional and {len(results['count_daily'])} full-domain daily rows")


if __name__ == "__main__":
    main()
