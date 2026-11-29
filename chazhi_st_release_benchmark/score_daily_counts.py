"""Compare daily event-count forecasts on exactly matched observations."""

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from statistics import mean


SCORES = ("log_score", "brier_ge1", "brier_ge2", "rps_capped")


def json_array(raw):
    values = json.loads(raw)
    if not isinstance(values, list) or not values:
        raise ValueError("forecast distribution must be a nonempty JSON array")
    return values


def forecast_scores(row, observed, cap, mean_as_poisson):
    """Return the forecast family, lower-tail masses, and optional log loss."""
    pmf = row.get("count_pmf", "").strip()
    samples = row.get("count_samples", "").strip()
    if pmf and samples:
        raise ValueError("supply either count_pmf or count_samples")
    if pmf:
        masses = json_array(pmf)
        if any(type(p) not in (int, float) or not 0 <= p <= 1 for p in masses):
            raise ValueError("probabilities must be finite numbers between 0 and 1")
        if not math.isclose(math.fsum(masses), 1, rel_tol=0, abs_tol=1e-9):
            raise ValueError("complete count_pmf must sum to 1")
        mass = masses[observed] if observed < len(masses) else 0
        return "pmf", (masses + [0] * cap)[:cap], -math.log(mass) if mass else math.inf

    if samples:
        draws = json_array(samples)
        if any(type(n) is not int or n < 0 for n in draws):
            raise ValueError("count_samples must contain nonnegative integers")
        frequencies = Counter(draws)
        # Retain draws above the cap in the denominator. They have zero mass
        # at each evaluated threshold.
        return "samples", [frequencies[n] / len(draws) for n in range(cap)], None

    if not mean_as_poisson:
        raise ValueError("a mean alone requires explicit --mean-as-poisson")
    mu = float(row.get("mu_cd", ""))
    if not math.isfinite(mu) or mu < 0:
        raise ValueError("mu_cd must be finite and nonnegative")
    if mu == 0:
        return "poisson", [1] + [0] * (cap - 1), math.inf if observed else 0.0
    log_mu = math.log(mu)
    masses = [math.exp(n * log_mu - mu - math.lgamma(n + 1)) for n in range(cap)]
    loss = mu - observed * log_mu + math.lgamma(observed + 1)
    return "poisson", masses, loss


def score_row(row, cap, mean_as_poisson):
    site = row["site"].strip()
    method = row["method"].strip()
    target_day = row["date"].strip()
    observed = int(row["n_cd"])
    if not site or not method or date.fromisoformat(target_day).isoformat() != target_day:
        raise ValueError("require nonempty site and method, and date YYYY-MM-DD")
    if observed < 0:
        raise ValueError("n_cd must be a nonnegative integer")

    family, masses, log_score = forecast_scores(row, observed, cap, mean_as_poisson)
    cdf = []
    cumulative = 0.0
    for mass in masses:
        cumulative += mass
        cdf.append(min(1.0, cumulative))
    p_ge1 = 1.0 - cdf[0]
    p_ge2 = 1.0 - cdf[1]

    return {
        "site": site,
        "date": target_day,
        "method": method,
        "n_cd": observed,
        "family": family,
        "p_ge1": p_ge1,
        "p_ge2": p_ge2,
        "log_score": log_score,
        "brier_ge1": (p_ge1 - (observed >= 1)) ** 2,
        "brier_ge2": (p_ge2 - (observed >= 2)) ** 2,
        "rps_capped": math.fsum(
            (probability - (observed <= threshold)) ** 2
            for threshold, probability in enumerate(cdf)
        ),
    }


def read_scores(args):
    by_site = defaultdict(lambda: defaultdict(dict))
    for path in args.input:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            required = {"site", "date", "method", "n_cd"}
            required.update(field for field in ("cohort", "split") if getattr(args, field))
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"{path} lacks columns {sorted(required - set(reader.fieldnames or ()))}")
            for row in reader:
                if args.site and row["site"] not in args.site:
                    continue
                if args.cohort and row["cohort"] != args.cohort:
                    continue
                if args.split and row["split"] != args.split:
                    continue
                if args.method and row["method"] not in args.method:
                    continue
                try:
                    scored = score_row(row, args.rps_cap, args.mean_as_poisson)
                    dates = by_site[scored["site"]][scored["method"]]
                    if scored["date"] in dates:
                        raise ValueError("duplicate site/method/date. Select one cohort and split.")
                    dates[scored["date"]] = scored
                except (AttributeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{path}, line {reader.line_num} – {exc}") from exc
    if not by_site:
        raise ValueError("no predictions matched the requested filters")
    if args.site and set(args.site) != set(by_site):
        raise ValueError(f"selected sites absent from input: {sorted(set(args.site) - set(by_site))}")
    return by_site


def paired_summary(by_site, args):
    for site, methods in sorted(by_site.items()):
        required = set(args.method or ()) | {args.reference}
        if not required.issubset(methods):
            raise ValueError(f"{site}: missing methods {sorted(required - methods.keys())}")
        reference = methods[args.reference]
        for name, rows in sorted(methods.items()):
            if rows.keys() != reference.keys():
                missing = sorted(reference.keys() - rows.keys())[:3]
                extra = sorted(rows.keys() - reference.keys())[:3]
                raise ValueError(f"{site}/{name}: dates differ from {args.reference}. "
                                 f"Missing examples {missing}. Extra examples {extra}.")
            if any(row["n_cd"] != reference[day]["n_cd"] for day, row in rows.items()):
                raise ValueError(f"{site}/{name}: observed counts differ from {args.reference}")
            families = {row["family"] for row in rows.values()}
            if len(families) != 1:
                raise ValueError(f"{site}/{name}: mixed forecast families over the cohort")
            summary = {
                "site": site,
                "method": name,
                "family": families.pop(),
                "reference": args.reference,
                "days": len(rows),
                "days_ge1": sum(row["n_cd"] >= 1 for row in rows.values()),
                "days_ge2": sum(row["n_cd"] >= 2 for row in rows.values()),
                "rps_cap": args.rps_cap,
            }
            for metric in SCORES:
                values = [row[metric] for row in rows.values()]
                paired = [reference[day][metric] for day in rows]
                summary[metric] = None if any(v is None for v in values) else mean(values)
                delta = None
                if all(v is not None for v in values + paired):
                    left, right = mean(values), mean(paired)
                    if left != math.inf or right != math.inf:
                        delta = left - right
                summary[f"delta_{metric}"] = delta
            yield summary


def write_rows(rows, stream):
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="+", type=Path)
    parser.add_argument("--site", action="append")
    parser.add_argument("--cohort")
    parser.add_argument("--split")
    parser.add_argument("--method", action="append", help="select arms, including the reference")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--mean-as-poisson", action="store_true")
    parser.add_argument("--rps-cap", type=int, default=20)
    parser.add_argument("--daily-output", type=Path)
    args = parser.parse_args()
    if args.rps_cap < 2:
        parser.error("--rps-cap must be at least 2")
    if args.daily_output and args.daily_output.resolve() in {path.resolve() for path in args.input}:
        parser.error("--daily-output must differ from all inputs")
    try:
        by_site = read_scores(args)
        summaries = list(paired_summary(by_site, args))
        if args.daily_output:
            daily = [
                row
                for _, methods in sorted(by_site.items())
                for _, dates in sorted(methods.items())
                for _, row in sorted(dates.items())
            ]
            with args.daily_output.open("w", encoding="utf-8", newline="") as stream:
                write_rows(daily, stream)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    write_rows(summaries, sys.stdout)


if __name__ == "__main__":
    main()
