"""Read frozen counts and compare identical workface days without refitting."""

import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import gammainc, gammaln


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
ROUTE3 = WORKSPACE / "chazhi_st_event_process"
FIT = ROUTE3 / "results/v5_end_to_end"
V1 = ROUTE3 / "results/v1/daily_scores.csv"
REPORT_TRUTH = ROUTE3 / "results/v4_energy_attribution/6306/report_assisted_evidence.csv"
STRICT = PROJECT / "results/daily.csv"
REPORT = PROJECT / "replacement_check/6306_daily.csv"
QUIET = PROJECT / "results/zero_window.csv"
METHODS = ("route3_selected", "route3_advance_exact", "daily_advance", "advance_rate_equal_mix")
EXPECTED = {
    ("6306", "validation"): (119, 33),
    ("1208", "validation"): (31, 56),
    ("6306", "common"): (254, 137),
    ("1208", "common"): (120, 105),
    ("6306", "report_assisted"): (313, 139),
    ("6306", "report_verified_zero"): (19, 0),
    ("6306", "report_all_cd_zero"): (206, 0),
    ("1208", "zero_stress_57"): (57, 0),
    ("1208", "zero_stress_56"): (56, 0),
}

sys.path[:0] = [str(FIT), str(ROUTE3)]
from catalog import load_site
from fit_rates import load_fit


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(rows, rate, score=None):
    indexed = {}
    for row in rows:
        day = row["date"]
        if day in indexed:
            raise ValueError(f"Duplicate date {day}")
        indexed[day] = (int(row["n_cd"]), float(row[rate]), None if score is None else float(row[score]))
    return indexed


def validation_inputs(name, daily):
    site = load_site(name)
    rates, state, _ = load_fit(site)
    dates = set(state["validation_dates"])
    if dates != set(daily):
        raise ValueError(f"{name} validation archive and rate lock disagree on dates")
    locked = {}
    for method, settings in (("selected", state["selected"]), ("advance_recent", state["by_head"]["advance_recent"])):
        archive = {}
        for day, rate in zip(site.dates, rates[method], strict=True):
            label = day.isoformat()
            if label in dates:
                n_cd = daily[label][0]
                archive[label] = (n_cd, float(rate), None)
        totals = np.array([(count, rate) for count, rate, _ in archive.values()])
        losses = poisson_nll(totals[:, 0], totals[:, 1])
        np.testing.assert_allclose(losses.mean(), settings["validation_nll_scaled"], rtol=0, atol=1e-10)
        locked[method] = archive
    return locked["selected"], locked["advance_recent"], daily


def poisson_nll(n_cd, mu):
    return mu - n_cd * np.log(mu) + gammaln(n_cd + 1)


def score_group(site, window, archives):
    dates = sorted(archives[0])
    counts = np.array([archives[0][day][0] for day in dates], dtype=int)
    if (len(dates), int(counts.sum())) != EXPECTED[site, window]:
        raise ValueError(f"Unexpected number of dates or events in {site} {window}")
    rates = []
    for archive in archives:
        if set(archive) != set(dates):
            raise ValueError(f"Date mismatch in {site} {window}")
        np.testing.assert_array_equal([archive[day][0] for day in dates], counts)
        rate = np.array([archive[day][1] for day in dates])
        if np.any(~np.isfinite(rate)) or np.any(rate <= 0):
            raise ValueError(f"Invalid Poisson rates in {site} {window}")
        archived_scores = [archive[day][2] for day in dates]
        if archived_scores[0] is not None:
            np.testing.assert_allclose(poisson_nll(counts, rate), archived_scores, rtol=0, atol=1e-10)
        rates.append(rate)
    rates.append((rates[1] + rates[2]) / 2)

    daily, summary, pairs = [], [], []
    for method, rate in zip(METHODS, rates, strict=True):
        scores = poisson_nll(counts, rate)
        p_any = -np.expm1(-rate)
        p_multiple = gammainc(2, rate)
        brier_any = (p_any - (counts >= 1)) ** 2
        brier_multiple = (p_multiple - (counts >= 2)) ** 2
        common = {"site": site, "window": window, "method": method}
        values = {"date": dates, "n_cd": counts, "mu_cd": rate, "count_nll": scores,
                  "p_ge1": p_any, "p_ge2": p_multiple, "brier_ge1": brier_any, "brier_ge2": brier_multiple}
        daily.extend({**common, **dict(zip(values, row, strict=True))}
                     for row in zip(*values.values(), strict=True))
        summary.append({**common, "days": len(dates), "observed": counts.sum(), "expected": rate.sum(),
                        "count_nll": scores.mean(), "brier_ge1": brier_any.mean(), "brier_ge2": brier_multiple.mean(),
                        "mae": np.abs(counts - rate).mean(), "mean_p_ge1": p_any.mean()})
        if method != "daily_advance":
            difference = scores - poisson_nll(counts, rates[2])
            for block in ("14day", "month"):
                interval = paired_interval(dates, difference, block)
                if interval is not None:
                    n_blocks, low, high = interval
                    pairs.append({**common, "reference": "daily_advance", "block": block, "n_blocks": n_blocks,
                                  "delta_count_nll": difference.mean(), "lower": low, "upper": high})
    return daily, summary, pairs


def paired_interval(dates, difference, block):
    groups = {}
    for day, value in zip(dates, difference, strict=True):
        label = day[:7] if block == "month" else date.fromisoformat(day).toordinal() // 14
        groups.setdefault(label, []).append(value)
    if len(groups) < (4 if block == "month" else 2):
        return None
    sums = np.array([sum(values) for values in groups.values()])
    sizes = np.array([len(values) for values in groups.values()])
    samples = np.random.default_rng(20261122).integers(len(groups), size=(8000, len(groups)))
    draws = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return len(groups), *np.quantile(draws, [0.025, 0.975])


def main():
    strict, report, quiet, v1 = map(read_csv, (STRICT, REPORT, QUIET, V1))
    zero_truth = read_csv(REPORT_TRUTH)
    report_rows = [row for row in report if row["count"] == "independent" and row["space"] == "local_marked"]
    verified = {row["date"] for row in zero_truth if row["eligible_for_coverage_sensitivity"] == "1"
                and row["target_count_basis"] == "raw_report_zero"}
    primary = {}
    inputs = [STRICT, REPORT, QUIET, V1, REPORT_TRUTH, HERE / "方案.md", Path(__file__)]
    for name in ("6306", "1208"):
        source = FIT / name / "all_daily.csv"
        inputs.extend((source, FIT / name / "fit_state.json", FIT / name / "fit_lock.json"))
        routed = read_csv(source)
        validation = index((row for row in v1 if row["site"] == name and row["cohort"] == "strict"
                            and row["split"] == "validation" and row["method"] == "mining_recent_day"), "mu", "count_nll")
        primary[name, "validation"] = validation_inputs(name, validation)
        archived_counts = {
            "common": index((row for row in strict if row["site"] == name and row["count"] == "independent"
                             and row["space"] == "local_marked"), "mu_cd", "count_nll")
        }
        if name == "6306":
            archived_counts["report_assisted"] = index(report_rows, "mu_cd", "log_score")
        else:
            for window, double in (("zero_stress_57", False), ("zero_stress_56", True)):
                archived_counts[window] = index((row for row in quiet if row["method"] == "independent"
                                                 and (not double or row["double_reconciled"] == "1")), "mu_cd", "log_score")
        for window, counts in archived_counts.items():
            methods = tuple(index((row for row in routed if row["cohort"] == window and row["method"] == method),
                                  "mu_cd", "count_nll") for method in ("own_raw_dynamic", "own_advance_recent"))
            primary[name, window] = (*methods, counts)
            if window == "report_assisted":
                for label, dates in (("report_verified_zero", verified),
                                     ("report_all_cd_zero", {day for day, (n, _, _) in counts.items() if n == 0})):
                    primary[name, label] = tuple({day: archive[day] for day in dates} for archive in (*methods, counts))

    daily, summary, pairs = [], [], []
    for (name, window), archives in primary.items():
        group_daily, group_summary, group_pairs = score_group(name, window, archives)
        daily.extend(group_daily)
        summary.extend(group_summary)
        pairs.extend(group_pairs)
    write_csv(HERE / "daily.csv", daily)
    write_csv(HERE / "summary.csv", summary)
    write_csv(HERE / "count_nll_pairs.csv", pairs)
    hashes = {path.relative_to(WORKSPACE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs}
    (HERE / "audit.json").write_text(json.dumps({"input_sha256": hashes, "refitted": False}, indent=2) + "\n",
                                     encoding="utf-8")
    print(f"Recomputed {len(daily)} paired forecast rows across {len(primary)} workface/windows.")


if __name__ == "__main__":
    main()
