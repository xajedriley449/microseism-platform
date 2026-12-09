import csv
from datetime import date, timedelta
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

from evaluate import (BUDGETS, DESIGNS, EPSILON, PERIODS, PERIOD_OBSERVATIONS, SPACES,
                      REGION_FIELDS, BlockBootstrap, continuous_days, evaluate, prepare_inputs,
                      read_records, score, write_results)


def fixture(*, strict_head=True, full_calendar=False):
    spatial, rate = [], []
    for split, start in (("evaluation", date(2023, 1, 25)), ("extension", date(2024, 1, 25))):
        dates = PERIODS[split] if full_calendar else (start, start + timedelta(days=17))
        for i, day in enumerate(continuous_days(*dates)):
            observed = 2 if i % 4 == 0 else int(i % 3 == 0)
            if full_calendar:
                observed = int(i < PERIOD_OBSERVATIONS[split])
            heads = ("recent", "chronos", "recent_strict") if strict_head else ("recent", "chronos")
            for j, head in enumerate(heads):
                rate.append(dict(date=day.isoformat(), split=split, head=head, rate=(j + 1) * 0.2 + i / 100,
                                 alpha=2.5 + j, beta=1.4 + j * 0.1, observed=observed,
                                 asof=(day - timedelta(days=2)).isoformat()))
            for design in DESIGNS:
                for budget in BUDGETS:
                    for model in SPACES:
                        hits = min(observed, 1) if i % 5 == 0 else 0
                        if design == "own" and model == "triview" and i % 2 == 0:
                            hits = observed
                        digest_chars = "abc" if budget == 1 else "def"
                        digest_char = digest_chars[0 if design == "fixed" else 1 + int(model == "triview")]
                        base_mass = 0.2 if model == "kde" else 0.3
                        spatial.append(dict(date=day.isoformat(), split=split, region_design=design, budget=budget,
                                            space=model, mass=base_mass + (budget - 1) * 0.05, hits=hits,
                                            volume_fraction=budget / 100 * 0.95, mask_sha256=digest_char * 64,
                                            events=observed))
    return spatial, rate


class DistributionTests(unittest.TestCase):
    def test_analytic_poisson_and_gamma(self):
        raw, alpha, beta = 1.2, 3, 2.4
        poisson = score(raw, alpha, beta, 2, "poisson")
        gamma = score(raw, alpha, beta, 2, "gamma")
        gamma_two = math.comb(4, 2) * (beta / (beta + raw)) ** alpha * (raw / (beta + raw)) ** 2
        self.assertAlmostEqual(poisson["count_nll"], -math.log(math.exp(-raw) * raw ** 2 / 2))
        self.assertAlmostEqual(poisson["probability"], 1 - math.exp(-raw))
        self.assertAlmostEqual(gamma["count_nll"], -math.log(gamma_two))
        self.assertAlmostEqual(gamma["probability"], 1 - (beta / (beta + raw)) ** alpha)
        self.assertAlmostEqual(gamma["predictive_mean"], raw * alpha / beta)
        self.assertAlmostEqual(gamma["count_error"], raw * alpha / beta - 2)

    def test_safeguards_only_change_log_scores(self):
        for method in ("poisson", "gamma"):
            absent = score(0, 4, 1e-13, 0, method)
            surprise = score(0, 4, 1e-13, 1, method)
            self.assertEqual(absent["count_nll"], 0)
            self.assertEqual(absent["brier"], 0)
            self.assertEqual(surprise["probability"], 0)
            self.assertEqual(surprise["predictive_mean"], 0)
            self.assertEqual(surprise["brier"], 1)
            self.assertEqual(surprise["binary_log_loss"], -math.log(EPSILON))
            self.assertGreater(surprise["count_nll"], 0)


class EvaluationTests(unittest.TestCase):
    def test_date_matched_factorial_and_region_labels(self):
        spatial, rates = fixture()
        result = evaluate(spatial, rates, draws=30, strict_calendar=False)
        self.assertEqual(len(result["summary"]), 2 * 2 * 2 * 2 * 6)
        self.assertEqual(len(result["count_summary"]), 2 * 2 * 3)
        self.assertEqual(len(result["label_overlap"]), 8)
        for row in result["label_overlap"]:
            self.assertEqual(row["days"], 18)
            if row["region_design"] == "fixed":
                self.assertEqual(row["same_mask_days"], row["days"])
                self.assertEqual(row["binary_disagreement_days"], 0)
            else:
                self.assertEqual(row["same_mask_days"], 0)
                self.assertGreater(row["binary_disagreement_days"], 0)
        def same_setting(row):
            return (row["split"], row["region_design"], row["budget"], row["method"]) == ("evaluation", "fixed", 1, "gamma")
        regional = {r["arm"]: r for r in result["summary"] if same_setting(r)}
        expected = regional["D"]["binary_log_loss"] - regional["C"]["binary_log_loss"]
        expected -= regional["B"]["binary_log_loss"] - regional["A"]["binary_log_loss"]
        row = next(r for r in result["paired_ci"] if same_setting(r) and r["metric"] == "binary_log_loss"
                   and r["effect"] == "interaction")
        self.assertAlmostEqual(row["delta"], expected)
        self.assertEqual(row["blocks_14day"], 2)
        self.assertEqual(row["blocks_month"], 2)
        daily = next(r for r in result["daily"] if same_setting(r) and r["arm"] == "D")
        self.assertAlmostEqual(daily["predictive_mean"], daily["mass"] * daily["mu"] * daily["alpha"] / daily["beta"])
        result_again = evaluate(reversed(spatial), reversed(rates), draws=30, strict_calendar=False)
        self.assertEqual(result["paired_ci"], result_again["paired_ci"])

    def test_aligned_source_data_and_failure_cases(self):
        spatial, rates = fixture(strict_head=False)
        _, _, _, heads = prepare_inputs(spatial, rates, strict_calendar=False)
        self.assertEqual(heads, ("recent", "chronos"))
        with self.assertRaisesRegex(ValueError, "Incomplete or out-of-scope calendar"):
            prepare_inputs(spatial, rates)
        with self.assertRaisesRegex(ValueError, "Duplicate spatial key"):
            prepare_inputs([*spatial, spatial[0]], rates, strict_calendar=False)
        with self.assertRaisesRegex(ValueError, "Duplicate rate key"):
            prepare_inputs(spatial, [*rates, rates[0]], strict_calendar=False)
        with self.assertRaisesRegex(ValueError, "Missing rate"):
            prepare_inputs(spatial, rates[1:], strict_calendar=False)
        with self.assertRaisesRegex(ValueError, "Missing region"):
            prepare_inputs(spatial[1:], rates, strict_calendar=False)
        with self.assertRaisesRegex(ValueError, "D-2 cutoff"):
            prepare_inputs(spatial, [{**rates[0], "asof": rates[0]["date"]}, *rates[1:]], strict_calendar=False)
        with self.assertRaisesRegex(ValueError, "Fixed mask or observed labels disagree"):
            prepare_inputs([{**spatial[0], "mask_sha256": "d" * 64}, *spatial[1:]], rates, strict_calendar=False)
        shifted = [{**r, "mask_sha256": "a" * 64} if r["split"] == "extension" and r["region_design"] == "fixed"
                   and r["budget"] == 5 else r for r in spatial]
        with self.assertRaisesRegex(ValueError, "Physical fixed mask changes across dates"):
            prepare_inputs(shifted, rates, strict_calendar=False)
        with self.assertRaisesRegex(ValueError, "Observation mismatch across heads"):
            prepare_inputs(spatial, [{**rates[0], "observed": 1000}, *rates[1:]], strict_calendar=False)

    def test_block_reweights_partial_blocks_and_constant_total(self):
        days = continuous_days(date(2023, 1, 25), date(2023, 2, 11))
        bootstrap = BlockBootstrap(days, 300, 1)
        array = np.r_[np.zeros(14), np.ones(4)]
        expected = 4 / 18
        inverses, sizes, _, _ = bootstrap.groups["14day"]
        self.assertEqual(sizes.tolist(), [14, 4])
        self.assertEqual(len(inverses), len(days))
        self.assertEqual(bootstrap.interval(array)["lo_14day"], 0)
        self.assertEqual(bootstrap.interval(array)["hi_14day"], 1)
        self.assertEqual(bootstrap.interval(np.full(18, expected), totals=True)["lo_14day"], 4)
        self.assertAlmostEqual(bootstrap.interval(np.full(18, expected), totals=True)["hi_month"], 4)
        self.assertEqual(len(continuous_days(*PERIODS["evaluation"])), 383)
        self.assertEqual(len(continuous_days(*PERIODS["extension"])), 93)

    def test_csv_contract(self):
        spatial, _ = fixture(strict_head=False)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            write_results(base, {"summary": [{"days": 2, "delta": 0.01}]}, {"seed": 2})
            self.assertEqual(read_records(base / "summary.csv", {"days", "delta"}), [{"days": "2", "delta": "0.01"}])
            with (base / "spatial.csv").open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=spatial[0])
                writer.writeheader()
                writer.writerow(spatial[0])
            self.assertEqual(read_records(base / "spatial.csv", REGION_FIELDS)[0]["hits"], "1")
            with self.assertRaisesRegex(ValueError, "Missing columns"):
                read_records(base / "spatial.csv", {"missing"})

    def test_cli_with_complete_calendar(self):
        spatial, rates = fixture(strict_head=False, full_calendar=True)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            paths = (base / "spatial.csv", base / "temporal.csv")
            for path, rows in zip(paths, (spatial, rates), strict=True):
                with path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=rows[0])
                    writer.writeheader()
                    writer.writerows(rows)
            result = subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("evaluate.py")),
                                     "--spatial", str(paths[0]), "--temporal", str(paths[1]),
                                     "--out", str(base / "out"), "--draws", "30"],
                                    check=True, capture_output=True, text=True)
            self.assertIn("15232 regional and 1904 full-domain daily rows", result.stdout)
            rows = read_records(base / "out/count_summary.csv", {"split", "head", "method", "observed_events"})
            self.assertEqual(len(rows), 8)
            for row in rows:
                self.assertEqual(int(row["observed_events"]), PERIOD_OBSERVATIONS[row["split"]])


if __name__ == "__main__":
    unittest.main()
