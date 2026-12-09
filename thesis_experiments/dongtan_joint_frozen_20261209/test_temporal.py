"""Tests for the frozen time-head input and the Gamma exposure contracts."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from temporal import COHORTS, ISSUE_LAG, RATE_COLUMNS, build_temporal, exact_cd_history, gamma_parameters


class GammaParametersTest(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2023-01-01", periods=130)
        self.target = self.dates[125]
        self.observed = pd.Series(0, index=self.dates)
        self.observed.iloc[[3, 4, 123, 124, 125]] = [900, 2, 3, 800, 700]
        self.operation = pd.Series("advancing", index=self.dates)
        self.operation.iloc[[4, 100, 125]] = "reported_stop"

    def test_uses_shared_counts_and_separate_rate_exposures(self):
        recent = pd.Series(0.2, index=self.dates)
        chronos = pd.Series(0.4, index=self.dates)
        recent.iloc[[4, 100]] = [0.7, 0.3]
        chronos.iloc[[4, 100]] = [0.9, 0.6]

        for rate, pooled_beta, state_beta in ((recent, 34.6, 6.0), (chronos, 58.7, 6.5)):
            with self.subTest(pooled_beta=pooled_beta):
                result = gamma_parameters(self.observed, rate, self.operation).loc[self.target]
                self.assertEqual(result["known_max"], self.target - ISSUE_LAG)
                self.assertEqual(result["known_days"], 120)
                self.assertEqual(result["observed_days_operations"], 2)
                self.assertEqual(result["alpha_count"], 15)
                self.assertAlmostEqual(result["beta_count"], pooled_beta)
                self.assertAlmostEqual(result["alpha"], 5 * 15 / pooled_beta + 2)
                self.assertAlmostEqual(result["beta"], state_beta)

    def test_unknown_state_uses_entire_pooled_distribution(self):
        self.operation.loc[self.target] = "unknown"
        rate = pd.Series(0.2, index=self.dates)
        result = gamma_parameters(self.observed, rate, self.operation)
        row = result.loc[self.target]
        self.assertEqual(row["alpha"], 15)
        self.assertAlmostEqual(row["beta"], 34)
        self.assertEqual(row["observed_days_operations"], 120)

    def test_cold_start_and_future_mutation(self):
        rate = pd.Series(0.2, index=self.dates)
        result = gamma_parameters(self.observed, rate, self.operation)
        np.testing.assert_array_equal(result["known_days"].iloc[:4], [0, 0, 1, 2])
        np.testing.assert_array_equal(result[["alpha", "beta"]].iloc[:2], [[5, 5], [5, 5]])
        future = self.dates > self.target - ISSUE_LAG
        changed_observed = self.observed.mask(future, 10_000)
        changed_rates = rate.mask(future, 10_000)
        changed = gamma_parameters(changed_observed, changed_rates, self.operation)
        pd.testing.assert_series_equal(changed.loc[self.target], result.loc[self.target])


class TimeHeadArchiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rates, cls.sensitivity, cls.receipt = build_temporal()

    def test_cutoff_and_cross_head_cohort(self):
        self.assertEqual(self.rates.columns.tolist(), RATE_COLUMNS)
        self.assertEqual(set(self.rates["head"]), {"recent", "chronos"})
        self.assertEqual(len(self.rates), 1682)
        self.assertFalse(self.rates.duplicated(["date", "head"]).any())
        self.assertTrue((self.rates["date"] - self.rates["asof"]).eq(ISSUE_LAG).all())

        recent = self.rates.loc[self.rates["head"].eq("recent")].set_index("date")
        chronos = self.rates.loc[self.rates["head"].eq("chronos")].set_index("date")
        shared = ["split", "observed", "asof"]
        pd.testing.assert_frame_equal(recent[shared], chronos[shared])
        for split, (start, end, size, events) in COHORTS.items():
            with self.subTest(split=split):
                subset = recent.loc[recent["split"].eq(split)]
                pd.testing.assert_index_equal(subset.index, pd.date_range(start, end, name="date"))
                self.assertEqual(len(subset), size)
                self.assertEqual(subset["observed"].sum(), events)
        self.assertGreater(np.abs(recent["beta"] - chronos["beta"]).max(), 0.1)

    def test_window_and_archive_parameter_reproduction(self):
        self.assertEqual(self.sensitivity["window_days"].tolist(), [7, 14, 28, 60])
        self.assertTrue(self.sensitivity["archived_validation_days"].eq(365).all())
        self.assertTrue(self.sensitivity["strict_validation_days"].eq(364).all())
        strict = self.sensitivity.loc[self.sensitivity["strict_selected"]].iloc[0]
        self.assertEqual(strict["window_days"], 60)
        self.assertAlmostEqual(strict["strict_validation_nll"], 0.3073419156680814, places=12)
        self.assertLess(self.receipt["window_selection"]["original_rate_max_abs_difference"], 1e-12)

        recent = self.rates.loc[self.rates["head"].eq("recent")].set_index("date")
        np.testing.assert_allclose(recent.loc["2023-01-01", ["alpha", "beta"]].astype(float),
                                   [4.167040252039252, 28.853360932563454], rtol=0, atol=1e-12)
        np.testing.assert_allclose(recent.loc["2024-01-19", ["alpha", "beta"]].astype(float),
                                   [11.549757750881042, 23.063296655409083], rtol=0, atol=1e-12)
        anchors = self.receipt["gamma_anchors"]
        self.assertEqual(anchors["corrected_anchor_days"], 841)
        self.assertEqual(anchors["original_anchor_unchanged_days"], 838)
        self.assertEqual(anchors["original_unknown_state_correction_dates"],
                         ["2022-02-18", "2022-05-03", "2022-12-28"])
        self.assertLess(anchors["corrected_anchor_max_abs_difference"], 1e-12)


class DomainEdgeTest(unittest.TestCase):
    def test_all_coordinate_edges_are_lower_inclusive_upper_exclusive(self):
        dates = pd.date_range("2023-01-01", periods=2)
        events = pd.DataFrame({"timestamp": ["2023-01-01 12:00:00+08:00"] * 6,
                               "event_id": list("abcdef"), "in_study_domain": True, "energy_j": 10_000,
                               "local_x_m": [0, 0.5, 1, 0.5, 0.5, -0.1],
                               "local_y_m": [0, 0.5, 0.5, 1, 0.5, 0.5],
                               "z_m": [0, 0.5, 0.5, 0.5, 1, 0.5]})
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            paths = {name: folder / f"{name}.csv" for name in ("events", "extension_events")}
            paths["axes"] = folder / "axes.npz"
            events.iloc[:3].to_csv(paths["events"], index=False)
            events.iloc[3:].to_csv(paths["extension_events"], index=False)
            np.savez(paths["axes"], x_edges=[0, 1], y_edges=[0, 1], z_edges=[0, 1])
            np.testing.assert_array_equal(exact_cd_history(paths, dates), [2, 0])


if __name__ == "__main__":
    unittest.main()
