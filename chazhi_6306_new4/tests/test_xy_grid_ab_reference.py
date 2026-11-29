import unittest

import numpy as np

from src.xy_grid_ab_reference import (
    ab_reference, conditional_region_metrics, fixed_area_selection,
    month_bootstrap, rank_area, region_geometry,
)


class TestXYGridABReference(unittest.TestCase):
    def test_ab_float_kernel_nonzero_and_normalized(self):
        counts = np.zeros((10, 4, 9, 13), np.int16)
        counts[0, 0, 4, 6] = 1
        p, nonempty, _ = ab_reference(counts, 9, np.full((9, 13), 25.0), 1.0)
        self.assertTrue(nonempty)
        self.assertAlmostEqual(float(p.sum()), 1.0, places=12)
        self.assertGreater(np.count_nonzero(p > p.min()), 1)

    def test_empty_history_is_area_uniform(self):
        counts = np.zeros((10, 4, 2, 3), np.int16)
        area = np.array([[1., 2., 3.], [1., 2., 3.]])
        p, nonempty, _ = ab_reference(counts, 9, area)
        self.assertFalse(nonempty)
        np.testing.assert_allclose(p, area / area.sum())

    def test_future_date_isolation(self):
        counts = np.zeros((12, 4, 3, 4), np.int16)
        counts[11, 0, 1, 2] = 99
        a = ab_reference(counts, 9, np.ones((3, 4)))[0]
        counts[11, 0, 1, 2] = 0
        b = ab_reference(counts, 9, np.ones((3, 4)))[0]
        np.testing.assert_array_equal(a, b)

    def test_budget_tie_floor_and_area(self):
        p = np.ones((2, 5)) / 10
        selected, lower, upper, _ = fixed_area_selection(p, .25)
        self.assertEqual(selected.sum(), 2)
        self.assertEqual(lower.sum(), 0)
        self.assertEqual(upper.sum(), 10)
        self.assertAlmostEqual(rank_area(p, 1, 4)["area_fixed_fraction"], 1.0)

    def test_event_pairing_and_common_bootstrap_draws(self):
        rows = []
        for source, month in (("a", "2022-01"), ("b", "2022-01")):
            for method, value in (("grid", 1.), ("H_AB", 2.)):
                rows.append({"source_row": source, "month": month, "method": method,
                             "xy_nll": value, "hit_0p05": value, "distance_0p05": value})
        out, digest = month_bootstrap(rows, ["2022-01", "2022-02"],
                                      ["xy_nll", "hit_0p05"], 50, 42)
        self.assertEqual(len({r["zero_event_resamples"] for r in out}), 1)
        self.assertEqual(len(digest), 64)
        self.assertAlmostEqual(out[0]["point_estimate"], -1.)

    def test_region_is_external_and_internal_rank(self):
        p = np.array([[.4, .3], [.2, .1]])
        region = np.array([[1, 1], [0, 0]], bool)
        result = conditional_region_metrics(p, region, 0, 1)
        self.assertAlmostEqual(result["conditional_probability"], 3 / 7)
        self.assertEqual(conditional_region_metrics(p, region, 1, 1), None)
        self.assertEqual(region_geometry(np.eye(2, dtype=bool), p)["components"], 2)


if __name__ == "__main__":
    unittest.main()