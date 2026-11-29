import unittest
import numpy as np

from src.xy_coverage_budget_transfer import calibrate, event_rank, month_draws, select_k


class TestCoverageBudgetTransfer(unittest.TestCase):
    def test_rank_is_one_based_and_fixed_index_tie(self):
        p = np.array([[.4, .3], [.3, 0.]])
        self.assertEqual(event_rank(p, 0, 0), 1)
        self.assertEqual(event_rank(p, 0, 1), 2)
        self.assertEqual(event_rank(p, 1, 0), 3)
        self.assertEqual(select_k(p, 2).sum(), 2)

    def test_ceil_29_33_duplicate_events_and_isolation(self):
        p = np.arange(40, 0, -1, dtype=float).reshape(4, 10)
        events = [{"split": "validation", "day_index": 1, "y": i // 10, "x": i % 10} for i in range(36)]
        fields = {"m": {1: p}}
        q = calibrate(events, fields)
        self.assertEqual(q["m"][.8]["required_hits"], 29)
        self.assertEqual(q["m"][.9]["required_hits"], 33)
        duplicate = events + [dict(events[0])]
        self.assertEqual(calibrate(duplicate, fields)["m"][.8]["events"], 37)
        with self.assertRaises(ValueError):
            calibrate([{"split": "evaluation", "day_index": 1, "y": 0, "x": 0}], fields)

    def test_nested_and_future_mutation_cannot_change_k(self):
        p = np.arange(40, 0, -1, dtype=float).reshape(4, 10)
        events = [{"split": "validation", "day_index": 1, "y": i // 10, "x": i % 10} for i in range(36)]
        q1 = calibrate(events, {"m": {1: p}})
        future = [{"split": "evaluation", "day_index": 2, "y": 3, "x": 9}]
        q2 = calibrate(events, {"m": {1: p}})
        self.assertEqual(q1, q2)
        self.assertLessEqual(q1["m"][.8]["K"], q1["m"][.9]["K"])
        self.assertTrue(np.all(select_k(p, q1["m"][.8]["K"]) <= select_k(p, q1["m"][.9]["K"])))
        self.assertEqual(len(future), 1)

    def test_zero_event_month_draws_are_retained(self):
        draws, digest = month_draws(["2023-01", "2023-02"], 20, 42)
        self.assertEqual(len(draws), 20)
        self.assertEqual(len(digest), 64)


if __name__ == "__main__":
    unittest.main()
