import math
import unittest
import numpy as np
import torch

from fouryear_data import EXPECTED, RollingDataset, build_data, energy_level, rolling_three_day_log_frames
from fouryear_model import EnergyConvLSTM, energy_poisson_terms
from run_fouryear_energy import Baselines, choose_mix


class FourYearTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = build_data()

    def test_fixed_counts_splits_and_area(self):
        self.assertEqual(self.data.counts.shape, (1435, 4, 107, 304))
        self.assertEqual(tuple(self.data.counts.sum((0, 2, 3))), EXPECTED["levels"])
        self.assertEqual(tuple(int(self.data.counts[i].sum()) for i in self.data.splits.values()), EXPECTED["splits"])
        self.assertAlmostEqual(float(self.data.areas.sum()), self.data.metadata["domain_area_m2"], places=1)
        self.assertTrue(np.any((self.data.areas > 0) & (self.data.areas < 25)))

    def test_energy_boundaries(self):
        self.assertEqual([energy_level(v) for v in (.1, 999.9, 1000, 9999, 10000, 99999, 100000)],
                         [0, 0, 1, 1, 2, 2, 3])

    def test_window_is_only_prior_nine_days(self):
        counts = np.zeros((12, 4, 2, 2), np.int16)
        for i in range(12): counts[i, 0, 0, 0] = i
        ds = RollingDataset(counts, [9])
        x, y, i = ds[0]
        expected = [sum(range(j - 2, j + 1)) for j in range(2, 9)]
        np.testing.assert_allclose(np.expm1(x[:, 0, 0, 0]), expected)
        self.assertEqual(i, 9); self.assertEqual(y[0, 0, 0], 9)
        precomputed = rolling_three_day_log_frames(counts)
        np.testing.assert_array_equal(precomputed[2:9, 0, 0, 0],
                                      x[:, 0, 0, 0].astype(np.float16))

    def test_production_status_is_not_silently_all_unknown(self):
        values, counts = np.unique(self.data.status, return_counts=True)
        summary = dict(zip(values, counts))
        self.assertGreater(summary.get("正常生产", 0), 0)
        self.assertGreater(summary.get("停产/未生产", 0), 0)
        self.assertEqual(sum(summary.values()), 1435)

    def test_masked_probabilities_and_zero_day_loss(self):
        area = np.array([[25, 0], [10, 5]], np.float32)
        model = EnergyConvLSTM(2, [1, 1, 1, 1], area)
        mu, logp = model(torch.zeros(1, 7, 4, 2, 2))
        self.assertTrue(torch.isneginf(logp[:, :, 0, 1]).all())
        np.testing.assert_allclose(logp.exp().sum((2, 3)).detach(), np.ones((1, 4)), atol=1e-6)
        y = torch.zeros(1, 4, 2, 2)
        count, position = energy_poisson_terms(mu, logp, y)
        self.assertTrue(torch.isfinite(count).all()); self.assertEqual(float(position.sum()), 0)

    def test_baselines_are_causal_normalized_and_mix_uses_validation(self):
        mix, rows = choose_mix(self.data)
        self.assertIn(mix, [r["mix"] for r in rows])
        baselines = Baselines(self.data, mix)
        i = int(self.data.splits["evaluation"][0])
        before = self.data.counts[i].copy()
        for name in ("a_train_mean_area", "b_recent3_train_density", "c_recent3_recent_density"):
            mu, p = baselines.predict(name, i)
            self.assertEqual(mu.shape, (4,)); np.testing.assert_allclose(p.sum((1, 2)), 1, atol=1e-6)
        # 改目标日本身不得改变任何基线预测。
        self.data.counts[i] += 7
        try:
            altered = baselines.predict("c_recent3_recent_density", i)
        finally:
            self.data.counts[i] = before
        original = baselines.predict("c_recent3_recent_density", i)
        np.testing.assert_allclose(altered[0], original[0]); np.testing.assert_allclose(altered[1], original[1])


if __name__ == "__main__": unittest.main()