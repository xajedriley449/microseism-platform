import unittest
import torch

from src.xy_clean_mining_ablation import (
    XYNoMining, event_sum_loss, paired_models, shared_parameters_equal,
)


class TestXYCleanMiningAblation(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 9, 2, 5, 7)
        self.c = torch.randn(2, 20, 5, 7)
        self.la = torch.zeros(5, 7)

    def test_n_has_no_mining_dependency_or_parameter_path(self):
        n, _ = paired_models(42)
        self.assertIsInstance(n, XYNoMining)
        self.assertNotIn("mining", str(n.forward.__signature__) if hasattr(n.forward, "__signature__") else "")
        self.assertFalse(any("mining" in k for k in n.state_dict()))
        a = n(self.x, self.la)
        _ = self.c.mul_(999)
        b = n(self.x, self.la)
        self.assertTrue(torch.equal(a, b))

    def test_paired_initial_outputs_and_shared_parameters(self):
        n, p = paired_models(43)
        self.assertTrue(shared_parameters_equal(n, p))
        self.assertTrue(torch.count_nonzero(p.fusion.weight[:, 8:]) == 0)
        self.assertTrue(torch.equal(n(self.x, self.la), p(self.x, self.c, self.la)))

    def test_probability_mass_and_empty_target(self):
        n, _ = paired_models(44)
        lp = n(self.x, self.la)
        self.assertTrue(torch.allclose(lp.exp().sum((1, 2)), torch.ones(2), atol=1e-6))
        num, den = event_sum_loss(lp, torch.zeros_like(lp))
        self.assertEqual(float(num), 0.0)
        self.assertEqual(float(den), 0.0)

    def test_event_weighted_microbatch_matches_full(self):
        n, _ = paired_models(42)
        y = torch.zeros(2, 5, 7); y[0, 1, 2] = 3; y[1, 3, 4] = 1
        lp = n(self.x, self.la)
        full = event_sum_loss(lp, y)[0] / y.sum()
        micro = sum(event_sum_loss(lp[i:i+1], y[i:i+1])[0] for i in range(2)) / y.sum()
        self.assertTrue(torch.allclose(full, micro))


if __name__ == "__main__": unittest.main()