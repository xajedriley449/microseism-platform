import unittest
from datetime import date
import numpy as np
import torch
from dataset import HISTORY_DAYS, CountWindows, chronological_split
from model import ConvLSTMXY, SupportNormalizedConv2d
from sparse_experiment import aggregate_grid
from train_e2e import load_advance


class EndToEndContractTests(unittest.TestCase):
    def test_fixed_split_and_isolation(self):
        splits = chronological_split()
        self.assertEqual([117, 27, 28], [len(splits[k]) for k in ("train", "validation", "test")])
        self.assertLess(max(splits["train"]), min(splits["validation"]))
        self.assertLess(max(splits["validation"]), min(splits["test"]))

    def test_seven_frames_cover_nine_prior_days(self):
        daily = np.arange(181, dtype=np.float32)[:, None, None]
        sequence, target, day = CountWindows(daily, [HISTORY_DAYS])[0]
        self.assertEqual(day, 9)
        self.assertEqual(sequence[:, 0, 0, 0].tolist(), [3, 6, 9, 12, 15, 18, 21])
        self.assertEqual(float(target[0, 0, 0]), 9)

    def test_advance_alignment_and_declared_sensitivity(self):
        original, _ = load_advance(0); sensitivity, _ = load_advance(2.25)
        may1 = (date(2022, 5, 1)-date(2022, 1, 1)).days
        self.assertEqual(original[may1], 0); self.assertEqual(sensitivity[may1], 2.25)
        self.assertEqual(np.count_nonzero(original[9:126]), 2)

    def test_condition_is_required_and_reaches_both_heads(self):
        torch.manual_seed(1); model = ConvLSTMXY(2, .2, use_advance=True)
        sequence = torch.rand(1, 7, 1, 3, 4)
        with self.assertRaises(ValueError): model(sequence)
        # 总量头按设计以零权重初始化；这里设置非零解码权重，验证 FiLM 的
        # 拓扑确实同时连到两个输出，而不是要求初始化时已有采动效应。
        with torch.no_grad():
            model.advance_film.weight.fill_(.1)
            model.total.weight.fill_(.1)
        rate0, space0 = model(sequence, torch.tensor([0.]))
        rate1, space1 = model(sequence, torch.tensor([1.]))
        self.assertFalse(torch.equal(rate0, rate1)); self.assertFalse(torch.equal(space0, space1))

    def test_partial_convolution_is_finite_and_support_aware(self):
        layer = SupportNormalizedConv2d(2, 3)
        values = torch.zeros(1, 2, 5, 6); values[:, :, 2, 3] = 1
        mask = torch.zeros(1, 1, 5, 6); mask[:, :, 2, 3] = 1
        output, updated = layer(values, mask)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(int(updated.sum()), 9)
        self.assertEqual(float(output[:, :, 0, 0].abs().sum()), 0)

    def test_coarse_aggregation_preserves_counts(self):
        daily = np.zeros((2, 107, 304), np.int32)
        daily[0, 106, 303] = 2; daily[1, 0, 0] = 3
        coarse = aggregate_grid(daily, 4)
        self.assertEqual(coarse.shape, (2, 27, 76))
        self.assertEqual(int(coarse.sum()), 5)


if __name__ == "__main__": unittest.main()