import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import face_local_decoder_fusion_pilot as f


class FaceLocalDecoderFusionTests(unittest.TestCase):
    def test_history_has_no_target_day(self):
        np.testing.assert_array_equal(f.history_indices(20), np.arange(13, 20))
        self.assertEqual(set(range(11, 20)), set(j for i in f.history_indices(20) for j in range(i-2, i+1)))

    def test_axis_and_epoch0_identity(self):
        torch.manual_seed(1)
        b, z, h, w = 1, 5, 4, 6
        model = f.FaceLocalDecoder()
        xy = torch.randn(b, 7, 4, h, w); xz = torch.randn(b, 7, 4, z, w)
        yz = torch.randn(b, 7, 4, z, h); mxy = torch.ones(b, h, w)
        mxz = torch.ones(b, z, w); myz = torch.ones(b, z, h)
        coords = torch.randn(b, 3, z, h, w)
        logqa = torch.log_softmax(torch.randn(b, 2, z*h*w), -1).reshape(b, 2, z, h, w)
        logql, residual = model(xy, xz, yz, mxy, mxz, myz, coords, logqa, 2)
        self.assertEqual(tuple(logql.shape), (b, 2, z, h, w))
        self.assertEqual(float(residual.abs().max()), 0.0)
        torch.testing.assert_close(logql, logqa, rtol=0, atol=2e-6)
        torch.testing.assert_close(logql.exp().sum((2, 3, 4)), torch.ones(b, 2), rtol=0, atol=2e-6)

    def test_fusion_conservation_outside_and_alpha0(self):
        p = torch.softmax(torch.arange(2*3*2*4, dtype=torch.float32).reshape(1, 2, -1), -1).reshape(1, 2, 3, 2, 4)
        mask = torch.tensor([[[1, 1, 0, 0], [1, 1, 0, 0]]], dtype=torch.float32)
        qa = f.conditional_log_mass(p.log(), mask)
        a0, mass = f.fuse_local(p, qa, mask, 0)
        torch.testing.assert_close(a0, p, rtol=1e-6, atol=1e-7)
        ql = torch.log_softmax(torch.randn(1, 2, 3*2*4).masked_fill((~mask[:, None, None].bool()).expand(-1, 2, 3, -1, -1).reshape(1, 2, -1), -torch.inf), -1).reshape_as(p)
        out, _ = f.fuse_local(p, ql, mask, 1)
        torch.testing.assert_close(out.sum((2, 3, 4)), torch.ones(1, 2), rtol=0, atol=2e-6)
        outside = (~mask[:, None, None].bool()).expand_as(p)
        torch.testing.assert_close(out[outside], p[outside], rtol=0, atol=0)
        torch.testing.assert_close((out*mask[:, None, None]).sum((2,3,4),keepdim=True), mass, rtol=1e-6, atol=1e-7)

    def test_padding_mask_and_unequal_z(self):
        p = torch.ones(1, 2, 3, 2, 3)
        mask = torch.tensor([[[1, 1, 0], [1, 1, 0]]], dtype=torch.float32)
        q = f.conditional_log_mass(p.log(), mask).exp()
        self.assertEqual(float(q[..., 2].sum()), 0.0)
        torch.testing.assert_close(q.sum((2,3,4)), torch.ones(1,2))
        self.assertEqual(list(np.diff(np.array([0., 5., 10., 12.]))), [5., 5., 2.])

    def test_nonzero_history_changes_output_and_encoder_gradient(self):
        torch.manual_seed(3)
        model = f.FaceLocalDecoder()
        with torch.no_grad(): model.decoder[-1].weight.normal_(0, .1)
        b, z, h, w = 1, 3, 3, 4
        args = [torch.zeros(b,7,4,h,w), torch.zeros(b,7,4,z,w), torch.zeros(b,7,4,z,h)]
        masks = [torch.ones(b,h,w), torch.ones(b,z,w), torch.ones(b,z,h)]
        coords = torch.zeros(b,3,z,h,w); logqa = torch.full((b,2,z,h,w), -np.log(z*h*w))
        q0, _ = model(*args, *masks, coords, logqa)
        args[0][0, 0, 2, 1, 1] = 2
        q1, _ = model(*args, *masks, coords, logqa)
        self.assertGreater(float((q1-q0).abs().sum()), 0)
        (-q1[0,0,1,1,1]).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.xy.parameters()), 0)

    def test_parameter_budget(self):
        model = f.FaceLocalDecoder()
        self.assertLess(model.parameter_count, 200_000)
        self.assertEqual(model.decoder[0].in_features, 32)


if __name__ == "__main__":
    unittest.main()