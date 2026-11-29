"""python stage08_speedup/test_fast.py --root <项目根目录>"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import sys
import unittest
import tempfile

p = argparse.ArgumentParser()
p.add_argument('--root', type=Path, required=True)
a, rest = p.parse_known_args()
sys.path.insert(0, str(a.root / 'stage08_selection'))
from bootstrap08 import setup
setup(a.root)
import numpy as np
import pandas as pd
import torch
from common import load_json, read_checkpoint
from data import Catalog, DailyDataset, collate
from engine import loader, make_model
from model import ForecastModel, forecast_loss
from core08 import train_one08
from runtime_fast import (FrameCache, CachedDailyDataset, fast_loader, lean_collate,
                          assert_sample_equal, accelerated)


class TinyCatalog:
    raw_grid = Catalog.raw_grid
    target = Catalog.target
    group = Catalog.group
    monitoring = Catalog.monitoring
    def __init__(self):
        self.cfg = dict(auxiliary='none', history_days=3)
        self.shape = (4, 4, 4)
        self.coarse = (2, 2, 2)
        self.V = 64
        self.domain = dict(min_xyz_m=[0, 0, 0], max_xyz_m=[8, 8, 8], cell_xyz_m=[2, 2, 2])
        self.calendar = pd.date_range('2020-01-01', periods=12)
        rows = []
        for i, d in enumerate(self.calendar):
            if i % 3 == 0:
                continue
            for j in range(i % 4 + 1):
                x, y, z = [float((i + j * k) % 8) for k in [1, 2, 3]]
                band = j % 4
                rows.append(dict(day=d, local_x_m=x, local_y_m=y, z_m=z,
                                 ix_new=int(x // 2), iy_new=int(y // 2), iz_new=int(z // 2),
                                 band=band, energy_j=[0., 1000., 10000., 100000.][band]))
        e = pd.DataFrame(rows)
        self.groups = {d: g.copy() for d, g in e.groupby('day')}
        self.empty = e.iloc[:0].copy()
        self.catalog_counts = e.groupby('day').size()
        self.status = {d: ['unknown', 'valid', 'invalid'][i % 3] for i, d in enumerate(self.calendar)}
        self.scaler = dict(grid_log_scale=[1.] * 8, global_log_scale=[2.] * 8,
                           event_log_energy_scale=12., mean_daily_counts=[1., 1., 1., .1])
        self.days = list(self.calendar[4:])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_zero_invalid_known_status_and_event_order(self):
        c = TinyCatalog()
        original = DailyDataset(c, c.days, c.scaler)
        cached = CachedDailyDataset(c, c.days, c.scaler, FrameCache(c, c.scaler, 1))
        for i in range(len(original)):
            assert_sample_equal(original[i], cached[i])

    def test_cache_eviction_is_bounded_and_exact(self):
        c = TinyCatalog()
        bank = FrameCache(c, c.scaler, .003)
        original = DailyDataset(c, c.days, c.scaler)
        cached = CachedDailyDataset(c, c.days, c.scaler, bank)
        for i in [0, 5, 2, 0, 7]:
            assert_sample_equal(original[i], cached[i])
            self.assertLessEqual(bank.bytes, bank.limit)

    def test_prefetch_batch_order_values_and_rng(self):
        c = TinyCatalog()
        original = DailyDataset(c, c.days, c.scaler)
        cached = CachedDailyDataset(c, c.days, c.scaler, FrameCache(c, c.scaler, 1))
        order = [5, 0, 2, 7, 3]
        torch.manual_seed(191)
        left = list(loader(original, 2, order))
        rng = torch.get_rng_state()
        torch.manual_seed(191)
        right = list(fast_loader(cached, 2, order))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(len(left), len(right))
        for x, y in zip(left, right):
            for k in y:
                if torch.is_tensor(y[k]):
                    self.assertTrue(torch.equal(x[k], y[k]), k)
                else:
                    self.assertEqual(x[k], y[k], k)

    def test_abc_predictions_loss_gradients_and_updates_equal(self):
        c = TinyCatalog()
        cfg = dict(projection_loss_weight=.2, day_loss_weight=.1)
        original = DailyDataset(c, c.days, c.scaler)
        cached = CachedDailyDataset(c, c.days, c.scaler, FrameCache(c, c.scaler, 1))
        for kind in ['A', 'B', 'C']:
            torch.manual_seed(7)
            left = ForecastModel(kind, c.shape, 4, c.scaler['mean_daily_counts'])
            right = copy.deepcopy(left)
            optimizers = [torch.optim.AdamW(m.parameters(), lr=.0003) for m in [left, right]]
            for i in range(3):
                batch1 = collate([original[i], original[i+1]])
                batch2 = lean_collate([cached[i], cached[i+1]])
                results = []
                for m, opt, b in zip([left, right], optimizers, [batch1, batch2]):
                    opt.zero_grad(set_to_none=True)
                    pred = m(b)
                    loss = forecast_loss(pred, b['target'], c.scaler['mean_daily_counts'], cfg)
                    loss.backward()
                    results.append((pred.detach(), loss.detach()))
                for x, y in zip(results[0], results[1]):
                    self.assertTrue(torch.equal(x, y), kind)
                for x, y in zip(left.parameters(), right.parameters()):
                    self.assertTrue(torch.equal(x.grad, y.grad), kind)
                for opt in optimizers:
                    opt.step()
                for x, y in zip(left.parameters(), right.parameters()):
                    self.assertTrue(torch.equal(x, y), kind)

    def test_original_mid_epoch_checkpoint_resumes_with_fast_pipeline(self):
        c = TinyCatalog()
        c.status = {d: 'unknown' for d in c.calendar}
        cfg = dict(c.cfg, hidden_channels=4, models=['B'], seeds=[42], epochs=2,
                   min_epochs=2, patience=5, min_delta=0., batch_size=2,
                   learning_rate=.0003, weight_decay=.0001, gradient_clip=5,
                   checkpoint_every_batches=1, projection_loss_weight=.2, day_loss_weight=.1)
        splits = dict(train=c.days[:4], validation=[c.calendar[7]], test=c.days[-2:])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kwargs = (c, splits, c.scaler, cfg)
            device = torch.device('cpu')
            train_one08(*kwargs, root/'original', 'B', 42, 'same', device)
            train_one08(*kwargs, root/'resumed', 'B', 42, 'same', device, max_steps=1)
            ctx = SimpleNamespace(cat=c, scaler=c.scaler, splits=splits, device=device,
                                  identity='same', out=root/'resumed')
            with accelerated(ctx, 1, True):
                train_one08(*kwargs, root/'resumed', 'B', 42, 'same', device)
            x = read_checkpoint(root/'original/models/B_seed42/last.pt')
            y = read_checkpoint(root/'resumed/models/B_seed42/last.pt')
            for key in x['model']:
                self.assertTrue(torch.equal(x['model'][key], y['model'][key]), key)
            self.assertEqual(x['state']['history'], y['state']['history'])
            self.assertEqual(x['state']['updates'], y['state']['updates'])

    def test_real_full_size_data_equal(self):
        cfg = load_json(a.root / 'stage06_models/config.json')
        c = Catalog(a.root, cfg)
        splits = c.target_days()
        source = a.root / 'outputs/stage06_abc_v1'
        scaler = load_json(source / 'audit/scaler.json')
        # 跨训练/验证的样本，加上高活动、高能量和无记录历史，完整 20×26×42 网格。
        days = list(splits['train'][::75]) + list(splits['validation'][::40])
        high = [d for d in splits['train'] if (c.group(d).band == 3).any()]
        days += high[:3]
        original = DailyDataset(c, days, scaler)
        cached = CachedDailyDataset(c, days, scaler, FrameCache(c, scaler, 128))
        for i in range(len(days)):
            assert_sample_equal(original[i], cached[i])


if __name__ == '__main__':
    unittest.main(argv=[sys.argv[0], *rest])
