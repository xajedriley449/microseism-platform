import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from . import data, evaluate, network, run
from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy._vendor.data import history_batch


def example():
    dates = pd.date_range("2022-01-01", periods=100).strftime("%Y-%m-%d").to_numpy(dtype=str)
    shape = (2, 3)
    area = np.array([[0., 1, 1], [1, 1, .3]]) * 100
    x = np.arange(4)*10.
    y = np.arange(3)*10.
    rows = []
    for i in range(len(dates)):
        # Three distinct leads occur in training, plus deliberately empty windows.
        for j in range(1 + int(i in (80, 89))):
            hi = i % 11 == 0 or i in (79, 80, 89)
            rows.append(dict(event_id=f"e{i}-{j}", datetime=f"{dates[i]} {6*(i%4):02d}:00:00+08:00",
                             date=dates[i], day_index=i, y_index=1, x_index=(i%3), z=-30.+i%5,
                             energy_J=110000. if hi else 1200.))
    e = pd.DataFrame(rows)
    arr = dict(dates=dates, cell_area_m2=area, active_mask=area>0, x_edges=x, y_edges=y,
               event_counts=np.zeros((len(dates), 2, *shape), np.int32),
               inputs=np.zeros((len(dates), 3, *shape), np.float32))
    for row in e.itertuples():
        chan = 2 if row.energy_J >= 1e5 else 1
        arr["inputs"][row.day_index, 0, row.y_index, row.x_index] += 1
        arr["inputs"][row.day_index, chan, row.y_index, row.x_index] += row.energy_J
        if chan == 2:
            arr["event_counts"][row.day_index, :, row.y_index, row.x_index] += 1
    ctx = dict(arr=arr, events=e, wx=np.eye(3)[e.x_index], wy=np.eye(2)[e.y_index], sigma=10.)
    aux = np.zeros((len(dates), 7, *shape), np.float32)
    aux[:, [2, 3, 6]] = area > 0
    fold = data.split(dates, dates[78], dates[95])
    audit = pd.DataFrame(dict(date=dates, n_events=np.bincount(e.day_index),
                              n_high=arr["event_counts"][:, 1].sum((1, 2))))
    return ctx, aux, audit, fold


class ThreeDayTests(unittest.TestCase):
    def test_calendar_and_labels(self):
        ctx, aux, audit, fold = example()
        self.assertEqual(fold.train[-1]+2, fold.daily[0]-1)
        self.assertEqual(fold.daily[-1]+2, 95)
        np.testing.assert_array_equal(fold.primary, [78, 81, 84, 87, 90, 93])
        views, high, _, _, events, _ = data.prepare(ctx, aux, fold)
        np.testing.assert_array_equal(data.target(high, [78]).sum((2, 3, 4))[0], [0, 1, 2])
        self.assertFalse(events.event_id.duplicated().any())
        self.assertEqual(set(views), {"xy", "xz", "yz", "aux"})

    def test_forecast_ignores_issue_day_and_later(self):
        ctx, aux, audit, fold = example()
        a, h, *_ = data.prepare(ctx, aux, fold)
        i = fold.daily[0]
        changed = ctx["events"].day_index >= i
        ctx["events"].loc[changed, "z"] += 5000
        ctx["arr"]["inputs"][i:] += 10
        aux[i:] += 20
        b, *_ = data.prepare(ctx, aux, fold)
        before = history_batch(a, [i])
        after = history_batch(b, [i])
        for k in before:
            np.testing.assert_array_equal(before[k], after[k])
        m = network.build(ctx["arr"]["cell_area_m2"], h.shape[1], .15, 3)
        with torch.no_grad():
            f = m(network.inputs(a, [i], "cpu"), True)["field"]
            g = m(network.inputs(b, [i], "cpu"), True)["field"]
            torch.testing.assert_close(f, g, atol=0, rtol=0)
        self.assertEqual(f.shape[1], 3)

    def test_activity_baseline_is_past_only(self):
        ctx, _, audit, fold = example()
        i = fold.daily[0]
        n = audit.n_events.to_numpy().copy()
        high = audit.n_high.to_numpy()
        p = data.activity_probabilities(n, high, fold)[3][1][0]
        n[i:] += 1000
        q = data.activity_probabilities(n, high, fold)[3][1][0]
        self.assertEqual(p, q)

    def test_end_to_end_resume_and_budget(self):
        ctx, aux, audit, fold = example()
        opts = dict(run.SETTINGS, epochs=1, hidden=3, batch_size=8, threads=1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out/"protocol.json").write_text("{}")
            run.run_period(out, out, "A", ctx, aux, audit, fold, "cpu", opts, [42], compare=False)
            folder = out/"A"
            first = np.load(folder/"fields_ensemble.npy")
            events = pd.read_csv(folder/"primary_events.csv").query("model_seed == 'ensemble'")
            self.assertTrue(events.event_id.is_unique)
            self.assertEqual(len(events), sum(audit.n_high.iloc[78:96]))
            self.assertTrue(events.network_hit5.between(0, 1).all())
            self.assertTrue(events.recent10_hotspot_hit5.between(0, 1).all())
            self.assertTrue((folder/"projections.npz").is_file())
            with np.load(folder/"projections.npz") as z:
                np.testing.assert_allclose(z["tx"].sum(-1), first.sum((2, 3, 4)), rtol=2e-6)
                np.testing.assert_allclose(z["xy"], first.sum((1, 2)), rtol=2e-6)
            self.assertEqual(len(list((folder/"cases").glob("*.png"))), 2*events.issue.nunique())
            run.run_period(out, out, "A", ctx, aux, audit, fold, "cpu", opts, [42], compare=False)
            np.testing.assert_array_equal(first, np.load(folder/"fields_ensemble.npy"))
            self.assertTrue(run.archive(out).exists())

    def test_resume_from_completed_epoch(self):
        ctx, aux, _, fold = example()
        views, high, _, _, _, _ = data.prepare(ctx, aux, fold)
        area = ctx["arr"]["cell_area_m2"]
        args = dict(run.SETTINGS, epochs=1, hidden=3, threads=1, batch_size=8)
        with tempfile.TemporaryDirectory() as tmp:
            first, second = Path(tmp)/"resume", Path(tmp)/"fresh"
            network.fit_predict(first, views, high, area, fold, 42, args, "cpu")
            resumed, l1 = network.fit_predict(first, views, high, area, fold, 42, dict(args, epochs=2), "cpu")
            direct, l2 = network.fit_predict(second, views, high, area, fold, 42, dict(args, epochs=2), "cpu")
            np.testing.assert_array_equal(resumed, direct)
            np.testing.assert_array_equal(l1, l2)

    def test_old_model_day1_uses_only_common_dates(self):
        from hashlib import sha256
        import json
        ctx, _, audit, fold = example()
        ids = np.array([fold.daily[0]-1, fold.daily[1], fold.daily[-1]])
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            old = project/"output_6306_multiscale_v1"/"session_main"
            (old/"field_cache").mkdir(parents=True)
            hashes, records = {}, {}
            for seed in run.SEEDS:
                stem = f"field_cache/A_seed{seed}_fine"
                arr = old/(stem+".npy")
                np.save(arr, np.ones((len(ids), 4, 1, 1, 1), dtype=np.float32)*.01)
                meta = old/(stem+".json")
                meta.write_text(json.dumps({"identity":{"ids": ids.tolist()},
                                            "field_sha256":sha256(arr.read_bytes()).hexdigest()}))
                hashes[stem+".json"] = sha256(meta.read_bytes()).hexdigest()
                records[seed] = np.ones((len(fold.daily), 3))*.02
            (old/"completed.json").write_text(json.dumps({"hashes":hashes}))
            joined, metrics = run.compare_day1(project, "A", fold, ctx["arr"]["dates"],
                                               audit.n_high.to_numpy(), records)
            self.assertEqual(len(joined), 2*len(run.SEEDS))
            self.assertEqual(set(joined.issue), set(ctx["arr"]["dates"][ids[1:]]))
            self.assertTrue((metrics.matched_days==2).all())
            np.testing.assert_allclose(joined.old_fine_nextday, -np.expm1(-.04), rtol=1e-6)

    def test_granularity_ties(self):
        from risk_6306_multiscale._engine._compat.metrics import budget_weights
        weights = np.array([1., 2., 0., 1.])
        hit = budget_weights(weights, weights, (.05,))[.05]
        np.testing.assert_allclose(hit, [.05, .05, 0., .05])
