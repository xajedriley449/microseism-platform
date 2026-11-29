"""Synthetic fixtures ONLY. These tests do not measure 6306 forecasting skill."""
import argparse
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from .core import sha, write_json, load, scale_inputs, class_probs, fresh, period, select_channels
from .features import distance_segment, auxiliary
from .prepare import prepare, counts_from_events
from .evaluate import weights, metrics
from .audit_raw import parse_distance


def fixture(root):
    source, base = root/'source', root/'base'
    source.mkdir(); base.mkdir()
    dates = pd.date_range('2021-01-01', periods=28).strftime('%Y-%m-%d').to_numpy(dtype='U10')
    xe, ye = np.arange(5.)*100, np.arange(4.)*100
    e = pd.DataFrame([dict(event_id=str(i), date=d, x=50.+(i % 4)*100, y=50., energy_J=[9999., 10000., 50000., 100000.][i % 4]) for i, d in enumerate(dates)])
    e.to_csv(source/'events_selected.csv', index=False)
    pd.DataFrame({'date': dates}).to_csv(source/'daily_manifest.csv', index=False)
    write_json(source/'dataset_config.json', {'fixture': 'SYNTHETIC ONLY'})
    n, _, _ = counts_from_events(e, dates, xe, ye, np.array([1e4, 1e5]))
    rng = np.random.default_rng(24)
    inputs = rng.random((len(dates), 3, 3, 4)).astype(np.float32)
    np.savez_compressed(base/'dataset.npz', inputs=inputs, target=(n > 0).astype(np.uint8), event_counts=n,
                        dates=dates, x_edges=xe, y_edges=ye)
    samples = pd.DataFrame([dict(target_index=i, target_date=d, input_start=dates[i-3] if i >= 3 else '',
                                input_end=dates[i-1] if i else '', usable=i >= 3,
                                split='train' if i < 18 else ('val' if i < 24 else 'test'), reason='') for i, d in enumerate(dates)])
    samples.to_csv(base/'sample_manifest.csv', index=False)
    pd.DataFrame({'date': dates}).to_csv(base/'daily_audit.csv', index=False)
    c = dict(thresholds_J=[1e4, 1e5], channels=['count', 'low_energy', 'high_energy'], seq_len=3,
             coverage='exploratory', sigma_m=50.,
             source_hashes={p.name: sha(p) for p in source.iterdir()},
             dataset_sha256=sha(base/'dataset.npz'), samples_sha256=sha(base/'sample_manifest.csv'),
             daily_audit_sha256=sha(base/'daily_audit.csv'))
    write_json(base/'config.json', c)
    return base, source, e


class CoreTests(unittest.TestCase):
    def test_boundary_labels_and_coincident_events(self):
        e = pd.DataFrame(dict(date=['2020-01-01']*5, x=[0, 1, 2, 3, 3], y=[0]*5,
                              energy_J=[9999, 10000, 50000, 100000, 99999]))
        n, maximum, _ = counts_from_events(e, ['2020-01-01'], np.arange(5), np.arange(2), np.array([1e4, 5e4, 1e5]))
        np.testing.assert_array_equal((n > 0).sum(1).ravel(), [0, 1, 2, 3])
        self.assertEqual(n[0, 0, 0, 3], 2)
        self.assertEqual(maximum[0, 0, 3], 100000)

    def test_upper_grid_boundary(self):
        e = pd.DataFrame([dict(date='2020-01-01', x=2, y=2, energy_J=1e5)])
        n, _, _ = counts_from_events(e, ['2020-01-01'], np.arange(3), np.arange(3), np.array([1e4]))
        self.assertEqual(n[0, 0, 1, 1], 1)

    def test_training_only_signed_scale(self):
        x = np.zeros((8, 1, 1, 1)); x[0, 0, 0, 0] = -2; x[6] = 1e8
        z, scale = scale_inputs(x, [dict(transform='signed_log1p')], [3], 3)
        self.assertAlmostEqual(scale[0], np.log(3))
        self.assertEqual(z[0, 0, 0, 0], -1)
        self.assertGreater(z[6, 0, 0, 0], 1)

    def test_ties_exact_budget(self):
        w = weights(np.zeros((10, 10)), .05)
        self.assertAlmostEqual(w.sum(), 5)
        self.assertTrue((w == .05).all())
        self.assertEqual(weights(np.zeros((2, 2)), .05).sum(), 0)

    def test_no_positive_metrics(self):
        m = metrics(np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), np.zeros((2, 2, 2)), True)
        self.assertIsNone(m['ap']); self.assertEqual(m['events'], 0)

    def test_class_probabilities(self):
        q = np.array([.7, .4, .1]).reshape(1, 3, 1, 1)
        p = class_probs(q)
        np.testing.assert_allclose(p.ravel(), [.3, .3, .3, .1])
        with self.assertRaises(ValueError):
            class_probs(q[:, ::-1])

    def test_distance_and_text(self):
        np.testing.assert_allclose(distance_segment(np.array([[5., 3.], [13., 4.]]), np.array([0., 0.]), np.array([10., 0.])), [3, 5])
        self.assertEqual(parse_distance('6306工作面 面后12米'), -12)
        self.assertTrue(np.isnan(parse_distance('6306工作面 128')))
        self.assertTrue(np.isnan(parse_distance('面前12米 面后12米')))

    def test_prepare_integrity_and_isolation(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); base, source, _ = fixture(root)
            old = sha(base/'dataset.npz')
            prepare(base, source, root/'new', [1e4, 5e4, 1e5])
            c, a, s = load(root/'new')
            self.assertEqual(old, sha(base/'dataset.npz'))
            self.assertEqual(a['target'].shape[1], 3)
            ti, ei = period(s, 'development'); self.assertLess(ti.max(), ei.min())
            with self.assertRaises(ValueError):
                select_channels(c, 'face-grid')
            with self.assertRaises(FileExistsError):
                fresh(root/'new')
            with open(root/'new'/'sample_manifest.csv', 'a') as f:
                f.write('\n')
            with self.assertRaises(ValueError):
                load(root/'new')

    def test_face_missing_and_event_id_guard(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            e = pd.DataFrame([dict(event_id='a', date='2020-01-01', x=50., y=50., energy_J=1e4)])
            f = root/'face.csv'
            pd.DataFrame([dict(date='2020-01-02', x1=0, y1=0, x2=100, y2=0)]).to_csv(f, index=False)
            values, _, _ = auxiliary(e, np.array(['2020-01-01', '2020-01-02']), np.array([0,100]), np.array([0,100]), 50, face_path=f)
            self.assertEqual(values[0,1,0,0], 0); self.assertEqual(values[1,1,0,0], 1)
            p = root/'events.csv'
            pd.DataFrame([dict(event_id='wrong', dist_to_face_m=1)]).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                auxiliary(e, np.array(['2020-01-01']), np.array([0,100]), np.array([0,100]), 50, event_path=p)

    def test_aux_provenance_guard(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); base, source, _ = fixture(root)
            f = root/'fault.csv'
            pd.DataFrame([dict(fault_id='a', vertex_order=i, x=i*100., y=0) for i in [0,1]]).to_csv(f, index=False)
            with self.assertRaises(ValueError):
                prepare(base, source, root/'new', [1e4, 5e4, 1e5], faults=f)

    def test_torch_gradients_and_roundtrip(self):
        import torch
        from .model import ConvLSTM, nested_logits
        torch.set_num_threads(1)
        raw = torch.tensor([[[[-100.]], [[0.]], [[100.]]], [[[100.]], [[100.]], [[100.]]]], requires_grad=True)
        logits = nested_logits(raw)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits))
        loss.backward()
        self.assertTrue(torch.isfinite(raw.grad).all())
        model = ConvLSTM(3)
        x = torch.randn(2, 3, 3, 4, 5)
        q = model(x).sigmoid()
        self.assertTrue((q[:,1:] <= q[:,:-1]).all())
        np.testing.assert_allclose(class_probs(q.detach().numpy()).sum(1), 1, atol=1e-6)
        other = ConvLSTM(3); other.load_state_dict(model.state_dict())
        torch.testing.assert_close(model(x), other(x))

    def test_three_class_and_real_aux_interfaces(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); base, source, events = fixture(root)
            ep, fp, gp = root/'event.csv', root/'face.csv', root/'fault.csv'
            pd.DataFrame({'event_id': events.event_id, 'dist_to_face_m': [10, -10, 0, np.nan]*7}).to_csv(ep, index=False)
            pd.DataFrame([dict(date=d, x1=0, y1=0, x2=400, y2=0) for d in events.date]).to_csv(fp, index=False)
            pd.DataFrame([dict(fault_id='a', vertex_order=i, x=i*400, y=0) for i in [0,1]]).to_csv(gp, index=False)
            meta = dict(base_config_sha256=sha(base/'config.json'), coordinate_system='same_xy_as_base_in_meters')
            for name in ['event_features', 'face_positions', 'faults']:
                meta[name] = dict(source_description='SYNTHETIC FIXTURE', available_by_history_day_end=True, known_before='2020-01-01')
            write_json(root/'meta.json', meta)
            prepare(base, source, root/'new', [1e4, 1e5], ep, fp, gp, root/'meta.json')
            c, a, s = load(root/'new')
            self.assertEqual(a['inputs'].shape[1], 10)
            self.assertEqual(a['target'].shape[1], 2)
            self.assertEqual(len(select_channels(c, 'face-fault')), 6)
            self.assertTrue(np.isfinite(a['inputs']).all())

    def test_compare_alignment(self):
        from .compare import compare
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            payload = dict(dates=np.array(['2020-01-01']), x_edges=np.arange(3), y_edges=np.arange(3),
                           thresholds_J=np.array([1e5]), targets=np.zeros((1,1,2,2)),
                           event_counts=np.zeros((1,1,2,2)), scores=np.full((1,1,2,2), .1))
            np.savez(root/'a.npz', **payload)
            compare([root/'a.npz', root/'a.npz'], root/'ok')
            payload['dates'] = np.array(['2020-01-02'])
            np.savez(root/'b.npz', **payload)
            with self.assertRaises(ValueError):
                compare([root/'a.npz', root/'b.npz'], root/'bad')

    def test_end_to_end_train_reload_forecast(self):
        from .run import execute
        with tempfile.TemporaryDirectory() as t:
            root = Path(t); base, source, _ = fixture(root)
            data = root/'prepared'
            prepare(base, source, data, [1e4, 5e4, 1e5])
            args = argparse.Namespace(data=data, action='train', period='development', features='base',
                    task='ordinal', threads=1, epochs=1, batch_size=8, hidden=4, device='cpu', seed=42,
                    lr=.001, output=root/'train', checkpoint=None, date=None, figures=True)
            execute(args)
            args.action='evaluate'; args.checkpoint=root/'train/last_model.pth'; args.output=root/'reload'
            execute(args)
            with np.load(root/'train/evaluation/predictions.npz') as a, np.load(root/'reload/evaluation/predictions.npz') as b:
                np.testing.assert_array_equal(a['scores'], b['scores'])
            args.action='forecast'; args.date='2021-01-28'; args.output=root/'forecast'
            execute(args)
            with np.load(root/'forecast/forecast.npz') as a:
                self.assertNotIn('targets', a.files)
                self.assertEqual(a['scores'].shape, (1, 3, 3, 4))
            args.action='train'; args.task='high'; args.output=root/'high'; args.figures=False
            execute(args)
            with np.load(root/'high/evaluation/predictions.npz') as a:
                self.assertEqual(a['scores'].shape[1], 1)
            args.action='baseline'; args.output=root/'baseline'
            execute(args)


if __name__ == '__main__':
    unittest.main(verbosity=2)
