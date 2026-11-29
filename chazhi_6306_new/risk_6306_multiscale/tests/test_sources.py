"""Exercise the old-run bridge using synthetic files in the real cache format."""
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from ..synthetic import make_fixture
from ..source import verify_intraday, frozen_field
from ..run import run_frozen
from .._engine._compat.adapter import read, dump, sha
from .._engine._compat._frozen.common import completed


class SourceTests(TestCase):
    def sources(self, root):
        ctx, task, stage, settings, audit = make_fixture()
        paths = {k: root/k for k in ('intraday', 'joint_eval')}
        engine = Path(__file__).resolve().parents[1]/'_engine'
        intraday = paths['intraday']
        identity = {'synthetic_source.csv': 'synthetic-identity'}
        spec = dict(task='historical_intraday_input_ablation', settings=settings,
                    supervision='original_six_projection', sources=identity,
                    implementation={n: sha(engine/n) for n in ('models.py', 'features.py', 'training.py')})
        dump(intraday/'protocol.json', spec)
        model = intraday/'models/A_seed42_intraday'
        model.mkdir(parents=True)
        cfg = dict(arm='intraday', period='A', seed=42, settings=settings,
                   identity={'root_protocol_sha256': sha(intraday/'protocol.json')},
                   train_ids=task['train'].tolist(), eval_ids=task['ev'].tolist())
        dump(model/'run_config.json', cfg)
        dump(model/'completed.json', {'status': 'complete'})
        (model/'last_model.pth').write_bytes(b'synthetic checkpoint; cached predictions only')
        hashes = {'protocol.json': sha(intraday/'protocol.json')}
        for name in ('completed.json', 'run_config.json', 'last_model.pth'):
            hashes['models/A_seed42_intraday/'+name] = sha(model/name)
        task['checkpoints'] = {a: model/'last_model.pth' for a in ('projection', 'direct4d')}
        task['caches'] = {}
        rate = np.broadcast_to(np.asarray(stage['area'], float),
                               (len(task['ev']), *task['joint'].shape)).copy()
        rate /= rate[0].sum()
        for arm in ('projection', 'direct4d', 'intraday'):
            folder = intraday if arm == 'intraday' else paths['joint_eval']
            path = folder/'field_cache'/f'A_seed42_{arm}.npy'
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, rate)
            ident = dict(checkpoint_sha256=sha(model/'last_model.pth'), ids=task['ev'].tolist(),
                         batch_size=settings['batch_size'])
            if arm != 'intraday':
                reference = root/(arm+'_reference.npz')
                reference.write_bytes(b'synthetic projection reference')
                task['caches'][arm] = reference
                ident.update(label_sha256=task['joint'].digest, reference_sha256=sha(reference))
            dump(path.with_suffix('.json'), dict(identity=ident, field_sha256=sha(path)))
            if arm == 'intraday':hashes[path.relative_to(intraday).as_posix()] = sha(path)
        dump(intraday/'completed.json', dict(status='complete', hashes=hashes))
        return ctx, task, stage, settings, paths, identity

    def test_completed_intraday_source_binding_and_input_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, task, stage, settings, paths, identity = self.sources(Path(tmp))
            result = verify_intraday(paths['intraday'], [task], settings, identity)
            self.assertIn(str(task['intraday_checkpoint']), result)
            with self.assertRaisesRegex(ValueError, 'input identity'):
                verify_intraday(paths['intraday'], [task], settings, {'synthetic_source.csv': 'changed'})
            task['intraday_checkpoint'].write_bytes(b'corrupt checkpoint')
            with self.assertRaisesRegex(ValueError, 'Changed intraday artifact'):
                verify_intraday(paths['intraday'], [task], settings, identity)

    def test_frozen_phase_reads_three_saved_fields_without_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx, task, stage, settings, paths, identity = self.sources(root)
            verify_intraday(paths['intraday'], [task], settings, identity)
            out = root/'evaluation'
            dump(out/'protocol.json', {'synthetic': True})
            extras = {'A': {k: stage['views'][k] for k in ('tx', 'ty', 'tz')}}
            with patch('risk_6306_multiscale.source.infer') as infer, \
                 patch('risk_6306_multiscale._engine.training.predict') as predict:
                run_frozen(ctx, [task], extras, settings, 'cpu', paths, out)
                infer.assert_not_called();predict.assert_not_called()
            self.assertTrue(completed(out/'frozen'))
            provenance = read(out/'frozen/tasks/A_seed42/protocol.json')['fields']
            self.assertEqual(set(provenance), {'projection', 'direct4d', 'intraday'})
            self.assertTrue(all(v['mode']=='read_existing_cache' for v in provenance.values()))

    def test_missing_spatial_cache_replays_checkpoint_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ctx, task, stage, settings, paths, identity = self.sources(root)
            path = paths['joint_eval']/'field_cache/A_seed42_direct4d.npy'
            rate = np.load(path)
            path.unlink();path.with_suffix('.json').unlink()
            def replay(t, arm, cfg, device, dest):
                dest.parent.mkdir(parents=True, exist_ok=True);np.save(dest, rate)
                return rate, {'synthetic': 0.}
            with patch('risk_6306_multiscale.source.infer', side_effect=replay) as infer:
                a, provenance = frozen_field(task, 'direct4d', stage, settings, 'cpu', paths, root/'new_cache')
                self.assertEqual(infer.call_count, 1)
            np.testing.assert_array_equal(a, rate)
            self.assertEqual(provenance['mode'], 'replay_checkpoint_no_training')
