import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
import torch
from stage09_sixviews import checkpoint_io as io
from stage09_sixviews.compatibility import resume_identity
from stage09_sixviews.utils import PACKAGE, identity, read_json, write_json, sha


class CheckpointTests(unittest.TestCase):
    def test_windows_locked_destination_does_not_block_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'last.pt'
            torch.save({'step': 1}, p)
            original = p.read_bytes()
            replace = os.replace
            def locked(src, dst):
                if Path(dst) == p:
                    e = PermissionError('WinError 5: Access is denied')
                    e.winerror = 5
                    raise e
                return replace(src, dst)
            with patch.object(io.os, 'replace', side_effect=locked):
                for n in range(2, 7):
                    io.save_checkpoint(p, {'step': n})
                self.assertEqual(io.load_checkpoint(p)['step'], 6)
            self.assertEqual(original, p.read_bytes())
            self.assertEqual(len(io._markers(p)), 2)

    def test_json_transient_lock_retries(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'history.json'
            p.write_text('old')
            replace = os.replace
            failures = [0]
            def temporary(src, dst):
                if failures[0] < 3:
                    failures[0] += 1
                    e = PermissionError('temporarily locked'); e.winerror = 32
                    raise e
                replace(src, dst)
            with patch.object(io.os, 'replace', side_effect=temporary), patch.object(io.time, 'sleep'):
                io.atomic_json(p, {'new': True})
            self.assertEqual(json.loads(p.read_text()), {'new': True})

    def test_json_permanent_lock_preserves_old_and_pending(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'history.json'; p.write_text('old')
            with patch.object(io.os, 'replace', side_effect=PermissionError(13, 'locked')), patch.object(io.time, 'sleep'):
                with self.assertRaises(PermissionError): io.atomic_json(p, {'new': True})
            self.assertEqual(p.read_text(), 'old')
            self.assertEqual(len(list(Path(d).glob('*.tmp'))), 1)

    def test_interrupted_publish_keeps_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'last.pt'; io.save_checkpoint(p, {'step': 1})
            with patch.object(io, 'atomic_json', side_effect=OSError('disk full')):
                with self.assertRaises(OSError): io.save_checkpoint(p, {'step': 2})
            self.assertEqual(io.load_checkpoint(p)['step'], 1)
            io.save_checkpoint(p, {'step': 3})
            self.assertEqual(io.load_checkpoint(p)['step'], 3)

    def test_corrupt_committed_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'last.pt'; target=io.save_checkpoint(p, {'step': 1})
            target.write_bytes(b'broken')
            with self.assertRaises(ValueError): io.load_checkpoint(p)

    def test_wrong_identity_tmp_is_preserved_and_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'last.pt'; temp=p.with_suffix('.tmp')
            torch.save({'identity': 'foreign'},temp)
            before=sha(temp)
            with self.assertRaises(ValueError): io.recover_legacy_checkpoint(p, {'identity':'right'})
            self.assertEqual(sha(temp),before)
            self.assertFalse(io.checkpoint_exists(p))

    def test_legacy_training_failure_resume_matches_uninterrupted(self):
        from stage09_sixviews.test_core import fixture
        from stage09_sixviews import training
        with tempfile.TemporaryDirectory() as d:
            ex={'precision':'fp32','microbatch':2,'cuda_graph':False}
            def context(folder):
                cache=fixture(); ctx=cache.ctx; ctx.out=Path(d)/folder
                ctx.identity='legacy-resume-test'; ctx.smoke=True
                ctx.indices['validation']=np.array([4,5]); cache.prior=torch.full((4,4),.25)
                ctx.cfg.update(epochs=3,min_epochs=1,patience=5,min_delta=1e-7,checkpoint_seconds=60)
                return ctx,cache
            full,fc=context('full')
            training.train_one(full,fc,ex,'P6C',42,SimpleNamespace(requested=False))
            resumed,rc=context('resumed'); calls=[0]
            def original_save(p,value):
                temp=p.with_suffix('.tmp'); torch.save(value,temp)
                if p.name=='last.pt':
                    calls[0]+=1
                    if calls[0]==2: raise PermissionError(13,'WinError 5 simulated')
                os.replace(temp,p)
            with patch.object(training,'save_pt',side_effect=original_save):
                with self.assertRaises(PermissionError):
                    training.train_one(resumed,rc,ex,'P6C',42,SimpleNamespace(requested=False))
            job=resumed.out/'models/P6C_seed42'; old=sha(job/'last.pt'); pending=sha(job/'last.tmp')
            self.assertEqual(torch.load(job/'last.tmp',weights_only=True)['next_epoch'],3)
            training.train_one(resumed,rc,ex,'P6C',42,SimpleNamespace(requested=False))
            a=io.load_checkpoint(full.out/'models/P6C_seed42/last.pt')
            b=io.load_checkpoint(job/'last.pt')
            for k in a['model']: torch.testing.assert_close(a['model'][k],b['model'][k],rtol=0,atol=0)
            self.assertEqual(a['best'],b['best'])
            self.assertEqual(sha(job/'last.pt'),old)
            self.assertEqual(sha(job/'last.tmp'),pending)
            # 完成标记和最新版本哈希必须配套，再次启动直接跳过。
            with patch.object(training,'build_model',side_effect=AssertionError('unexpected retrain')):
                training.train_one(resumed,rc,ex,'P6C',42,SimpleNamespace(requested=False))


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.manifest=read_json(PACKAGE/'checkpoint_compatibility.json')
        self.fixed={'code_sha256':self.manifest['patched_code_sha256'],
                    'config':{'epochs':80}, 'input_sha256':{'events':'original'}}

    def legacy_protocol(self,path,name='v1'):
        legacy=dict(self.fixed,code_sha256=self.manifest['legacy_code_sha256'][name])
        write_json(path,{'identity':identity(legacy),**legacy,'environment':{'os':'Windows'}})
        return read_json(path)['identity']

    def test_both_exact_legacy_versions_preserve_identity_and_protocol(self):
        for name in self.manifest['legacy_code_sha256']:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as d:
                p=Path(d)/'protocol.json'; expected=self.legacy_protocol(p,name); before=sha(p)
                self.assertEqual(resume_identity(self.fixed,p),expected)
                self.assertEqual(sha(p),before)
                self.assertTrue((p.parent/'runtime_patch_v2.json').exists())

    def test_changed_settings_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'protocol.json'; self.legacy_protocol(p)
            changed=copy.deepcopy(self.fixed); changed['config']['epochs']=81
            with self.assertRaises(ValueError): resume_identity(changed,p)

    def test_changed_data_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'protocol.json'; self.legacy_protocol(p)
            changed=copy.deepcopy(self.fixed); changed['input_sha256']['events']='different'
            with self.assertRaises(ValueError): resume_identity(changed,p)

    def test_unknown_current_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'protocol.json'; self.legacy_protocol(p)
            changed=copy.deepcopy(self.fixed); changed['code_sha256']['network.py']='different'
            with self.assertRaises(ValueError): resume_identity(changed,p)

    def test_unknown_legacy_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'protocol.json'; self.legacy_protocol(p)
            old=read_json(p); old['code_sha256']['network.py']='unknown'; write_json(p,old)
            with self.assertRaises(ValueError): resume_identity(self.fixed,p)

    def test_new_experiment_uses_current_source_identity(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(resume_identity(self.fixed,Path(d)/'protocol.json'),identity(self.fixed))


if __name__=='__main__': unittest.main()
