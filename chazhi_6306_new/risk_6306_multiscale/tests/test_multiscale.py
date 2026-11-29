import tempfile
from pathlib import Path
import unittest
import zipfile
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
from ..scales import SCALES, FINE, aggregate, geometry, fit_normalizers, loss, half_deviance
from ..synthetic import make_fixture,smoke
from .._engine._compat._frozen.joint import JointCounts,fit_joint_stats,joint_objective
from .._engine._compat.metrics import budget_weights,evaluate_day
from .._engine._compat._frozen.common import state_digest,completed,safe_output,require
from .._engine._compat.adapter import read,dump,sha
from .._engine.models import build
from .._engine.features import prepare_intraday
from .._engine._compat._frozen._snapshot._legacy._vendor.data import history_batch
from ..training import train,predict
from ..source import _read_cache


class ScalesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx,cls.task,cls.stage,cls.settings,cls.audit=make_fixture()
        cls.stats=fit_normalizers(cls.task['joint'],cls.task['train'],cls.stage['area'])

    def test_odd_boundary_groups_match_manual_counts(self):
        a=np.arange(2*4*3*5*7).reshape(2,4,3,5,7)
        factors=(2,2,4,4);expected=np.zeros((2,2,2,2,2),dtype=a.dtype)
        for ix in np.ndindex(a.shape):
            key=(ix[0],*[i//f for i,f in zip(ix[1:],factors)])
            expected[key]+=a[ix]
        np.testing.assert_array_equal(aggregate(a,factors),expected)
        np.testing.assert_array_equal(aggregate(torch.tensor(a),factors).numpy(),expected)

    def test_aggregation_order_and_nested_parent_exact(self):
        a=np.arange(4*5*7*9).reshape(4,5,7,9)
        direct=aggregate(a,(4,2,4,4))
        nested=aggregate(aggregate(a,(2,1,2,2)),(2,2,2,2))
        np.testing.assert_array_equal(direct,nested)
        np.testing.assert_array_equal(direct,aggregate(aggregate(a,(1,2,4,4)),(4,1,1,1)))
        self.assertEqual(direct.sum(),a.sum())

    def test_geometry_preserves_effective_area_volume_and_time(self):
        original=geometry(self.stage,SCALES[0])
        for scale in SCALES:
            current=geometry(self.stage,scale)
            for a,b in zip(original,current):self.assertAlmostEqual(float(a.sum()),float(b.sum()),places=5)
        self.assertEqual(geometry(self.stage,SCALES[-1])[2].shape[0],1)

    def test_torch_aggregation_gradients_reach_every_child(self):
        r=torch.ones((1,4,3,5,7),requires_grad=True)
        aggregate(r,(2,2,4,4)).square().sum().backward()
        self.assertTrue(bool((r.grad>0).all()))
        self.assertEqual(r.grad[0,0,0,0,0],r.grad[0,1,1,3,3])

    def test_training_normalizer_matches_original_fine_loss(self):
        old=fit_joint_stats(self.task['joint'],self.task['train'],self.stage['area'])
        self.assertAlmostEqual(old['normalizer'],self.stats['scales'][FINE]['normalizer'],places=7)
        n=torch.from_numpy(self.task['joint'].batch(self.task['train'][:4]))
        r=torch.full_like(n,.004);mask=torch.from_numpy(self.stage['masks']['xy'])
        a,_=joint_objective(r,n,mask,old);b,_=loss(r,n,mask,self.stats,'fine')
        torch.testing.assert_close(a,b)

    def test_no_evaluation_labels_in_normalizers(self):
        j=self.task['joint'];n=j.counts.copy();n[j.coordinates[:,0]>=55]*=100
        changed=JointCounts(j.days,j.shape,j.coordinates,n,j.active)
        self.assertEqual(self.stats,fit_normalizers(changed,self.task['train'],self.stage['area']))

    def test_same_cell_multiple_counts_normalizer_uses_daily_counts(self):
        j=JointCounts(3,(4,3,2,2),[[0,0,0,0,0],[1,0,0,0,0]],np.array([2,3]),np.ones((2,2),bool))
        area=np.ones((2,2));stats=fit_normalizers(j,[0,1],area)
        mean=2.5;ref=np.full((2,*j.shape),mean/np.prod(j.shape))
        target=j.batch([0,1])
        for s in SCALES:
            d=half_deviance(torch.tensor(aggregate(ref,s['factors'])),torch.tensor(aggregate(target,s['factors']))).item()
            self.assertAlmostEqual(d,stats['scales'][s['name']]['normalizer'],places=6)

    def test_multiscale_objective_is_fixed_composite_and_finite(self):
        n=torch.from_numpy(self.task['joint'].batch(self.task['train'][:2]))
        r=torch.full_like(n,.003,requires_grad=True);mask=torch.from_numpy(self.stage['masks']['xy'])
        a,parts=loss(r,n,mask,self.stats,'multiscale')
        expected=.5*parts[FINE]+.5*torch.stack([v for k,v in parts.items() if k!=FINE]).mean()
        torch.testing.assert_close(a,expected);a.backward()
        self.assertTrue(torch.isfinite(r.grad).all())
        self.assertTrue((r.grad[...,~mask]==0).all())

    def test_physical_budget_ties_have_exact_coverage_fraction(self):
        w=geometry(self.stage,SCALES[0])[2]
        choices=budget_weights(w*2,w,[.05,.2])
        for b,a in choices.items():
            np.testing.assert_allclose(a[w>0],b,rtol=1e-10)
            self.assertAlmostEqual(float((a*w).sum()/w.sum()),b)

    def test_24h_time_score_trivial_and_zero_event_days_kept(self):
        s=next(s for s in SCALES if s['name']=='t24_s0')
        measures=geometry(self.stage,s);r=measures[2]/measures[2].sum()
        n=aggregate(self.task['joint'].batch([56])[0],s['factors'])
        row,_=evaluate_day(r,n,measures)
        self.assertEqual(row['time_nll_sum'],0.)
        self.assertEqual(row['time_top1_hits'],n.sum())
        empty=np.zeros_like(n);row,_=evaluate_day(r,empty,measures)
        self.assertEqual(row['events'],0);self.assertAlmostEqual(row['poisson_nll'],1.)

    def test_paired_initialization_and_temporal_input_causality(self):
        a=build(self.task,self.settings);b=build(self.task,self.settings)
        self.assertEqual(state_digest(a),state_digest(b))
        changed={**self.ctx,'events':self.ctx['events'].copy()}
        changed['events'].loc[changed['events'].day_index>=56,'energy_J']*=1000
        extras,audit=prepare_intraday(changed,self.task['stage'],self.task['train'])
        before=history_batch({k:v for k,v in self.stage['views'].items() if k in ('tx','ty','tz')},[56])
        after=history_batch(extras['intraday'],[56])
        for k in before:np.testing.assert_array_equal(before[k],after[k])
        self.assertEqual(audit['scales'],self.audit['scales'])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx,cls.task,cls.stage,cls.settings,cls.audit=make_fixture()
        cls.stats=fit_normalizers(cls.task['joint'],cls.task['train'],cls.stage['area'])

    def test_both_arms_resume_identically_and_final_epoch_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for arm in ('fine','multiscale'):
                train(root/(arm+'_full'),self.task,self.stage,self.settings,self.stats,'cpu',arm,{'test':True})
                with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):
                    train(root/(arm+'_resume'),self.task,self.stage,self.settings,self.stats,'cpu',arm,{'test':True},stop_after_epoch=1)
                train(root/(arm+'_resume'),self.task,self.stage,self.settings,self.stats,'cpu',arm,{'test':True})
                a=torch.load(root/(arm+'_full')/'last_model.pth',weights_only=True)
                b=torch.load(root/(arm+'_resume')/'last_model.pth',weights_only=True)
                for key in a['model']:torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
                with self.assertRaises(ValueError):
                    train(root/(arm+'_resume'),self.task,self.stage,self.settings,self.stats,'cpu',arm,{'test':False})
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):
                train(root/'final',self.task,self.stage,self.settings,self.stats,'cpu','fine',{},stop_after_epoch=2)
            train(root/'final',self.task,self.stage,self.settings,self.stats,'cpu','fine',{})
            self.assertTrue(completed(root/'final'))

    def test_cache_provenance_and_corruption_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ckpt=root/'model.pth';model=build(self.task,self.settings)
            torch.save({'model':model.state_dict()},ckpt)
            path=root/'field.npy'
            a=predict(ckpt,self.task,self.stage,self.settings,'cpu',path)
            b=_read_cache(path,self.task,ckpt,self.settings)
            np.testing.assert_array_equal(a,b);del a,b
            meta=read(path.with_suffix('.json'));meta['field_sha256']='corrupt';dump(path.with_suffix('.json'),meta)
            with self.assertRaises(ValueError):_read_cache(path,self.task,ckpt,self.settings)

    def test_real_audit_action_never_trains_or_infers(self):
        from ..run import main
        tasks=[]
        for p in ('A','B'):
            for s in (42,43,44):tasks.append({**self.task,'period':p,'seed':s})
        fixed=dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4)
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp);src=project/'output_6306_intraday_v1/session_main';src.mkdir(parents=True)
            for p in ('A','B'):dump(src/f'input_audit_{p}.json',self.audit)
            with patch('risk_6306_multiscale.source.load',return_value=(self.ctx,{'settings':fixed},tasks,{})), \
                 patch('risk_6306_multiscale.source.verify_intraday',return_value={}), \
                 patch('risk_6306_multiscale.run.run_frozen') as frozen, \
                 patch('risk_6306_multiscale.run.run_training') as training:
                main(['audit','--project',str(project),'--device','cpu'])
                frozen.assert_not_called();training.assert_not_called()
            self.assertTrue((project/'output_6306_multiscale_v1/session_main/audit.json').is_file())
            self.assertFalse((project/'output_6306_multiscale_v1/session_main/models').exists())
        torch.set_num_threads(1)

    def test_full_synthetic_pipeline_metrics_pairing_figures_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'smoke';smoke(out)
            m=pd.read_csv(out/'training/metrics.csv')
            self.assertEqual(m.scale.nunique(),9)
            self.assertTrue((m.events==2).all())
            self.assertTrue((m.days==9).all())
            pairs=pd.read_csv(out/'training/paired_deltas.csv');self.assertEqual(len(pairs),9)
            boot=pd.read_csv(out/'training/paired_block_intervals.csv')
            self.assertTrue((boot.unique_events==2).all())
            self.assertEqual(len(boot),9*5*3)
            events=pd.read_csv(out/'training/unique_events.csv');self.assertEqual(len(events),2)
            self.assertTrue(list((out/'training/figures').glob('*.png')))
            with zipfile.ZipFile(out/'multiscale_results.zip') as z:
                self.assertIn('training/metrics.csv',z.namelist())
                self.assertIn('RESULT_MANIFEST.json',z.namelist())
                self.assertFalse(any(n.endswith(('.pth','.npy','.npz')) for n in z.namelist()))
                manifest=__import__('json').loads(z.read('RESULT_MANIFEST.json'))
                import hashlib
                for name,digest in manifest.items():self.assertEqual(hashlib.sha256(z.read(name)).hexdigest(),digest)
            smoke(out)  # verified, read-only idempotent completion

    def test_output_and_synthetic_paths_protected(self):
        with self.assertRaises(ValueError):safe_output(Path('/project/data/new'),Path('/project'),[])
        with self.assertRaises(ValueError):smoke(Path('/project/output_6306_real'))


if __name__=='__main__':unittest.main()
