"""Synthetic scientific/recovery checks. No real experiment is trained here."""
import contextlib
import json
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from ._legacy.synthetic import fixture
from ._legacy._vendor.data import prepare_stage,history_batch
from ._legacy._vendor.model import fit_loss_stats,objective
from ._legacy._vendor.train import fit_run as original_fit
from ._legacy.common import state_digest,dump,sha,finish,setup,read_json,completed,environment
from ._legacy.baseline import check_run
from ._legacy.train import fit as old_independent_fit,predict as old_predict
from ._legacy.models import build_pair as old_pair
from ._legacy.metrics import consistency
from .features import build_aux,attach,load_reports
from .mining_source import clean_reports,to_world,face_distance,to_local
from .models import build_pair
from .train import fit,predict
from .reuse import check_structure
from .run import execute,safe_output,exclusive
from .report import contrasts,ARMS,METRICS


def reports_for(ctx):
    dates=pd.to_datetime(ctx['arr']['dates'])-pd.Timedelta(days=1)
    return pd.DataFrame([dict(source_row=i+2,date_raw=d.strftime('%y%m%d'),
        advance_m=1.,cumulative_m=20.+i,remaining_m=1000.-20.-i,production_opinion='正常生产')
        for i,d in enumerate(dates)])


def make_aux(ctx):
    clean,audit=clean_reports(reports_for(ctx));aux,lineage=build_aux(clean,ctx['arr'])
    return aux,lineage,clean,audit,dict(synthetic_only=True),{}


class JointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.ctx=fixture(70);cls.train=np.arange(10,32,3);cls.ev=np.arange(42,51)
        cls.stage=prepare_stage(cls.ctx,cls.train,4,3);cls.aux_info=make_aux(cls.ctx)
        cls.aug=attach(cls.stage,cls.aux_info[0],cls.train)
        cls.stats=fit_loss_stats(cls.stage,cls.train)
        cls.settings=dict(epochs=2,hidden=2,batch_size=64,lr=.001,weight_decay=.0001,threads=2)
        cls.weights=[.1,.3]

    def setUp(self):
        capture=contextlib.redirect_stdout(io.StringIO());capture.__enter__()
        self.addCleanup(capture.__exit__,None,None,None)

    def test_rotated_distance_matches_original_world_construction(self):
        u=np.array([-20.,50.,300.]);v=np.array([-30.,120.,400.]);world=to_world(u,v)
        uu,vv=to_local(*world)
        for a,b in zip(face_distance(u,v,80.),face_distance(uu,vv,80.)):
            np.testing.assert_allclose(a,b,atol=1e-7)
        # Correct transformed values differ sharply from accidentally rotating local coordinates again.
        bad=to_local(u,v);self.assertGreater(np.max(np.abs(bad[0]-u)),1e6)

    def test_next_day_latest_report_is_D_minus_2(self):
        aux,lineage,*_=self.aux_info
        for i in self.ev:
            self.assertEqual(pd.Timestamp(str(self.ctx['arr']['dates'][i]))-pd.Timestamp(lineage.iloc[i-1].report_date),pd.Timedelta(days=2))
        self.assertTrue((aux[:,:,~self.ctx['arr']['active_mask']]==0).all())

    def test_future_report_changes_cannot_affect_earlier_prediction_input(self):
        raw=reports_for(self.ctx);changed=raw.copy()
        changed.loc[changed.index>=42,'cumulative_m']=999.
        a,_=build_aux(clean_reports(raw)[0],self.ctx['arr'])
        b,_=build_aux(clean_reports(changed)[0],self.ctx['arr'])
        np.testing.assert_array_equal(a[:42],b[:42])

    def test_missing_and_duplicate_reports_are_masked_without_fill(self):
        raw=reports_for(self.ctx);raw=pd.concat([raw.drop(index=20),raw.iloc[[21]]],ignore_index=True)
        clean,_=clean_reports(raw);aux,lineage=build_aux(clean,self.ctx['arr'])
        self.assertEqual(aux[20].sum(),0);self.assertEqual(aux[21].sum(),0)
        self.assertEqual(int(lineage.iloc[22].position_valid),1)

    def test_advance_scaling_uses_training_history_only(self):
        aux=self.aux_info[0].copy();before=attach(self.stage,aux,self.train)
        aux[50:,0]=1e8;after=attach(self.stage,aux,self.train)
        self.assertEqual(before['audit'],after['audit'])
        np.testing.assert_array_equal(before['views']['aux'][:50],after['views']['aux'][:50])

    def test_pair_branch_and_backbone_identical_and_zero_init_preserves_predictions(self):
        old=old_pair(self.stage,self.stats,self.settings,42)
        new=build_pair(self.aug,self.stats,self.settings,42)
        self.assertEqual(state_digest(new[0].engineering),state_digest(new[1].engineering))
        self.assertEqual(state_digest(new[0].base,True),state_digest(new[1].base,True))
        for arm,o,n in zip(('common','independent'),old,new):
            a=old_predict(o,self.stage,self.ev,'cpu',3,arm)
            b=predict(n,self.aug,self.ev,'cpu',3,arm)
            for k in a:np.testing.assert_array_equal(a[k],b[k])

    def test_common_consistency_survives_nonzero_engineering_branch(self):
        common,_=build_pair(self.aug,self.stats,self.settings,42)
        torch.nn.init.normal_(common.engineering.out.weight,std=.2)
        result=predict(common,self.aug,self.ev,'cpu',3,'common')
        self.assertEqual(len(consistency(result,{})),28*len(self.ev))
        self.assertLess(max(x['relative_l1'] for x in consistency(result,{})),3e-6)

    def test_missing_branch_returns_zero_even_after_training(self):
        model=build_pair(self.aug,self.stats,self.settings,42)[0]
        torch.nn.init.normal_(model.engineering.out.weight,std=.5)
        x={k:torch.from_numpy(v) for k,v in history_batch(self.aug['views'],self.ev[:2]).items()}
        x['aux'].zero_();self.assertEqual(float(model.engineering(x['aux']).detach().abs().sum()),0)

    def test_gradients_reach_engineering_encoder_and_all_independent_heads(self):
        for arm,model in zip(('common','independent'),build_pair(self.aug,self.stats,self.settings,42)):
            x={k:torch.from_numpy(v) for k,v in history_batch(self.aug['views'],self.train).items()}
            y={k:torch.from_numpy(v[self.train]) for k,v in self.aug['labels'].items()}
            masks={k:torch.as_tensor(v) for k,v in self.stage['masks'].items()}
            opt=torch.optim.AdamW(model.parameters(),lr=.01)
            for step in range(2):
                opt.zero_grad();loss,_=objective(model(x),y,masks,self.stats,*self.weights);loss.backward()
                self.assertTrue(torch.isfinite(loss));self.assertGreater(float(model.engineering.out.weight.grad.abs().sum()),0)
                if step==1:self.assertGreater(float(model.engineering.gates.weight.grad.abs().sum()),0)
                opt.step()
            if arm=='independent':
                for head in model.base.heads.values():self.assertGreater(float(head.weight.grad.abs().sum()),0)

    def test_resume_identical_and_changed_inputs_or_checkpoint_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);args=(self.aug,self.train,self.ev,43,self.weights,self.settings,'cpu','common',{})
            full,_,_=fit(root/'full',*args)
            with self.assertRaisesRegex(RuntimeError,'SYNTHETIC_INTERRUPTION'):fit(root/'resume',*args,_stop_after_epoch=1)
            resumed,_,_=fit(root/'resume',*args)
            for k in full:np.testing.assert_array_equal(full[k],resumed[k])
            self.assertTrue(fit(root/'resume',*args)[2])
            with self.assertRaises(ValueError):fit(root/'resume',self.aug,self.train,self.ev,43,self.weights,
                {**self.settings,'lr':.02},'cpu','common',{})
            with (root/'resume'/'last_model.pth').open('ab') as f:f.write(b'TAMPER')
            with self.assertRaises(ValueError):fit(root/'resume',*args)

    def test_micro_refit_exactly_matches_original_training(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for arm in ('common','independent'):
                old,_,_=old_independent_fit(root/(arm+'_old'),self.stage,self.train,self.ev,42,self.weights,self.settings,'cpu',arm,{})
                new,_,_=fit(root/(arm+'_new'),self.stage,self.train,self.ev,42,self.weights,self.settings,'cpu',arm,{},mode='micro')
                for k in old:np.testing.assert_array_equal(old[k],new[k])

    def test_interaction_arithmetic_and_complete_four_cell_enforcement(self):
        rows=[dict(period='A',seed=42,arm=a,**{m:float(v) for m in METRICS})
              for a,v in zip(ARMS,[1,2,4,3])]
        paired,summary=contrasts(rows)
        v=paired[(paired.contrast=='interaction')&(paired.metric=='cell_AP')].iloc[0]
        self.assertEqual(v.delta,2.)
        v=paired[(paired.contrast=='interaction')&(paired.metric=='cell_brier')].iloc[0]
        self.assertEqual(v.signed_advantage,-2.)
        with self.assertRaises(ValueError):contrasts(rows[:-1])

    def test_lock_and_output_protection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(ValueError):safe_output(root/'data'/'out',root,root/'b',root/'s',root/'t',root/'reports'/'raw.csv')
            with exclusive(root/'result'):
                with self.assertRaises(ValueError):
                    with exclusive(root/'result'):pass
            with exclusive(root/'result'):pass

    def test_missing_event_metrics_remain_missing(self):
        rows=[dict(period='A',seed=42,arm=a,**{m:None for m in METRICS}) for a in ARMS]
        paired,summary=contrasts(rows)
        self.assertTrue(paired.delta.isna().all());self.assertTrue((summary.seeds==0).all())

    def test_report_provenance_and_tamper_checks(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'reports_raw.csv';raw=reports_for(self.ctx);raw.to_csv(p,index=False)
            dump(p.parent/'source.json',dict(records=len(raw),reports_sha256=sha(p)))
            clean,*_=load_reports(p);self.assertEqual(len(clean),len(raw))
            with p.open('a') as f:f.write('tamper')
            with self.assertRaises(ValueError):load_reports(p)

    def test_complete_24_cell_reuse_pipeline_archive_and_idempotence(self):
        from .reuse import LEGACY
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);baseline=root/'baseline';structure=root/'structure';out=root/'result'
            settings={**self.settings,'epochs':15}
            protocol=dict(settings=settings,seeds=[42,43,44],implementation={})
            tasks=[];fingerprints={}
            for period in ('A','B'):
                ev=self.ev if period=='A' else np.arange(56,65)
                for seed in (42,43,44):
                    folder=baseline/'models'/f'{period}_six_seed{seed}'
                    original_fit(folder,self.stage,self.train,ev,seed,self.weights,protocol,'cpu',settings)
                    cfg,_,_=check_run(folder,self.stage,self.train,ev,seed,self.weights,protocol)
                    tasks.append(dict(period=period,seed=seed,folder=folder,stage=self.stage,
                        train=self.train,ev=ev,weights=self.weights,common_cfg=cfg))
                    for n in ('completed.json','last_model.pth','predictions.npz','run_config.json'):
                        fingerprints[str(folder/n)]=sha(folder/n)
            spec=dict(baseline=str(baseline),baseline_fingerprints=fingerprints,
                implementation={n:sha(LEGACY/n) for n in ['common.py','models.py','train.py','metrics.py',
                    '_vendor/data.py','_vendor/model.py','_vendor/geometry.py','_vendor/evaluate.py']},
                common_policy='reuse',primary_time_source='tx',settings=settings)
            setup(structure,spec)
            for task in tasks:
                old_independent_fit(structure/'models'/f"{task['period']}_independent_seed{task['seed']}",
                    self.stage,self.train,task['ev'],task['seed'],self.weights,settings,'cpu','independent',
                    dict(period=task['period'],spec=spec))
            finish(structure)
            info,h,issues=check_structure(structure,baseline,tasks,'cpu');fingerprints.update(h)
            self.assertEqual(issues,[])
            # New synthetic integration uses the same 15-epoch recipe as synthetic old models.
            execute(self.ctx,protocol,tasks,baseline,structure,info,fingerprints,self.aux_info,out,'run','cpu','reuse')
            self.assertTrue(completed(out));metrics=pd.read_csv(out/'metrics.csv')
            self.assertEqual(len(metrics),24);self.assertEqual(len(pd.read_csv(out/'time_head_metrics.csv')),72)
            summary=read_json(out/'SUMMARY.json');self.assertEqual(summary['counts']['new_fits'],12)
            self.assertEqual(summary['counts']['old_models_reused'],12)
            self.assertEqual(len(pd.read_csv(out/'parameter_counts.csv')),24)
            with zipfile.ZipFile(out/'engineering_joint_results.zip') as z:
                self.assertIn('REPORT.md',z.namelist());self.assertIn('ARCHIVE_MANIFEST.json',z.namelist())
                self.assertFalse(any(n.endswith(('.npz','.pth')) for n in z.namelist()))
                for n,digest in json.loads(z.read('ARCHIVE_MANIFEST.json')).items():
                    import hashlib
                    self.assertEqual(hashlib.sha256(z.read(n)).hexdigest(),digest)
            digest=sha(out/'completed.json')
            execute(self.ctx,protocol,tasks,baseline,structure,info,fingerprints,self.aux_info,out,'run','cpu','reuse')
            self.assertEqual(digest,sha(out/'completed.json'))
            # A different runtime must not be silently reused.
            with self.assertRaises(ValueError):check_structure(structure,baseline,tasks,'cuda')


if __name__=='__main__':unittest.main()
