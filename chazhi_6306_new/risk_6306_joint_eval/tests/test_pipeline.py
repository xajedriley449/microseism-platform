import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from .._frozen._snapshot._legacy.synthetic import fixture
from .._frozen._snapshot._legacy._vendor.data import prepare_stage,history_batch
from .._frozen.joint import make_joint_counts
from .._frozen.train import build_model
from ..adapter import infer,dump,resolve
from ..evaluate import evaluate_task,sparse_sum
from ..report import aggregate,case_figures,archive
class PipelineTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  torch.set_num_threads(1);cls.ctx=fixture(90);cls.settings=dict(hidden=2,threads=1,batch_size=3,epochs=1,lr=.001,weight_decay=.0001);cls.train=np.arange(10,50);cls.stage=prepare_stage(cls.ctx,cls.train,4,3)
  ny,nx=cls.stage['area'].shape;cls.stage['views']['aux']=np.zeros((90,7,ny,nx),np.float32);cls.joint=make_joint_counts(cls.ctx,cls.stage)
 def task(self,period='A',seed=42):
  return dict(period=period,seed=seed,stage=self.stage,joint=self.joint,train=self.train,ev=np.arange(56,60) if period=='A' else np.arange(63,67))
 def make_model_files(self,root,task):
  task['checkpoints']={};task['caches']={}
  for arm in ('projection','direct4d'):
   model=build_model(task['stage'],self.settings,task['seed'],task['train'],'engineering');model.eval();path=root/(arm+'.pth');torch.save(dict(model=model.state_dict()),path);task['checkpoints'][arm]=path;outputs={}
   with torch.no_grad():
    for start in range(0,len(task['ev']),3):
     ids=task['ev'][start:start+3];pred=model({k:torch.from_numpy(v) for k,v in history_batch(task['stage']['views'],ids).items()})
     for k,v in pred.items():outputs.setdefault(k,[]).append(v.numpy())
   outputs={k:np.concatenate(v) for k,v in outputs.items()};outputs['ids']=task['ev'];cache=root/(arm+'.npz');np.savez_compressed(cache,**outputs);task['caches'][arm]=cache
 def test_actual_checkpoint_replay_and_resume(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);task=self.task();self.make_model_files(root,task);f,errors=infer(task,'projection',self.settings,'cpu',root/'fields.npy');self.assertEqual(f.shape,(4,*self.joint.shape));self.assertTrue(max(errors.values())<1e-6)
   g,_=infer(task,'projection',self.settings,'cpu',root/'fields.npy');np.testing.assert_array_equal(f,g);del f,g
   m=root/'fields.json';obj=__import__('json').loads(m.read_text());obj['field_sha256']='bad';dump(m,obj)
   with self.assertRaises(ValueError):infer(task,'projection',self.settings,'cpu',root/'fields.npy')
 def test_changed_reference_predictions_rejected(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);task=self.task();self.make_model_files(root,task);c=task['caches']['projection']
   with np.load(c) as z:old={k:z[k].copy() for k in z.files}
   old['xy']+=1;np.savez_compressed(c,**old)
   with self.assertRaises(AssertionError):infer(task,'projection',self.settings,'cpu',root/'bad.npy')
 def test_recent_counts_exclude_future(self):
  day=56;a=sparse_sum(self.joint,np.arange(day-10,day));sel=(self.joint.coordinates[:,0]>=day-10)&(self.joint.coordinates[:,0]<day);self.assertEqual(a.sum(),self.joint.counts[sel].sum());self.assertFalse(day in np.arange(day-10,day))
 def test_fixed_paths_no_latest_search(self):
  self.assertTrue(str(resolve(Path('/project'),{})['source']).endswith('session_20261101_083443_739680'))
 def test_complete_synthetic_report_pipeline(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp)
   for period in ('A','B'):
    for seed in (42,43,44):
     t=self.task(period,seed);folder=out/'tasks'/f'{period}_seed{seed}';folder.mkdir(parents=True);self.make_model_files(folder,t);fields={}
     for arm in ('projection','direct4d'):fields[arm],_=infer(t,arm,self.settings,'cpu',out/'field_cache'/f'{period}{seed}{arm}.npy')
     evaluate_task(self.ctx,t,fields,folder)
     if seed==42:case_figures(self.ctx,t,fields,folder/'event_cases')
     del fields
   aggregate(out);archive(out)
   import pandas as pd
   m=pd.read_csv(out/'metrics.csv');self.assertEqual(len(m),84);self.assertTrue((m.events==1).all());self.assertTrue((out/'joint_eval_results.zip').is_file())
   details=pd.read_csv(out/'event_details.csv');self.assertFalse(details.event_id.isna().any());self.assertEqual(details.event_id.nunique(),2);self.assertEqual(len(list(out.glob('tasks/*/event_cases/*.png'))),4)
