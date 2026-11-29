from pathlib import Path
import tempfile,unittest
import numpy as np
import torch
from bootstrap08 import setup
ROOT=setup()
from common import load_json,atomic_json,read_checkpoint
from data import Catalog,DailyDataset,fit_scaler
from engine import make_model,loader
from core08 import forward_with_rate,nll_parts,initial_state,update_selection,stop_training,train_one08,select_architecture
from operating08 import select_threshold,daily_metrics,binary_metrics

class OperatingTest(unittest.TestCase):
    def test_ap_not_precision_or_trapezoid(self):
        y=np.array([0]*9+[1]);mu=np.full(10,.1);s=select_threshold(y,mu);m=daily_metrics(y,mu,s['threshold_mu'])
        self.assertAlmostEqual(m['day_AP'],.1);self.assertAlmostEqual(m['day_PR_AUC_trapezoid'],.55)
        self.assertEqual((m['TP'],m['FP'],m['FN']),(1,9,0));self.assertAlmostEqual(m['F1'],2/11)
    def test_threshold_uses_validation_then_frozen(self):
        s=select_threshold([0,0,1,1],[.1,.2,.3,.4]);self.assertEqual(s['threshold_mu'],.3)
        m=binary_metrics([0,1,1,0],[.4,.1,.5,.2],s['threshold_mu'])
        self.assertEqual((m['TP'],m['FP'],m['FN'],m['TN']),(1,1,1,1))
    def test_no_positive_and_probability_saturation(self):
        s=select_threshold([0,0],[1,1]);self.assertGreater(s['threshold_mu'],1)
        self.assertEqual(s['validation']['FP'],0)
        # 大mu的p_any均饱和为1，仍按原始mu正确排名。
        self.assertEqual(daily_metrics([0,1],[100,200],150)['day_AP'],1)
    def test_nll_decomposition(self):
        mu=torch.tensor([[2.,3.,4.,.1]],dtype=torch.float64);q=torch.tensor([.2,.8],dtype=torch.float64)
        lam=mu[:,:,None]*q;y=torch.tensor([[[1,0],[0,2],[0,0],[1,0]]],dtype=torch.float64)
        joint,daily,space,_=nll_parts(lam,mu,y)
        self.assertTrue(torch.allclose(joint,mu-(y*lam.log()).sum(-1)))
        self.assertTrue(torch.allclose(joint,daily+space))
        with self.assertRaises(ValueError):nll_parts(lam,mu*2,y)
    def test_two_selectors_and_stopping(self):
        s=initial_state();self.assertEqual(set(update_selection(s,{'overall_loss':2.,'joint_nll_band3':1.},1,0)),{'high','overall'})
        self.assertEqual(update_selection(s,{'overall_loss':1.,'joint_nll_band3':2.},2,0),['overall'])
        s['epoch']=2;cfg={'epochs':5,'min_epochs':2,'patience':1}
        self.assertFalse(stop_training(s,cfg));update_selection(s,{'overall_loss':3.,'joint_nll_band3':3.},3,0);s['epoch']=3
        self.assertTrue(stop_training(s,cfg));self.assertEqual(s['best_epoch'],{'overall':2,'high':1})
    def test_architecture_balanced_seeds(self):
        with tempfile.TemporaryDirectory() as tmp:
            jobs=[]
            for k,s in [('A',42),('B',42),('B',43)]:
                p=Path(tmp)/f'{k}{s}';jobs.append(p);atomic_json(p/'completed.json',{'identity':'x','model':k,'seed':s,'best_validation':{'high':1.,'overall':1.}})
            with self.assertRaises(ValueError):select_architecture(jobs,'x')

class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);cls.cfg=load_json(ROOT/'stage06_models/config.json')
        cls.cfg.update(hidden_channels=2,batch_size=1,epochs=2,min_epochs=2,patience=1,min_delta=1e-7,checkpoint_every_batches=1)
        cls.cat=Catalog(ROOT,cls.cfg);splits=cls.cat.target_days();cls.splits={}
        for k in ['train','validation']:
            ds=splits[k];he=next(d for d in ds if (cls.cat.group(d).band==3).any());cls.splits[k]=sorted(set([ds[0],he]))
        cls.scaler=fit_scaler(cls.cat,cls.splits['train']);cls.device=torch.device('cpu')
    def test_forward_hook_preserves_all_architectures(self):
        batch=next(iter(loader(DailyDataset(self.cat,self.splits['train'][:1],self.scaler),1)))
        for k in ['A','B','C']:
            model=make_model(self.cat,self.cfg,self.scaler,k,42,self.device);model.eval()
            with torch.no_grad():
                plain=model(batch);lam,mu=forward_with_rate(model,batch)
                self.assertTrue(torch.equal(plain,lam));nll_parts(lam,mu,batch['target'])
            self.assertEqual(len(model.rate_head._forward_hooks),0)
    def test_interrupted_resume_matches_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=Path(tmp)/'a';b=Path(tmp)/'b'
            train_one08(self.cat,self.splits,self.scaler,self.cfg,a,'B',42,'test',self.device)
            r=train_one08(self.cat,self.splits,self.scaler,self.cfg,b,'B',42,'test',self.device,max_steps=1)
            self.assertTrue(r['interrupted_for_test'])
            train_one08(self.cat,self.splits,self.scaler,self.cfg,b,'B',42,'test',self.device)
            x=read_checkpoint(a/'models/B_seed42/last.pt');y=read_checkpoint(b/'models/B_seed42/last.pt')
            for key in x['model']:self.assertTrue(torch.equal(x['model'][key],y['model'][key]),key)
            self.assertEqual(x['state']['history'],y['state']['history'])
            with self.assertRaises(ValueError):train_one08(self.cat,self.splits,self.scaler,self.cfg,b,'B',42,'wrong',self.device)

if __name__=='__main__':unittest.main()
