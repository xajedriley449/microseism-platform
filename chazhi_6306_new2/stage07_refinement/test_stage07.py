"""小型确定性测试：检验时序边界、质量守恒、断点继承与投影语义。"""
from pathlib import Path
import tempfile,unittest,copy
import numpy as np
import pandas as pd
import torch
from bootstrap import setup
setup()
from common import save_checkpoint,read_checkpoint,atomic_json,sha
from rate_models import HistoryFeatures,select_rate_pack,predict_rates,replace_rates,RecentKDE
from workflow import import_checkpoint,check_checkpoint
from rendering import projected,color_limits,key_indices,gallery_html

class TinyCatalog:
    def __init__(self):
        self.empty=pd.DataFrame({'band':[]});self.shape=(2,3,4);self.V=24
        self.domain={'cell_xyz_m':[50,50,50]};self.groups={};self.catalog_counts={}
        for i,d in enumerate(pd.date_range('2020-01-01',periods=30)):
            bands=[0]*(i%3)+[1]*(i%2)+([3] if i%7==0 else [])
            self.groups[d]=pd.DataFrame({'band':bands});self.catalog_counts[d]=len(bands)
    def group(self,d):return self.groups.get(pd.Timestamp(d),self.empty)
    def monitoring(self,d):return 'unknown'
    def target(self,d):
        a=np.zeros((4,*self.shape));g=self.group(d)
        for c in g.band.to_numpy(int):a[c,1,1,1]+=1
        return a

class Stage07Tests(unittest.TestCase):
    def test_history_excludes_target_and_future(self):
        cat=TinyCatalog();day=pd.Timestamp('2020-01-15');before=HistoryFeatures(cat).one(day)
        for d in [day,day+pd.Timedelta(days=1)]:cat.groups[d]=pd.DataFrame({'band':[3]*999});cat.catalog_counts[d]=999
        after=HistoryFeatures(cat).one(day)
        np.testing.assert_array_equal(before[0],after[0]);np.testing.assert_array_equal(before[1],after[1])
        cat.groups[day-pd.Timedelta(days=1)]=pd.DataFrame({'band':[3]*99})
        self.assertFalse(np.array_equal(before[0],HistoryFeatures(cat).one(day)[0]))
    def test_fit_and_selection_never_access_test(self):
        cat=TinyCatalog();train=list(pd.date_range('2020-01-08',periods=10));val=list(pd.date_range('2020-01-18',periods=4))
        class Guard(HistoryFeatures):
            def counts(self,day):
                if pd.Timestamp(day)>val[-1]:raise AssertionError('accessed test')
                return super().counts(day)
        f=Guard(cat);neural=np.ones((2,len(val),4))*.5
        a=select_rate_pack(f,train,val,neural,[1.]);cat.groups[pd.Timestamp('2020-01-25')]=pd.DataFrame({'band':[3]*999})
        b=select_rate_pack(Guard(cat),train,val,neural,[1.]);self.assertEqual(a,b)
        self.assertFalse(a['uses_test_to_fit_or_select']);self.assertEqual(a['bands'][2]['selected'],'train_mean')
        self.assertTrue(np.isfinite(predict_rates(a,f,val,neural[0])).all())
    def test_rate_replacement_preserves_q_and_mass(self):
        rng=np.random.default_rng(7);a=rng.uniform(.001,1,(3,4,24));mu=rng.uniform(.01,100,(3,4));b=replace_rates(a,mu)
        np.testing.assert_allclose(b.sum(-1),mu,rtol=2e-7)
        np.testing.assert_allclose(b/b.sum(-1,keepdims=True),a/a.sum(-1,keepdims=True),rtol=3e-7)
        for i in range(3):
            for c in range(4):np.testing.assert_array_equal(np.argsort(a[i,c]),np.argsort(b[i,c]))
    def test_rate_zero_mass_rejected(self):
        with self.assertRaises(ValueError):replace_rates(np.zeros((4,8)),np.ones(4))
    def test_projections_preserve_counts_and_location(self):
        a=np.zeros((4,2,3,4));a[3,1,2,3]=2
        xy,xz,yz=projected(a)
        self.assertEqual(xy[3,2,3],2);self.assertEqual(xz[3,1,3],2);self.assertEqual(yz[3,1,2],2)
        for v in [xy,xz,yz]:self.assertEqual(v.sum(),2)
        self.assertAlmostEqual(-np.expm1(-xy[3,2,3]),1-np.exp(-2))
    def test_color_limits_use_validation_only(self):
        cat=TinyCatalog()
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'v.npy';np.save(p,np.ones((2,4,24),np.float32)*.1);a=color_limits(p,cat)
            np.save(Path(td)/'test.npy',np.ones((2,4,24))*1e6);b=color_limits(p,cat)
            self.assertEqual(a,b);self.assertAlmostEqual(a['probability_vmax'][0],1-np.exp(-.2),places=7)
    def test_kde_normalizes_and_uses_past(self):
        cat=TinyCatalog();train=list(pd.date_range('2020-01-08',periods=10));kde=RecentKDE(cat,train)
        day=pd.Timestamp('2020-01-22');a=kde.predict(day,{'sigma_m_by_band':[50]*4})
        cat.groups[day]=pd.DataFrame({'band':[3]*999});b=kde.predict(day,{'sigma_m_by_band':[50]*4})
        np.testing.assert_array_equal(a,b);self.assertTrue(np.isfinite(a).all())
        _,recent=kde.count.one(day);np.testing.assert_allclose(a.sum((1,2,3)),np.maximum((recent+kde.mean)/8,1e-9),rtol=2e-7)
    def test_case_selection_is_calendar_based(self):
        cat=TinyCatalog();days=list(pd.date_range('2020-01-08',periods=10));ids,high=key_indices(cat,days,3)
        self.assertTrue(high<=set(ids));self.assertIn(0,ids);self.assertIn(9,ids)
        rendered=gallery_html([{'day':'2020-01-08','high':True,'key':True,'daily':'a.png','bands':'b.png','voxels':'c.png'}],'SMOKE')
        self.assertIn('a.png',rendered);self.assertIn('SMOKE',rendered)
    def test_checkpoint_inherits_optimizer_rng_without_source_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            src=Path(td)/'source';src.mkdir();dst=Path(td)/'dest'
            m=torch.nn.Linear(1,1);opt=torch.optim.AdamW(m.parameters());m(torch.ones(1,1)).sum().backward();opt.step()
            last={'identity':'parent','kind':'B','seed':42,'model':m.state_dict(),'optimizer':opt.state_dict(),'cpu_rng':torch.get_rng_state(),
                  'state':{'epoch':1,'next_batch':0,'history':[{'epoch':1}],'best_validation':.2}}
            save_checkpoint(src/'last.pt',last);save_checkpoint(src/'best.pt',{'identity':'parent','kind':'B','seed':42,'model':m.state_dict()})
            atomic_json(src/'completed.json',{'identity':'parent','model':'B','seed':42,'best_sha256':sha(src/'best.pt'),'epochs_completed':1,'training_seconds_excluding_validation':2.})
            before={p.name:sha(p) for p in src.iterdir()};import_checkpoint(src,dst,'child','parent',42);copied=read_checkpoint(dst/'last.pt')
            self.assertEqual(copied['identity'],'child');self.assertEqual(copied['state'],last['state'])
            self.assertTrue(torch.equal(copied['cpu_rng'],last['cpu_rng']))
            for key,item in copied['optimizer']['state'].items():
                for name,val in item.items():self.assertTrue(torch.equal(val,last['optimizer']['state'][key][name]))
            self.assertEqual(before,{p.name:sha(p) for p in src.iterdir()})
            import_checkpoint(src,dst,'child','parent',42)
            with self.assertRaises(ValueError):check_checkpoint(src,'wrong',42)

if __name__=='__main__':unittest.main()
