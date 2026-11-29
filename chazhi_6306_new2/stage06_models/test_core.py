"""小网格上的数据因果性、集合不变性、计数守恒与中断恢复验证。"""
from pathlib import Path
import copy,tempfile,unittest
import numpy as np
import pandas as pd
import torch
from common import load_json,read_checkpoint
from data import Catalog,voxel_indices,fit_scaler,DailyDataset,AuxiliaryProvider,collate
from model import ForecastModel,EventSetEncoder,projections,forecast_loss
from engine import train_one
from metrics import tie_coverage,safe_ap

def config():
    c=load_json(Path(__file__).with_name('config.json'))
    c.update(history_days=2,split_gap_days=2,hidden_channels=4,epochs=2,patience=3,batch_size=2,checkpoint_every_batches=1,device='cpu',seeds=[42],auxiliary='none')
    return c

class TinyCatalog(Catalog):
    def __init__(self,root):
        self.root=Path(root);self.cfg=config();self.shape=(4,6,8);self.coarse=(2,3,4);self.V=192
        self.domain={'min_xyz_m':[0,0,0],'max_xyz_m':[400,300,200],'cell_xyz_m':[50,50,50],'shape_xyz':[8,6,4]}
        self.start=pd.Timestamp('2021-01-01');self.end=pd.Timestamp('2021-01-20');self.calendar=pd.date_range(self.start,self.end);rows=[]
        for n,d in enumerate(self.calendar):
            for j in range(n%4):
                ix=(n+j)%8;iy=(2*n+j)%6;iz=(n+j)%4;band=(n+j)%4
                rows.append(dict(event_id=f'{n}-{j}',source_row=n*4+j,day=d,local_x_m=ix*50+13.1,local_y_m=iy*50+23.8,z_m=iz*50+11.3,
                  energy_j=10**(2+band),band=band,ix_new=ix,iy_new=iy,iz_new=iz,inside=True,flat_id=ix+8*(iy+6*iz)))
        self.events=pd.DataFrame(rows);self.groups={d:g for d,g in self.events.groupby('day')};self.empty=self.events.iloc[:0];self.catalog_counts=self.events.groupby('day').size();self.status={d:'unknown' for d in self.calendar}

class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.cat=TinyCatalog(self.root)
        self.splits={'train':list(pd.date_range('2021-01-04','2021-01-09')),'validation':list(pd.date_range('2021-01-12','2021-01-13')),'test':list(pd.date_range('2021-01-16','2021-01-18'))}
        self.scaler=fit_scaler(self.cat,self.splits['train'])
    def batch(self):return collate([DailyDataset(self.cat,self.splits['train'],self.scaler)[i] for i in [0,1]])
    def test_boundaries_never_clip_outside_events(self):
        idx,inside=voxel_indices([[0,0,0],[400,300,200],[400.001,20,20],[-.001,20,20],[np.nan,20,20]],self.cat.domain)
        self.assertEqual(inside.tolist(),[True,True,False,False,False]);self.assertEqual(idx[1].tolist(),[7,5,3]);self.assertTrue((idx[~inside]==-1).all())
    def test_band_thresholds_and_grid_energy_conservation(self):
        self.assertEqual(np.searchsorted([1e3,1e4,1e5],[0,999,1e3,9999,1e4,1e5],side='right').tolist(),[0,0,1,1,2,3])
        for day in self.cat.calendar:
            g=self.cat.group(day);a=self.cat.raw_grid(day)
            self.assertEqual(int(a[:4].sum()),len(g));self.assertAlmostEqual(float(a[4:].sum()),float(g.energy_j.sum()))
    def test_invalid_monitoring_blanks_history_without_marking_valid(self):
        d=pd.Timestamp('2021-01-04');self.cat.status[d]='invalid';self.assertEqual(float(self.cat.raw_grid(d).sum()),0)
        x=DailyDataset(self.cat,[d+pd.Timedelta(days=1)],self.scaler)[0]
        self.assertEqual(len(x['sets'][-1]),0);self.assertEqual(x['flags'][-1].tolist(),[1,0,1])
    def test_scaler_ignores_future_extremes(self):
        for day in self.cat.groups:
            if day>max(self.splits['train']):self.cat.groups[day]=self.cat.groups[day].assign(energy_j=1e30)
        self.assertEqual(self.scaler,fit_scaler(self.cat,self.splits['train']))
        self.assertEqual(self.scaler['fit_history_latest'],'2021-01-08')
    def test_target_events_do_not_enter_inputs(self):
        day=self.splits['train'][0];a=DailyDataset(self.cat,[day],self.scaler)[0]
        self.cat.groups[day]=self.cat.groups[day].assign(energy_j=1e20)
        b=DailyDataset(self.cat,[day],self.scaler)[0]
        np.testing.assert_array_equal(a['grid'],b['grid']);np.testing.assert_array_equal(a['global'],b['global'])
        for x,y in zip(a['sets'],b['sets']):np.testing.assert_array_equal(x,y)
    def test_temporal_split_gap(self):
        self.cat.cfg.update(train_end='2021-01-09',validation_end='2021-01-14')
        splits=self.cat.target_days()
        self.assertEqual(splits['validation'][0],pd.Timestamp('2021-01-12'));self.assertEqual(splits['test'][0],pd.Timestamp('2021-01-17'))
        self.assertGreater(splits['validation'][0]-pd.Timedelta(days=2),max(splits['train']))
        self.assertEqual(max(splits['test']),pd.Timestamp('2021-01-19'))
    def test_unverified_days_are_not_in_verified_only(self):
        self.cat.cfg.update(train_end='2021-01-09',validation_end='2021-01-14',label_policy='verified_only')
        with self.assertRaisesRegex(ValueError,'没有有效目标日'):self.cat.target_days()
    def test_event_encoder_order_padding_and_empty_sets(self):
        torch.manual_seed(17);m=EventSetEncoder(4,self.cat.coarse).eval();x=torch.randn(2,7,11);idx=torch.randint(0,24,(2,7));mask=torch.ones(2,7,dtype=torch.bool)
        expected=m(x,idx,mask);perm=torch.tensor([5,1,6,3,0,4,2]);actual=m(x[:,perm],idx[:,perm],mask[:,perm]);torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)
        more=m(torch.cat([x,torch.randn(2,3,11)*100],1),torch.cat([idx,torch.zeros(2,3,dtype=torch.long)],1),torch.cat([mask,torch.zeros(2,3,dtype=torch.bool)],1));torch.testing.assert_close(more,expected)
        empty=m(x,idx,mask&False);self.assertTrue(torch.isfinite(empty).all())
    def test_collate_keeps_all_events(self):
        ds=DailyDataset(self.cat,self.splits['train'],self.scaler);items=[ds[i] for i in range(len(ds))];b=collate(items)
        self.assertEqual(int(b['event_mask'].sum()),sum(len(s) for item in items for s in item['sets']))
        self.assertEqual(b['event_mask'].shape[-1],max(len(s) for item in items for s in item['sets']))
    def test_model_output_positive_projection_mass_and_gradients(self):
        b=self.batch();cfg=self.cat.cfg
        for kind in 'ABC':
            m=ForecastModel(kind,self.cat.shape,4,self.scaler['mean_daily_counts']);o=torch.optim.Adam(m.parameters(),lr=.01)
            for _ in range(3):
                o.zero_grad();lam=m(b);loss=forecast_loss(lam,b['target'],self.scaler['mean_daily_counts'],cfg);loss.backward();o.step()
            self.assertEqual(tuple(lam.shape),(2,4,4,6,8));self.assertTrue((lam>0).all());self.assertTrue(torch.isfinite(loss))
            for view in projections(lam).values():torch.testing.assert_close(view.flatten(2).sum(2),lam.flatten(2).sum(2))
            branches=['grid_encoder'] if kind=='A' else ['set_encoder'] if kind=='B' else ['grid_encoder','set_encoder']
            for branch in branches:self.assertGreater(sum(float(p.grad.abs().sum()) for p in getattr(m,branch).parameters() if p.grad is not None),0)
    def test_set_model_does_not_use_grid_values(self):
        b=self.batch();m=ForecastModel('B',self.cat.shape,4,self.scaler['mean_daily_counts'])
        with torch.no_grad():m.spatial_head.weight.fill_(.2);m.rate_head[-1].weight.fill_(.1)
        expected=m(b);b['grid']=torch.randn_like(b['grid'])*100;torch.testing.assert_close(m(b),expected)
    def test_common_initialization_identical(self):
        models=[ForecastModel(k,self.cat.shape,4,self.scaler['mean_daily_counts'],seed=81) for k in 'ABC']
        for name in ['common','temporal','refine','spatial_head','rate_head']:
            for key,p in getattr(models[0],name).state_dict().items():
                for m in models[1:]:torch.testing.assert_close(p,getattr(m,name).state_dict()[key],atol=0,rtol=0)
    def test_coverage_ties_are_unbiased_and_ap_empty_is_undefined(self):
        cov,lo,hi=tie_coverage(np.ones(100),[1,1],5);np.testing.assert_allclose(cov,[.05,.05]);self.assertEqual(lo.tolist(),[1,1]);self.assertEqual(hi.tolist(),[100,100])
        cov,_,_=tie_coverage([3,2,1],[3,1],1);np.testing.assert_equal(cov,[1,0]);self.assertIsNone(safe_ap([0,0],[.9,.1]))
    def test_future_mining_report_is_unavailable(self):
        self.cat.cfg['auxiliary']='M';p=self.root/'stage06_models/inputs';p.mkdir(parents=True)
        pd.DataFrame([dict(source_day='2021-01-03',face_u_m=150,v_min_m=0,v_max_m=300,available_at='2021-01-05T01:00:00+08:00',position_valid=True,source='test')]).to_csv(p/'mining_positions.csv',index=False)
        a=AuxiliaryProvider(self.cat);self.assertEqual(a.mining(pd.Timestamp('2021-01-04')).sum(),0)
        a.positions[pd.Timestamp('2021-01-03')]['available_at']=pd.Timestamp('2021-01-04T08:00:00+08:00')
        self.assertTrue((a.mining(pd.Timestamp('2021-01-04'))[2]==1).all());self.assertEqual(a.mining(pd.Timestamp('2021-01-05')).sum(),0)
    def test_batch_checkpoint_resume_matches_uninterrupted_weights(self):
        cfg=self.cat.cfg;device=torch.device('cpu')
        full=self.root/'full';resumed=self.root/'resumed'
        train_one(self.cat,self.splits,self.scaler,cfg,full,'C',42,'test',device)
        interrupted=train_one(self.cat,self.splits,self.scaler,cfg,resumed,'C',42,'test',device,max_steps=1);self.assertTrue(interrupted['interrupted_for_test'])
        train_one(self.cat,self.splits,self.scaler,cfg,resumed,'C',42,'test',device)
        a=read_checkpoint(full/'C_seed42/last.pt');b=read_checkpoint(resumed/'C_seed42/last.pt')
        self.assertEqual(a['state']['updates'],b['state']['updates']);self.assertEqual(a['state']['history'],b['state']['history'])
        for k,v in a['model'].items():torch.testing.assert_close(v,b['model'][k],atol=0,rtol=0)
        with self.assertRaisesRegex(ValueError,'身份'):train_one(self.cat,self.splits,self.scaler,cfg,resumed,'C',42,'wrong',device)

if __name__=='__main__':unittest.main()
