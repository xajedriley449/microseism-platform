"""Synthetic scientific invariants; never load or train on the user's catalogue."""
import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
import torch
from .data import (HISTORY,history_batch,inner_split,make_labels,prepare_stage,time_bins,
                   select_period,sha,read_json)
from .geometry import ORIGIN,make_grid,event_kernel,alarm_weights
from .model import (ProjectionNet,project_field,occupancy_probability,objective,fit_loss_stats)
from .train import fit_run,validation_score,choose_weights


def fixture(days=330):
    """Small rotated physical domain, exact timestamps, synthetic periodic high events."""
    dates=pd.date_range('2022-10-01',periods=days).strftime('%Y-%m-%d').to_numpy(dtype='U10')
    grid=make_grid(ORIGIN[0]+np.array([0.,240.]),ORIGIN[1]+np.array([0.,130.]))
    ny,nx=grid['cell_area_m2'].shape
    area=grid['cell_area_m2'];active=area>0;cells=np.argwhere(active)
    inputs=np.zeros((days,3,ny,nx),np.float32);counts=np.zeros((days,2,ny,nx),np.int32)
    rows=[];wx=[];wy=[]
    for d,date in enumerate(dates):
        # Cell center may be outside a clipped boundary: pick an interior cell.
        iy,ix=cells[len(cells)//2]
        x=(grid['x_edges'][ix]+grid['x_edges'][ix+1])/2
        y=(grid['y_edges'][iy]+grid['y_edges'][iy+1])/2
        energy=2e5 if d%7==0 else 2e3
        z=-500.+(d%5)*20
        k=event_kernel(grid,x,y,30.)
        density=np.divide(k*10000,area,out=np.zeros_like(k),where=active)
        inputs[d,0]=density;inputs[d,2 if energy>=1e5 else 1]=density*energy
        counts[d,:,iy,ix]=(energy>=np.array([1e4,1e5])).astype(int)
        hour=(d%4)*6+1
        rows.append(dict(event_id='synthetic_'+str(d),date=date,datetime=f'{date}T{hour:02}:00:00+08:00',
                         x=x,y=y,z=z,energy_J=energy,day_index=d,x_index=ix,y_index=iy))
        wx.append(k.sum(0));wy.append(k.sum(1))
    arr=dict(inputs=inputs,event_counts=counts,target=(counts>0).astype(np.uint8),dates=dates,
             x_edges=grid['x_edges'],y_edges=grid['y_edges'],cell_area_m2=area,active_mask=active,
             domain_polygon=grid['domain_polygon'])
    samples=pd.DataFrame(dict(target_index=np.arange(days),target_date=dates,usable=np.arange(days)>=HISTORY))
    return dict(arr=arr,samples=samples,events=pd.DataFrame(rows),wx=np.array(wx),wy=np.array(wy),sigma=30.,
                fractions={'5':.048582995951417005,'10':.09716599190283401,'20':.19838056680161945},
                source_run='SYNTHETIC_ONLY',fingerprints={},source_identity={})


class ProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.ctx=fixture(140);cls.train=np.arange(10,80);cls.ev=np.arange(90,105)
        cls.stage=prepare_stage(cls.ctx,cls.train,4,4)
        cls.stats=fit_loss_stats(cls.stage,cls.train)

    def test_timezone_and_half_open_bins(self):
        e=pd.DataFrame(dict(date=['2023-01-01']*6,datetime=[
            '2023-01-01T00:00:00+08:00','2023-01-01T05:59:59+08:00',
            '2023-01-01T06:00:00+08:00','2023-01-01T12:00:00+08:00',
            '2023-01-01T18:00:00+08:00','2023-01-01T15:59:59Z']))
        np.testing.assert_array_equal(time_bins(e,4),[0,0,1,2,3,3])
        e.loc[0,'datetime']='2023-01-01 00:00:00'
        with self.assertRaises(ValueError):time_bins(e,4)

    def test_date_mismatch_rejected(self):
        e=pd.DataFrame(dict(date=['2023-01-01'],datetime=['2023-01-01T17:00:00Z']))
        with self.assertRaises(ValueError):time_bins(e,4)

    def test_labels_counts_not_smoothed_and_all_marginals_conserve(self):
        labels=self.stage['labels']
        for a in labels.values():
            np.testing.assert_array_equal(a,np.floor(a))
            np.testing.assert_array_equal(a.sum((1,2)),labels['xy'].sum((1,2)))
        np.testing.assert_array_equal(labels['xy'],self.ctx['arr']['event_counts'][:,1])
        np.testing.assert_array_equal(labels['xz'].sum(1),labels['xy'].sum(1))
        np.testing.assert_array_equal(labels['yz'].sum(1),labels['xy'].sum(2))

    def test_next_day_not_in_history(self):
        views={'xy':np.arange(30,dtype=np.float32)[:,None,None,None]}
        w=history_batch(views,[10,20])['xy']
        np.testing.assert_array_equal(w[:, :,0,0,0],np.array([np.arange(10),np.arange(10,20)]))
        with self.assertRaises(ValueError):history_batch(views,[9])

    def test_inner_purge_and_frozen_period_dates(self):
        fit,val=inner_split(np.arange(10,110))
        self.assertLess(fit.max(),val.min()-10)
        ctx=fixture()
        for period in ('A','B'):
            ti,ei=select_period(ctx['samples'],period)
            self.assertLess(ti.max(),ei.min())
        np.testing.assert_array_equal(select_period(ctx['samples'],'A')[1],np.arange(92,273))

    def test_future_changes_cannot_fit_scales_axes_or_training_loss(self):
        ctx=copy.deepcopy(self.ctx)
        ctx['events'].loc[ctx['events'].day_index>=85,'z']=10000
        stage=prepare_stage(ctx,self.train,4,4)
        self.assertEqual(stage['audit']['z_edges'],self.stage['audit']['z_edges'])
        self.assertEqual(stage['audit']['scales'],self.stage['audit']['scales'])
        self.assertEqual(fit_loss_stats(stage,self.train),self.stats)
        for k in stage['views']:
            np.testing.assert_array_equal(stage['views'][k][:80],self.stage['views'][k][:80])
        self.assertGreater(stage['audit']['z_overflow_events'],0)
        np.testing.assert_array_equal(stage['labels']['tz'].sum((1,2)),self.stage['labels']['xy'].sum((1,2)))

    def test_common_field_projects_correct_axes(self):
        f=torch.zeros((1,4,3,2,5));f[0,2,1,0,4]=2
        p=project_field(f)
        for k,location in dict(xy=(0,4),xz=(1,4),yz=(1,0),tx=(2,4),ty=(2,0),tz=(2,1)).items():
            self.assertEqual(p[k][(0,*location)],2)
            self.assertEqual(p[k].sum(),2)
        self.assertEqual(p['day'].item(),2)

    def test_probability_union_is_not_probability_sum(self):
        r=torch.tensor([.7,.8])
        self.assertAlmostEqual(occupancy_probability(r.sum()).item(),1-np.exp(-1.5),places=6)
        self.assertGreater(occupancy_probability(r).sum().item(),occupancy_probability(r.sum()).item())

    def test_network_masks_consistency_and_no_temporal_inputs(self):
        model=ProjectionNet(self.stage['area'],4,4,self.stats['mean_daily_count'],4)
        x={k:torch.from_numpy(v) for k,v in history_batch(self.stage['views'],[21,22]).items()}
        p=model(x,return_field=True)
        active=torch.as_tensor(self.stage['masks']['xy'],dtype=torch.bool)
        self.assertFalse(p['xy'][:,~active].any())
        self.assertEqual(set(model.encoders),{'xy','xz','yz'})
        for k in self.stage['labels']:
            torch.testing.assert_close(p[k].sum((1,2)),p['day'])
        self.assertTrue(torch.isfinite(p['field']).all())

    def test_temporal_constraint_identifies_redistribution_invisible_to_xy(self):
        # Equal XY/day marginals; deliberately different future time allocation.
        masks={k:torch.as_tensor(v) for k,v in self.stage['masks'].items()}
        targets={k:torch.from_numpy(v[[21]]) for k,v in self.stage['labels'].items()}
        area=torch.as_tensor(self.stage['area'],dtype=torch.float32)
        field=(area/area.sum())[None,None,None].expand(1,4,4,-1,-1).clone()/16
        a=project_field(field)
        shifted=field.clone();shifted[:,0]*=1.6;shifted[:,1]*=.4
        b=project_field(shifted)
        base1,_=objective(a,targets,masks,self.stats,0,0)
        base2,_=objective(b,targets,masks,self.stats,0,0)
        self.assertAlmostEqual(base1.item(),base2.item(),places=5)
        six1,_=objective(a,targets,masks,self.stats,.1,1)
        six2,_=objective(b,targets,masks,self.stats,.1,1)
        self.assertGreater(abs(six1.item()-six2.item()),1e-4)

    def test_auxiliary_losses_reach_shared_encoder(self):
        torch.manual_seed(42)
        model=ProjectionNet(self.stage['area'],4,4,self.stats['mean_daily_count'],4)
        x={k:torch.from_numpy(v) for k,v in history_batch(self.stage['views'],[21,22]).items()}
        y={k:torch.from_numpy(v[[21,22]]) for k,v in self.stage['labels'].items()}
        masks={k:torch.as_tensor(v) for k,v in self.stage['masks'].items()}
        _,parts=objective(model(x),y,masks,self.stats,.1,.1)
        for loss_name in ('spatial','temporal'):
            model.zero_grad()
            parts[loss_name].backward(retain_graph=True)
            grad=model.encoders['xy'].gates.weight.grad
            self.assertTrue(torch.isfinite(grad).all());self.assertGreater(grad.abs().sum().item(),0)

    def test_physical_area_budget(self):
        area=self.stage['area'];score=np.ones_like(area)
        w=alarm_weights(score,area,.05)
        self.assertAlmostEqual((w*area).sum()/area.sum(),.05,places=10)
        self.assertFalse(w[area==0].any())

    def test_training_reuse_initialization_and_tamper_detection(self):
        settings=dict(epochs=1,hidden=4,batch_size=16,lr=.001,weight_decay=.0001,threads=2)
        with tempfile.TemporaryDirectory() as root:
            a=Path(root)/'base';b=Path(root)/'six'
            pred,cfg,reused=fit_run(a,self.stage,self.train[:24],self.ev[:4],42,(0.,0.),{},'cpu',settings)
            self.assertFalse(reused)
            _,cfg2,_=fit_run(b,self.stage,self.train[:24],self.ev[:4],42,(.1,.1),{},'cpu',settings)
            self.assertEqual(cfg['initial_state_sha256'],cfg2['initial_state_sha256'])
            self.assertEqual(cfg['parameters'],cfg2['parameters'])
            p2,_,reused=fit_run(a,self.stage,self.train[:24],self.ev[:4],42,(0.,0.),{},'cpu',settings)
            self.assertTrue(reused);np.testing.assert_array_equal(p2['day'],pred['day'])
            self.assertTrue(np.isfinite(validation_score(pred,self.stage,self.ev[:4],cfg['stats'])))
            with (a/'predictions.npz').open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):fit_run(a,self.stage,self.train[:24],self.ev[:4],42,(0.,0.),{},'cpu',settings)

    def test_single_class_validation_uses_declared_fallback(self):
        negatives=self.ev[self.stage['labels']['xy'][self.ev].sum((1,2))==0]
        with tempfile.TemporaryDirectory() as root:
            selected,new,reused=choose_weights(Path(root)/'selection',self.stage,self.train,negatives,{},'cpu',{})
            self.assertEqual((selected['spatial'],selected['temporal']),(.1,.1))
            self.assertEqual((new,reused),(0,0))


if __name__=='__main__':
    unittest.main()
