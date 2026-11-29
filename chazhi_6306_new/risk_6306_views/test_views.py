"""Meaningful representation, causality, axis alignment and training checks."""
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import data_views as d
from network import SixViewNet,binary_entropy,multitask_loss


def fixture():
    dates=pd.date_range('2022-12-01','2023-07-15').strftime('%Y-%m-%d').to_numpy(dtype='U10')
    xe=np.linspace(39489200,39490000,5);ye=np.linspace(3921000,3921600,4)
    rows=[]
    for i,day in enumerate(dates):
        for k in range(2):
            r=dict(datetime=day+f'T{10+k:02d}:00:00+08:00',date=day,
                   x=39489480.+70*np.sin(i/7+k),y=3921280.+80*np.cos(i/11+k),
                   z=-650.+40*np.sin(i/5+k),energy_J=120000. if k==0 and i%13==0 else 500.+i*3+k)
            rows.append(r)
    e=pd.DataFrame(rows);e['event_id']=[d.canonical_id(r) for r in e.itertuples()]
    from prepare_6306_levels import render
    inputs=[];counts=[];area=np.outer(np.diff(ye),np.diff(xe))
    for day in dates:
        x,n=render(e[e.date==day],xe,ye,50.,1e5)
        inputs.append((x*10000/area).astype(np.float32));counts.append(n)
    count=np.stack(counts)
    arr=dict(inputs=np.stack(inputs),event_counts=count,target=(count>0).astype(np.uint8),
             dates=dates,x_edges=xe,y_edges=ye)
    samples=pd.DataFrame(dict(target_index=range(len(dates)),target_date=dates,usable=np.arange(len(dates))>=10,
        split=['train' if v<'2023-01-01' else 'test' for v in dates]))
    return dict(arr=arr,samples=samples,cfg={'sigma_m':50.}),e


class ViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.ctx,cls.events=fixture()
        cls.views,cls.audit,cls.daily=d.build_period(cls.ctx,cls.events,'A')

    def test_same_XY_target_and_grid(self):
        self.assertEqual(self.views['xy'].shape,self.ctx['arr']['inputs'].shape)
        ids=d.old.select_period(self.ctx['samples'],'A')[1]
        self.assertEqual(self.audit['eval_events'],int(self.ctx['arr']['event_counts'][ids,1].sum()))

    def test_train_only_Z_range_and_scaling(self):
        future=self.events.copy()
        future.loc[future.date>='2023-01-01','z']=1000000.
        _,audit,_=d.build_period(self.ctx,future,'A')
        self.assertEqual(audit['z_edges'],self.audit['z_edges'])
        self.assertEqual(audit['scales'],self.audit['scales'])
        self.assertGreater(audit['z_overflow_events'],0)

    def test_window_excludes_target_and_future(self):
        before=d.window(self.views,[31],'six')
        changed={k:v.copy() for k,v in self.views.items()}
        for v in changed.values():v[31:]=999
        after=d.window(changed,[31],'six')
        for name in before:np.testing.assert_array_equal(before[name],after[name])

    def test_time_axis_order(self):
        x=d.window(self.views,[31],'six')['tx']
        np.testing.assert_array_equal(x[0],self.views['tx'][21:31].transpose(1,0,2))

    def test_view_masks_do_not_change_XY(self):
        data={m:d.window(self.views,[31],m) for m in ['xy','xyz','six']}
        for m in data:np.testing.assert_array_equal(data[m]['xy'],data['six']['xy'])
        for name in ['xz','yz','tx','ty','tz']:self.assertFalse(data['xy'][name].any())
        self.assertTrue(data['xyz']['xz'].any());self.assertFalse(data['xyz']['tx'].any())
        self.assertTrue(data['six']['tx'].any())

    def test_insufficient_history_rejected(self):
        with self.assertRaises(ValueError):d.window(self.views,[9],'six')

    def test_constant_Z_rejected(self):
        e=self.events.copy();e.z=-650
        with self.assertRaises(ValueError):d.build_period(self.ctx,e,'A')

    def test_source_identity_and_missing_Z(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'events_selected.csv';self.events.to_csv(p,index=False)
            ctx=dict(self.ctx,cfg={'source_hashes':{'events_selected.csv':d.sha(p)}})
            self.assertEqual(len(d.read_events(temp,ctx)),len(self.events))
            e=self.events.copy();e.loc[0,'z']=np.nan;e.to_csv(p,index=False)
            with self.assertRaises(ValueError):d.read_events(temp,ctx)
            ctx['cfg']['source_hashes']['events_selected.csv']=d.sha(p)
            with self.assertRaises(ValueError):d.read_events(temp,ctx)

    def test_duplicate_identity_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'events_selected.csv';e=self.events.copy();e.loc[1,'event_id']=e.loc[0,'event_id'];e.to_csv(p,index=False)
            ctx=dict(self.ctx,cfg={'source_hashes':{'events_selected.csv':d.sha(p)}})
            with self.assertRaises(ValueError):d.read_events(temp,ctx)

    def test_model_axis_shapes_and_two_heads(self):
        x={k:torch.from_numpy(v) for k,v in d.window(self.views,[31,32],'six').items()}
        model=SixViewNet(.01,.05)
        cell,day=model(x)
        self.assertEqual(tuple(cell.shape),(2,1,3,4));self.assertEqual(tuple(day.shape),(2,))
        self.assertTrue(torch.isfinite(cell).all());self.assertTrue(torch.isfinite(day).all())

    def test_all_modes_same_initial_parameters(self):
        states=[]
        for mode in ['xy','xyz','six']:
            torch.manual_seed(42);model=SixViewNet(.01,.05)
            model({k:torch.from_numpy(v) for k,v in d.window(self.views,[31],mode).items()})
            states.append(model.state_dict())
        for key in states[0]:
            self.assertTrue(torch.equal(states[0][key],states[1][key]));self.assertTrue(torch.equal(states[0][key],states[2][key]))

    def test_loss_gradients_reach_both_heads(self):
        model=SixViewNet(.01,.05)
        x={k:torch.from_numpy(v) for k,v in d.window(self.views,[31,32],'six').items()}
        cell,day=model(x);target=torch.zeros_like(cell);target[0,0,1,1]=1
        loss,cl,dl=multitask_loss(cell,day,target,[binary_entropy(.01),binary_entropy(.05)])
        self.assertTrue(torch.isfinite(loss));loss.backward()
        self.assertGreater(model.cell_head.weight.grad.abs().sum().item(),0)
        self.assertGreater(model.day_head.weight.grad.abs().sum().item(),0)


if __name__=='__main__':unittest.main(verbosity=2)
