"""Coordinate identity, physical domain, causality, budgets and masked model checks."""
from pathlib import Path
import sys,tempfile,unittest
import numpy as np
import pandas as pd
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import prepare_rotated as d
from geometry import ORIGIN,to_local,to_cad,make_grid,event_kernel,alarm_weights
from rotated_network import RotatedNet,masked_loss,binary_entropy
from test_views import fixture


def rotated_fixture(events):
    x,y=to_local(events.x,events.y)
    dt=pd.to_datetime(events.datetime,utc=True).dt.floor('s')
    r=pd.DataFrame(dict(x=np.round(x+ORIGIN[0],4),y=np.round(y+ORIGIN[1],4),
        z=events.z,e=events.energy_J,t=(dt-dt.min()).dt.total_seconds().astype('int64')))
    r=pd.concat([r,r.iloc[:2]],ignore_index=True).sample(frac=1,random_state=42)
    s=dict(completed=True,rejected_rows=0,excluded_time_events=0,clean_events=len(events),
           selected_events=len(events),raw_rows=len(r),duplicate_rows=2)
    return r,s


class RotatedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.base,cls.original=fixture();cls.raw,cls.summary=rotated_fixture(cls.original)
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/'rot.csv';cls.raw.to_csv(f,index=False)
            cls.matched,cls.match_audit=d.match_rotated(cls.original,f,cls.summary)
        cls.ctx,cls.events,cls.grid,cls.mass,cls.audit=d.rebuild(cls.base,cls.matched)
        cls.ctx['grid']=cls.grid
        cls.views,cls.view_audit=d.build_views(cls.ctx,cls.events,cls.mass,'A')

    def test_known_advance_vector_is_positive_X(self):
        u,v=to_local(ORIGIN[0]+1206.8663,ORIGIN[1]+218.9283)
        self.assertAlmostEqual(float(u),1226.5626,places=3)
        self.assertLess(abs(float(v)),.0001)
        self.assertEqual(tuple(map(float,to_local(*ORIGIN))),(0.,0.))

    def test_rotation_inverse(self):
        u,v=to_local(self.original.x,self.original.y);x,y=to_cad(u,v)
        np.testing.assert_allclose(x,self.original.x,rtol=0,atol=1e-8)
        np.testing.assert_allclose(y,self.original.y,rtol=0,atol=1e-8)

    def test_CSV_values_used_no_second_rotation_or_row_join(self):
        for row in self.matched.itertuples():
            q=self.raw.iloc[row.rotated_csv_row-2]
            self.assertAlmostEqual(row.x,q.x-ORIGIN[0],places=8)
            self.assertAlmostEqual(row.y,q.y-ORIGIN[1],places=8)
        self.assertEqual(self.match_audit['duplicates_removed'],2)
        np.testing.assert_array_equal(self.matched.event_id,self.original.event_id)

    def test_wrong_rotation_rejected(self):
        r=self.raw.copy();r.y+=10
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/'rot.csv';r.to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError,'rotation/frame'):d.match_rotated(self.original,f,self.summary)

    def test_wrong_time_origin_rejected(self):
        r=self.raw.copy();r.t+=3600
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/'rot.csv';r.to_csv(f,index=False)
            with self.assertRaises(ValueError):d.match_rotated(self.original,f,self.summary)

    def test_missing_records_rejected(self):
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/'rot.csv';self.raw.iloc[:-1].to_csv(f,index=False)
            with self.assertRaisesRegex(ValueError,'row count'):d.match_rotated(self.original,f,self.summary)

    def test_rounding_collision_rejected(self):
        e=self.original.iloc[:2].copy();e.loc[e.index[1],['datetime','x','y','z','energy_J']]=e.iloc[0][['datetime','x','y','z','energy_J']].values
        e.loc[e.index[1],'x']+=1e-6
        r,s=rotated_fixture(e)
        with tempfile.TemporaryDirectory() as p:
            f=Path(p)/'rot.csv';r.to_csv(f,index=False)
            with self.assertRaises(ValueError):d.match_rotated(e,f,s)

    def test_same_physical_domain_and_dates(self):
        self.assertAlmostEqual(self.grid['cell_area_m2'].sum(),800*600,places=5)
        self.assertGreater(self.audit['bounding_box_area_m2'],self.audit['effective_domain_area_m2'])
        self.assertTrue((self.grid['cell_area_m2']==0).any())
        np.testing.assert_array_equal(self.ctx['arr']['dates'],self.base['arr']['dates'])
        pd.testing.assert_frame_equal(self.ctx['samples'],self.base['samples'])
        np.testing.assert_array_equal(self.ctx['arr']['event_counts'].sum((2,3)),self.base['arr']['event_counts'].sum((2,3)))

    def test_boundary_quadrature_accuracy_and_mass(self):
        high=make_grid(self.base['arr']['x_edges'],self.base['arr']['y_edges'],quad_order=9)
        for x,y in list(self.grid['domain_polygon'])+[(300.,200.)]:
            k=event_kernel(self.grid,x,y,50.);ref=event_kernel(high,x,y,50.)
            self.assertAlmostEqual(float(k.sum()),1.,places=12)
            self.assertFalse(k[self.grid['cell_area_m2']==0].any())
            np.testing.assert_allclose(k,ref,rtol=0,atol=2e-6)

    def test_physical_alarm_area_and_ties(self):
        area=np.array([[1.,9.,0.],[2.,4.,3.]])
        for score in [np.ones_like(area),np.arange(6).reshape(2,3).astype(float)]:
            for f in [0.,.05,.1,.2,1.]:
                w=alarm_weights(score,area,f)
                self.assertAlmostEqual(float((w*area).sum()),float(area.sum()*f),places=12)
                self.assertFalse(w[area==0].any())
        np.testing.assert_allclose(alarm_weights(np.ones_like(area),area,.1)[area>0],.1)

    def test_no_future_fit_or_window_leakage(self):
        e=self.events.copy();e.loc[e.date>='2023-01-01','z']=1e6
        _,audit=d.build_views(self.ctx,e,self.mass,'A')
        self.assertEqual(audit['z_edges'],self.view_audit['z_edges']);self.assertEqual(audit['scales'],self.view_audit['scales'])
        before=d.original.window(self.views,[31],'six');changed={k:v.copy() for k,v in self.views.items()}
        for v in changed.values():v[31:]=999
        after=d.original.window(changed,[31],'six')
        for key in before:np.testing.assert_array_equal(before[key],after[key])

    def test_network_axes_parameters_masks_and_both_heads(self):
        active=self.ctx['arr']['active_mask'];shapes=[]
        for mode in ['xy','xyz','six']:
            torch.manual_seed(42);net=RotatedNet(.01,.05,self.grid['cell_area_m2'])
            x={k:torch.from_numpy(v) for k,v in d.original.window(self.views,[31,32],mode).items()}
            cell,day=net(x);shapes.append(sum(p.numel() for p in net.parameters()))
            self.assertEqual(tuple(cell.shape),(2,1,*active.shape));self.assertEqual(tuple(day.shape),(2,))
            target=torch.zeros_like(cell);pos=np.argwhere(active)[0];target[0,0,pos[0],pos[1]]=1
            loss,_,_=masked_loss(cell,day,target,net.active_mask,[binary_entropy(.01),binary_entropy(.05)])
            # Use a native torch.bool mask; NumPy mask indexing differs across versions.
            changed=cell.clone();changed[:,0].masked_fill_(~net.active_mask,12345)
            altered,_,_=masked_loss(changed,day,target,net.active_mask,[binary_entropy(.01),binary_entropy(.05)])
            self.assertAlmostEqual(loss.item(),altered.item(),places=6);loss.backward()
            self.assertGreater(net.cell_head.weight.grad.abs().sum().item(),0)
            self.assertGreater(net.day_head.weight.grad.abs().sum().item(),0)
            self.assertFalse(net.pool_area.masked_select(~net.active_mask).any().item())
        self.assertEqual(shapes,[43938]*3)


if __name__=='__main__':unittest.main(verbosity=2)
