"""Behavior tests for geometry, temporal availability, data integrity and resume checks."""
from pathlib import Path
import tempfile
import unittest
import numpy as np
import pandas as pd
from core import *
from run_mining import prepare, validate_reference, load_completed


def records():
    return pd.DataFrame([dict(source_row=i+5,date_raw=d,workface='63上06工作面',advance_m=1.,
        cumulative_m=i+1.,remaining_m=99.-i,production_opinion='正常生产')
        for i,d in enumerate(['230101','230102','230103','230104','230105'])])


class CoreTests(unittest.TestCase):
    def test_measured_axis_becomes_horizontal(self):
        u,v=to_local(ORIGIN[0]+1206.8663,ORIGIN[1]+218.9283)
        self.assertAlmostEqual(u,1226.5626,places=3);self.assertLess(abs(v),.001)

    def test_geometry_round_trip_and_distance(self):
        u=np.array([0.,10.,1000.]);v=np.array([0.,250.,-50.])
        x,y=to_world(u,v);uu,vv=to_local(x,y)
        np.testing.assert_allclose(uu,u,atol=1e-7);np.testing.assert_allclose(vv,v,atol=1e-7)
        self.assertAlmostEqual(np.hypot(x[2]-x[1],y[2]-y[1]),np.hypot(u[2]-u[1],v[2]-v[1]),places=7)

    def test_distance_is_to_finite_face(self):
        d,s=face_distance(np.array([100.,103.,90.]),np.array([100.,254.,-20.]),100.)
        np.testing.assert_allclose(d,[0.,5.,np.hypot(10.,20.)]);np.testing.assert_allclose(s,[0.,3.,-10.])

    def test_exact_date_format_repairs_only(self):
        self.assertEqual(normalize_date('2000930')[0],'2020-09-30')
        self.assertEqual(normalize_date('2103019')[0],'2021-03-19')
        self.assertIsNone(normalize_date('2000932')[0]);self.assertIsNone(normalize_date('nonsense')[0])

    def test_ambiguous_duplicate_is_masked(self):
        r=records();r.loc[1,'date_raw']='230101';c,a=clean_reports(r)
        z=c.set_index('date').loc['2023-01-01']
        self.assertEqual(z.position_valid,0);self.assertEqual(z.advance_valid,0)
        self.assertEqual(a['duplicate_dates'],['2023-01-01'])

    def test_inconsistent_lengths_are_not_repaired(self):
        r=records();r.loc[2,'cumulative_m']=8
        c,a=clean_reports(r);z=c.set_index('date').loc['2023-01-03']
        self.assertEqual(z.position_valid,0);self.assertEqual(z.advance_valid,0)
        self.assertIn('cumulative_plus_remaining_inconsistent',z.issues)

    def test_zero_advance_does_not_imply_stop(self):
        r=records();r.loc[0,'advance_m']=0;c,_=clean_reports(r)
        self.assertEqual(c.iloc[0].stop_opinion,0);self.assertEqual(c.iloc[0].advance_valid,1)

    def test_unknown_opinion_is_masked(self):
        r=records();r.loc[0,'production_opinion']='其他';c,_=clean_reports(r)
        self.assertEqual(c.iloc[0].opinion_valid,0)

    def test_future_report_cannot_change_target_input(self):
        c,_=clean_reports(records());ds=np.array(['2023-01-01','2023-01-02','2023-01-03','2023-01-04','2023-01-05'])
        xe=np.array([ORIGIN[0],ORIGIN[0]+100]);ye=np.array([ORIGIN[1],ORIGIN[1]+100])
        a,l=build_aux(c,ds,xe,ye)
        changed=c.copy();changed.loc[changed.date>='2023-01-04',['advance_m','cumulative_m']]=999
        b,_=build_aux(changed,ds,xe,ye)
        np.testing.assert_array_equal(a[:4],b[:4]) # target Jan 5 uses frames Jan 1..4, reports through Jan 3.
        self.assertEqual(l.iloc[3].report_date,'2023-01-03')

    def test_missing_report_is_not_forward_filled(self):
        c,_=clean_reports(records());c=c[c.date!='2023-01-02']
        a,_=build_aux(c,['2023-01-03'],np.array([0.,1.]),np.array([0.,1.]))
        self.assertTrue((a==0).all())

    def test_scaling_excludes_future(self):
        aux=np.ones((20,7,1,1),np.float32);aux[12:,0]=999
        self.assertEqual(scale_advance(aux,[10,11],10),1.)

    def test_model_input_shape_and_unchanged_micro_channels(self):
        m=np.ones((12,3,2,2),np.float32);a=np.ones((12,7,2,2),np.float32)
        prod=sequence_input(m,a,[10],10,np.ones(3),2.,'production')
        face=sequence_input(m,a,[10],10,np.ones(3),2.,'face')
        self.assertEqual(prod.shape,(1,10,7,2,2));self.assertEqual(face.shape,(1,10,10,2,2))
        np.testing.assert_array_equal(prod[:,:,:3],face[:,:,:3])

    def test_same_day_availability_disallowed(self):
        c,_=clean_reports(records())
        with self.assertRaises(ValueError):build_aux(c,['2023-01-03'],np.array([0.,1.]),np.array([0.,1.]),0)

    def test_incomplete_resume_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);dump(p/'run_config.json',dict(protocol={},period='A',seed=42,mode='face'))
            dump(p/'completed.json',dict(status='running',epochs=3))
            with self.assertRaises(ValueError):load_completed(p,dict(protocol={}), 'A',42,'face')


if __name__=='__main__':unittest.main(verbosity=2)
