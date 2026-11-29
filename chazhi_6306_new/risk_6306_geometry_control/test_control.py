"""Targeted tests: geometry, unchanged data/masks, leakage boundary, tie-aware ranks."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_control as control
from core import ORIGIN, to_local, face_distance, sequence_input


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.arr = dict(x_edges=np.linspace(ORIGIN[0]-500, ORIGIN[0]+1600, 5),
                        y_edges=np.linspace(ORIGIN[1]-100, ORIGIN[1]+400, 4),
                        inputs=np.ones((14,3,3,4),np.float32),
                        target=np.zeros((14,2,3,4),np.uint8))
        self.aux = np.random.default_rng(22).random((14,7,3,4),dtype=np.float32)
        self.aux[:,6] = 1
        self.aux[3,6] = 0
        self.ctx = dict(arr=self.arr,aux=self.aux,protocol={})

    def test_fixed_geometry_formula(self):
        new = control.fixed_context(self.ctx)
        gx,gy = np.meshgrid((self.arr['x_edges'][:-1]+self.arr['x_edges'][1:])/2,
                            (self.arr['y_edges'][:-1]+self.arr['y_edges'][1:])/2)
        u,v = to_local(gx,gy); distance,ahead = face_distance(u,v,0.)
        np.testing.assert_allclose(new['aux'][0,4],distance/1000,rtol=1e-6)
        np.testing.assert_allclose(new['aux'][0,5],ahead/1000,rtol=1e-6)
        self.assertTrue(np.any(new['aux'][0,5]<0))

    def test_same_values_on_all_valid_frames(self):
        a = control.fixed_context(self.ctx)['aux']
        np.testing.assert_array_equal(a[0,4:6],a[13,4:6])

    def test_missing_geometry_remains_zero(self):
        a = control.fixed_context(self.ctx)['aux']
        np.testing.assert_array_equal(a[3,4:7],0)

    def test_production_and_masks_unchanged(self):
        a = control.fixed_context(self.ctx)['aux']
        np.testing.assert_array_equal(a[:,:4],self.aux[:,:4])
        np.testing.assert_array_equal(a[:,6],self.aux[:,6])

    def test_source_and_targets_not_mutated(self):
        before = self.aux.copy()
        new = control.fixed_context(self.ctx)
        np.testing.assert_array_equal(before,self.aux)
        self.assertIs(new['arr'],self.arr)
        self.assertEqual(self.ctx['protocol'],{})

    def test_nonuniform_mask_rejected(self):
        self.aux[0,6,0,0]=0
        with self.assertRaises(ValueError): control.fixed_context(self.ctx)

    def test_fractional_mask_rejected(self):
        self.aux[0,6]=.5
        with self.assertRaises(ValueError): control.fixed_context(self.ctx)

    def test_identical_input_shape_and_no_target_frame(self):
        fixed = control.fixed_context(self.ctx)
        def inputs(ctx):
            return sequence_input(ctx['arr']['inputs'],ctx['aux'],np.array([10]),10,np.ones(3),1.,'face')
        self.assertEqual(inputs(fixed).shape,inputs(self.ctx).shape)
        self.assertEqual(inputs(fixed).shape,(1,10,10,3,4))
        before=inputs(fixed)
        fixed['aux'][10:] = 999
        np.testing.assert_array_equal(before,inputs(fixed))

    def test_tie_aware_descending_ranks(self):
        self.assertEqual(control.rank_bounds([.2,.5,.5,.1],.5),(1,2))
        self.assertEqual(control.rank_bounds([.2,.5,.5,.1],.2),(3,3))
        self.assertEqual(control.rank_bounds([0,0,0],0),(1,3))

    def test_event_rows_preserve_multiplicity_and_report_lag(self):
        dates=pd.date_range('2022-12-20',periods=30).strftime('%Y-%m-%d').to_numpy(dtype='U10')
        arr=dict(self.arr,dates=dates,target=np.zeros((30,2,3,4),np.uint8),
                 event_counts=np.zeros((30,2,3,4),np.int32))
        arr['target'][12,1,1,2]=1; arr['event_counts'][12,1,1,2]=2
        samples=pd.DataFrame(dict(target_index=range(30),target_date=dates,usable=True))
        ctx=dict(arr=arr, samples=samples, aux=np.ones((30,7,3,4),np.float32))
        _,ids=control.old.select_period(samples,'A')
        score=np.full((len(ids),3,4),.2,np.float32)
        events,daily=control.event_rows(ctx,{('A',42,'face'):score})
        self.assertEqual(len(events),1)
        self.assertEqual(events.event_count.iloc[0],2)
        self.assertEqual(events.spatial_rank_best.iloc[0],1)
        self.assertEqual(events.spatial_rank_worst.iloc[0],12)
        self.assertEqual(events.latest_report_date.iloc[0],'2022-12-30')
        self.assertEqual(daily.high_events.sum(),2)


if __name__=='__main__': unittest.main(verbosity=2)
