"""资料变换的守恒、未知、薄层和几何测试；合成数据不代表实测结果。"""
import unittest
import numpy as np
import pandas as pd
from engineering import lithology_class, fractions_for_intervals, average_projections, y_span, interpolate_short_gaps

class EngineeringTests(unittest.TestCase):
    def test_named_coal_markers(self):
        for s in ['10下煤','16上煤','17煤','6煤','16下煤','3下煤']:self.assertEqual(lithology_class(s),1)
        self.assertNotEqual(lithology_class('炭质泥岩'),1)
    def test_unknown_retained(self):
        for s in ['无芯','砂泥岩互层','粉细砂岩互层','冲积层','粘土质粉砂岩']:
            self.assertEqual(lithology_class(s),0)
        np.testing.assert_array_equal(fractions_for_intervals([],[-100,-50,0]),[[1,0,0,0],[1,0,0,0]])
    def test_subgrid_coal(self):
        f=fractions_for_intervals([{'top':-10,'bottom':-15,'coarse_class':1}],[-50,0])
        np.testing.assert_allclose(f,[[.9,.1,0,0]])
    def test_split_interval_volume(self):
        f=fractions_for_intervals([{'top':-45,'bottom':-55,'coarse_class':1}],[-100,-50,0])
        self.assertAlmostEqual(float((f[:,1]*50).sum()),10)
        np.testing.assert_allclose(f.sum(1),1)
    def test_overlap_rejected(self):
        with self.assertRaises(ValueError):fractions_for_intervals([{'top':0,'bottom':-50,'coarse_class':1}]*2,[-50,0])
    def test_projection_marginal_consistency(self):
        rng=np.random.default_rng(21);v=rng.random((4,5,6,4));v/=v.sum(-1,keepdims=True)
        p=average_projections(v,24)
        np.testing.assert_allclose(p['XY'].mean(0),p['XZ'].mean(0))
        np.testing.assert_allclose(p['XZ'].mean(1),p['YZ'].mean(1))
        np.testing.assert_allclose(p['TX'][:,0],p['XY'].mean(0))
        for a in p.values():np.testing.assert_allclose(a.sum(-1),1)
        # 大范围float32数据的求和应以高精度累积，不能积累重复舍入误差。
        constant=np.broadcast_to(np.array([.7,.1,.1,.1],dtype=np.float32),(20,26,42,4))
        np.testing.assert_allclose(average_projections(constant,24)['TZ'][0,0],constant[0,0,0],atol=1e-8)
    def test_face_intersection(self):
        self.assertEqual(y_span([[0,0],[10,1],[10,11],[0,10]],5),(.5,10.5))
        self.assertIsNone(y_span([[0,0],[10,0],[10,10],[0,10]],15))
    def test_interpolation_only_complete_short_gaps(self):
        s=pd.Series([np.nan,0,np.nan,2,np.nan,np.nan,np.nan,6,np.nan])
        v=interpolate_short_gaps(s)
        self.assertEqual(v[2],1)
        self.assertTrue(v.iloc[[0,4,5,6,8]].isna().all())

if __name__=='__main__':unittest.main()
