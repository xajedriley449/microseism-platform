import sys, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from spatial_metric_repair import *

class T(unittest.TestCase):
    def test_region_distance_2d(self):
        e=(np.array([0.,2.,5.]),np.array([0.,3.,7.]));m=np.zeros((2,2),bool);m[0,0]=1
        self.assertEqual(point_to_selected_regions(np.array([1.,2.]),m,e),0)
        self.assertAlmostEqual(point_to_selected_regions(np.array([4.,6.]),m,e),np.hypot(2,3))
        self.assertEqual(point_to_selected_regions(np.array([2.,3.]),m,e),0)
    def test_region_distance_3d_and_last_z(self):
        e=(np.array([-10.,-5.,-2.]),np.array([0.,5.]),np.array([0.,5.]));m=np.zeros((2,1,1),bool);m[1,0,0]=1
        self.assertEqual(point_to_selected_regions(np.array([-2.,5.,5.]),m,e),0)
        self.assertAlmostEqual(point_to_selected_regions(np.array([-12.,8.,9.]),m,e),np.sqrt(7**2+3**2+4**2))
    def test_area_not_volume(self):
        xe=np.array([0.,5.,10.]);ye=np.array([0.,5.]);ze=np.array([-9.,-4.,-2.]);q=measures(xe,ye,ze)
        np.testing.assert_allclose(q['XY'],25);np.testing.assert_allclose(q['XZ'],[[25,25],[10,10]])
        self.assertAlmostEqual(q['XYZ'].sum(),q['XY'].sum()*7)
    def test_marginal_conservation(self):
        p=np.arange(24,dtype=float).reshape(2,3,4)+1;p/=p.sum()
        for v in VIEWS:self.assertAlmostEqual(marginal(p,v).sum(),1)
if __name__=='__main__':unittest.main()