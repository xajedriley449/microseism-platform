import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from xy_mining_geometry_diagnostic import *

class TestGeometry(unittest.TestCase):
 def test_inside_equals_axis(self):
  dx,a,d,o=proxy_distances([12],[5],10,0,10);self.assertEqual(dx[0],2);self.assertEqual(a[0],d[0]);self.assertFalse(o[0])
 def test_outside_and_endpoint(self):
  _,a,d,o=proxy_distances([13,13],[12,10],10,0,10);self.assertAlmostEqual(d[0],np.sqrt(13));self.assertTrue(o[0]);self.assertEqual(d[1],a[1]);self.assertFalse(o[1])
 def test_axis_sign_and_bins(self):
  dx,*_=proxy_distances([8,12],[5,5],10,0,10);self.assertEqual(list(dx),[-2,2]);self.assertEqual(list(bins([-20,0,20],DX_EDGES)),[4,5,6])
 def test_mass_conservation(self):
  p=np.arange(12,dtype=float).reshape(3,4);p/=p.sum();z=weighted_mass(p,np.array([[0,0,1,1]]*3),2);self.assertAlmostEqual(z.sum(),1)
if __name__=='__main__':unittest.main()