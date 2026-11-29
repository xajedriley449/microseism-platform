import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent))
import run_completion as r
class T(unittest.TestCase):
 def test_merge(self):
  a=np.arange(12.).reshape(3,2,2);self.assertAlmostEqual(r.merge_z(a,np.array([-10,-7,-5,0]),np.array([-10,-5,0])).sum(),a.sum())
 def test_zero_peaks(self):self.assertEqual(r.peaks(np.zeros((2,2,2)),np.arange(3.),np.arange(3.),np.arange(3.),.01),[])
 def test_plateau(self):
  q=np.zeros((3,3,3));q[1,1,1]=q[1,1,2]=1;self.assertEqual(len(r.peaks(q,np.arange(4.),np.arange(4.),np.arange(4.),.01)),1)
 def test_matching_max_count(self):
  e=[(2,0,0,0,1,"a",0.,0.,0.,1,"a"),(2,0,0,0,1,"b",9.,0.,0.,1,"b")];p=[{"x_m":4.,"y_m":0.,"z_m":0.}];self.assertEqual(len(r.match(e,p,5)),1)
 def test_cross_layer_t(self):
  global_layers=[{"layer":6,"top_z_m":0.,"bottom_z_m":-5.},{"layer":7,"top_z_m":-5.,"bottom_z_m":-10.}];r.LAYERS=global_layers;xe=ye=np.array([0.,5.,10.]);z=np.array([-10.,-5.,0.]);cut=np.array([-10.,-5.,0.]);lid=np.array([1,0]);e=(2,1,0,0,1,"a",2.,2.,-4.9,1,"a");q,_=r.field([e],xe,ye,z,cut,lid,"T",2.5,1.25);e2=list(e);e2[8]=-5.1;q2,_=r.field([tuple(e2)],xe,ye,z,cut,lid,"T",2.5,1.25);self.assertGreater(.5*np.abs(q-q2).sum(),0)
if __name__=="__main__":unittest.main()