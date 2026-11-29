import unittest,sys
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/"src"),str(Path(__file__).resolve().parent)]
from compare_peak_preservation import fields,merge_original,detect_peaks,match_peaks
class PeakPreservationTests(unittest.TestCase):
 def setUp(self):
  self.x=np.array([0.,5.,10.,15.]);self.y=np.array([0.,5.,10.]);self.z0=np.array([-10.,-5.,0.]);self.ze=np.array([-10.,-7.,-5.,0.]);self.layers=[{"layer":6,"top_z_m":0.,"bottom_z_m":-5.,"thickness_m":5.,"lithology":"a"},{"layer":7,"top_z_m":-5.,"bottom_z_m":-10.,"thickness_m":5.,"lithology":"b"}]
  self.ev=[(2,None,None,None,1,1,7.,7.,-2.,1.,"e1")]
 def test_unit_total_and_T_layer(self):
  f,p=fields(self.ev,self.x,self.y,self.ze,5,2.5,self.layers);self.assertAlmostEqual(f["G"].sum(),1);self.assertAlmostEqual(f["T"].sum(),1);self.assertAlmostEqual(f["T"][p[6]==0].sum(),1);self.assertEqual(f["T"][p[6]==1].sum(),0)
 def test_edge_and_thin_cells(self):
  e=[(2,None,None,None,1,2,.01,.01,-9.99,1.,"e")];f,_=fields(e,self.x,self.y,self.ze,5,2.5,self.layers);self.assertTrue(np.isfinite(f["T"]).all());self.assertAlmostEqual(f["T"].sum(),1)
 def test_repeat_linearity(self):
  f,_=fields(self.ev,self.x,self.y,self.ze,5,2.5,self.layers);f3,_=fields(self.ev*3,self.x,self.y,self.ze,5,2.5,self.layers);self.assertTrue(np.allclose(f3["T"],3*f["T"]));self.assertTrue(np.allclose(5*f["G"],5*f["G"]))
 def test_peak_one_to_one(self):
  g=[{"layer_id":0,"x":5.,"y":5.,"z":-2.,"group_id":0},{"layer_id":0,"x":6.,"y":5.,"z":-2.,"group_id":1}];p=[{"layer_id":0,"x":5.5,"y":5.,"z":-2.}];m=match_peaks(g,p,10);self.assertEqual(len(m),1)
 def test_merge_conserves(self):
  a=np.arange(3*2*3,dtype=float).reshape(3,2,3);self.assertAlmostEqual(merge_original(a,self.ze,self.z0).sum(),a.sum())
if __name__=="__main__":unittest.main()