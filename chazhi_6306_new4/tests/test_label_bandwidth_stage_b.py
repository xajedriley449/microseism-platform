import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import label_bandwidth_stage_b as b
class TestStageB(unittest.TestCase):
 def test_axis_mass(self):
  q=b.axis_mass(np.arange(0,20,5),7.2,2.5);self.assertAlmostEqual(float(q.sum()),1,6);self.assertTrue((q>=0).all())
 def test_peak_zero(self):self.assertEqual(b.peaks(np.zeros((2,3,4)),np.arange(5)*5,np.arange(4)*5,np.arange(3)*5),[])
 def test_protocol_names(self):self.assertEqual(len(b.INPUTS)*len(b.TARGETS)*len(b.SEEDS),24)
 def test_matching_max_cardinality(self):
  e=[(0,0,0,0,1,"a",0.,0.,0.),(0,0,0,0,1,"b",10.,0.,0.)];p=[(1.,0.,0.,1.),(0.,9.,0.,1.)];self.assertEqual(len(b.match_points(e,p,10)),2)
 def test_plateau_nms(self):
  q=np.zeros((3,3,4));q[1,1,1:3]=1;self.assertEqual(len(b.peaks(q,np.arange(5)*5,np.arange(4)*5,np.arange(4)*5)),1)
if __name__=="__main__":unittest.main()