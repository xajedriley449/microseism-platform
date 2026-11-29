import sys,unittest,numpy as np,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import label_bandwidth_stage_b as b
class TestStageB(unittest.TestCase):
 def test_axis_mass(self):
  q=b.axis_mass(np.arange(0,20,5),7.2,2.5);self.assertAlmostEqual(float(q.sum()),1,6);self.assertTrue((q>=0).all())
 def test_peak_zero(self):self.assertEqual(b.peaks(np.zeros((2,3,4)),np.arange(5)*5,np.arange(4)*5,np.arange(3)*5),[])
 def test_protocol_names(self):self.assertEqual(len(b.INPUTS)*len(b.TARGETS)*len(b.SEEDS),24)
if __name__=="__main__":unittest.main()