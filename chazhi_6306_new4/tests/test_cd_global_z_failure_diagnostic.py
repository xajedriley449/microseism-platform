import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_global_z_failure_diagnostic import *
class Tests(unittest.TestCase):
 def test_tie_ignores_truth(self):
  e=np.arange(5.);q=np.array([.4,.1,.4,.1]);self.assertEqual(fixed_density_peak(q,e)[0],0)
 def test_last_thickness_and_continuous_z(self):
  e=np.array([0.,5.,10.,12.]);q=np.array([.2,.2,.6]);self.assertEqual(fixed_density_peak(q,e)[0],2);self.assertAlmostEqual(interval_mass(q,e,10.5,1),.47)
 def test_groups(self):self.assertEqual(group(40,60),'G新增严重错高');self.assertEqual(group(80,20),'G救回')
if __name__=='__main__':unittest.main()