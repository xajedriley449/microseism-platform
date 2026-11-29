import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_xy_fixed_mixture import *
class T(unittest.TestCase):
 def test_mass_and_endpoints(self):
  a=np.array([.2,.8]);self.assertAlmostEqual(equal_mix(a,a).sum(),1);self.assertTrue(np.allclose(equal_mix(a,a),a));self.assertTrue(np.allclose(2*equal_mix(a,np.array([.6,.4])),a+np.array([.6,.4])))
 def test_pair(self):self.assertEqual(hit_pattern(1,0),'B0_only')
if __name__=='__main__':unittest.main()