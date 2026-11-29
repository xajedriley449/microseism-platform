import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_height_failure_attribution import *
class Tests(unittest.TestCase):
 def test_local_not_global_mix(self):
  p=np.array([[[.9]],[[.1]]]);z=np.array([[1.,0.],[0.,1.]]);q,w=local_cd_mix(np.array([0,0,1,1]),p,z,0,0);self.assertTrue(np.allclose(w,[.9,.1]));self.assertTrue(np.allclose(q,[.9,.1]))
 def test_nonuniform_uniform_and_tied_peak(self):
  e=np.array([0.,5.,20.]);u=volume_uniform(np.diff(e));self.assertTrue(np.allclose(u,[.25,.75]));d=density_peak_distance(u,e,8);self.assertTrue(d['peak_nonidentifiable']);self.assertEqual(d['peak_count'],2)
 def test_prior_empty_fallback(self):self.assertTrue(np.allclose(train_prior([0,0],[5,15]),[.25,.75]))
if __name__=='__main__':unittest.main()