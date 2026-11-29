import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import run_baseline_stable_correction as r
class T(unittest.TestCase):
 def test_volume_prior(self):
  _,_,_,v=r.axes_volume();p=r.history_field('2000-01-10',{},'AB',v);self.assertAlmostEqual(float(p.sum()),1);self.assertTrue(np.allclose(p,v/v.sum()))
 def test_ab_cd_separate(self):
  _,_,_,v=r.axes_volume();e={'2000-01-09':[{'energy_band':'0','iz':'0','iy':'0','ix':'0'},{'energy_band':'2','iz':'1','iy':'1','ix':'1'}]};self.assertFalse(np.array_equal(r.history_field('2000-01-10',e,'AB',v),r.history_field('2000-01-10',e,'CD',v)))
 def test_mass_margins(self):
  p=np.ones((2,3,4));p/=p.sum();v=np.ones_like(p);self.assertAlmostEqual(r.view_arrays(p,v,'XY')[0].sum(),1)
if __name__=='__main__':unittest.main()