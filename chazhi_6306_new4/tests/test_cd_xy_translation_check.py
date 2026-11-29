import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_xy_translation_check import *
class Tests(unittest.TestCase):
 def test_uniform_budget_and_truth_independent(self):
  p=np.ones((10,10))/100;s,lo,hi,c=fixed_budget(p,.05);self.assertEqual(s.sum(),5);self.assertTrue(np.array_equal(np.flatnonzero(s),np.arange(5)));self.assertEqual(lo.sum(),0);self.assertEqual(hi.sum(),100)
 def test_shift(self):
  a=np.zeros((2,4));a[0,1]=1;self.assertTrue(np.allclose(shift_x_linear(a,0),a));q=shift_x_linear(a,.5);self.assertEqual(q[0,1],.5);self.assertEqual(q[0,2],.5)
 def test_boundary_uniform_fill(self):
  a=np.zeros((2,4));a[0,3]=1;u=np.ones_like(a)/a.size;p,l=shifted_probability([a],[1],u);self.assertAlmostEqual(l,1);self.assertTrue(np.allclose(p,u))
if __name__=='__main__':unittest.main()