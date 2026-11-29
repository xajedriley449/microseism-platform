import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import face_roi_multiscale_evaluation as f
class T(unittest.TestCase):
 def test_once_sort_tie_and_unequal_volume(self):
  p=np.array([[[.25,.75]]]);v=np.array([[[1.,3.]]]);e=[(2,0,0,0,1)];h,_=f.sorted_budget_hits(p,v,e,[2]);self.assertAlmostEqual(h[0],.5)
 def test_outside_only_denominator_kept(self):
  p=np.ones((1,1,2))/2;v=np.ones_like(p);e=[(2,0,0,1,1)];roi={"R":{"xy_mask":np.array([[1,0]],bool)}};m,b=f.evaluate("x",1,"d","C",1,p,e,v,roi);r=[x for x in b if x["window"]=="R"][0];self.assertEqual((r["N_in_denominator"],r["N_all_denominator"],r["expected_hits"]),(0,1,0))
 def test_combine_rate_weighted(self):
  p=np.zeros((4,1,1,2));p[2,0,0,0]=1;p[3,0,0,1]=1;r,q=f.combine([0,0,1,3],p,(2,3));self.assertEqual(r,4);np.testing.assert_allclose(q.ravel(),[.25,.75])
 def test_poisson_zero_failure(self):self.assertEqual(f.poisson(0,1),"inf")
 def test_budget_exceeds(self):self.assertIsNone(f.sorted_budget_hits(np.array([1.]),np.array([1.]),[],[2])[0][0])
if __name__=="__main__":unittest.main()