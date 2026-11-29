import unittest,numpy as np
from src.cd_location_history_diagnostic import *

class TestHistoryDiagnostic(unittest.TestCase):
 def test_history_union_and_last_frame(self):
  a,b=history_indices(20);self.assertEqual(a.tolist(),list(range(11,20)));self.assertEqual(b.tolist(),[17,18,19])
 def test_tie_interval_and_fraction(self):
  p=np.array([.4,.3,.3]);v=np.ones(3);self.assertEqual(tie_rank_interval(p,v,(1,)),(1/3,1.0))
  f=tie_fraction_selection(p,v,2/3);np.testing.assert_allclose(f,[1,.5,.5]);self.assertAlmostEqual(f.sum(),2)
 def test_distance_and_overlap(self):
  self.assertEqual(nearest_distance((0,0,0),[(3,4,0)]),5)
  self.assertAlmostEqual(top_overlap(np.array([2.,1.]),np.array([2.,1.]),np.ones(2),.5),1)
  self.assertEqual(expected_coverage([(2,0,1,1,1,'x')],np.array([[0,.2],[.3,.4]])),.4)
  self.assertAlmostEqual(nearest_selected_distance_xy((0,0),np.array([[0,1],[0,0]]),[-1,1,3],[-1,1,3]),2)

if __name__=='__main__':unittest.main()