import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import numpy as np
import training_face_relative_distribution as f

class T(unittest.TestCase):
 def test_empirical_inverse_no_interpolation(self):
  self.assertEqual(f.empirical_quantile([1,2,9,10],.5),2);self.assertEqual(f.round5(6),10)
 def test_directional_distances(self):self.assertEqual(f.distances(-7,-2,0,5),(7,0,2,0))
 def test_strict_grid_edge(self):
  e=np.array([0.,5.,10.]);np.testing.assert_array_equal(f.strict_cells(e,0,5),[1,0])
 def test_zero_width_and_last_edge(self):
  e=np.array([0.,5.,7.]);np.testing.assert_array_equal(f.strict_cells(e,7,7,7),[0,1])
 def test_joint_not_marginal_product(self):
  ev=[{"date":"a"},{"date":"a"},{"date":"b"}];self.assertEqual(f.weighted_coverage(ev,[1,0,1]),2/3);self.assertEqual(f.weighted_coverage(ev,[1,0,1],True),.75)
 def test_dminus1_invalid(self):
  q,why,_=f.dminus1("2021-01-02",{"2021-01-01":{"chainage_status":"interpolated"}});self.assertIsNone(q);self.assertIn("not_reported",why)
 def test_energy_boundaries(self):self.assertEqual([f.energy_level(x) for x in (999,1000,10000,100000)],[0,1,2,3])
if __name__=="__main__":unittest.main()