import copy,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import numpy as np
from domain_data import build_data,build_projections,rolling_three_day_log_frames,history_sequence,cell_index

class DomainTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.d=build_data()
 def test_snapshot_and_recovered(self):
  self.assertEqual(self.d.metadata["selected_events"],13332);self.assertEqual(self.d.metadata["outside"],{"xy_only":264,"z_only":486,"xy_and_z":74});self.assertTrue({"211","1660"}<={q[5] for a in self.d.events for q in a})
 def test_boundaries_and_gap(self):
  self.assertEqual(cell_index(1470.,self.d.x_edges),303);self.assertEqual(cell_index(535.,self.d.y_edges),106);self.assertEqual(cell_index(-288.68,self.d.z_edges),74);self.assertGreater(sum(q[4] for a in self.d.events for q in a if 265<=q[7]<275),0)
 def test_projection_conservation(self):
  xz,yz,xyz=build_projections(self.d);t=self.d.counts.sum((2,3),dtype=np.int64);np.testing.assert_array_equal(xz.sum((2,3),dtype=np.int64),t);np.testing.assert_array_equal(yz.sum((2,3),dtype=np.int64),t)
 def test_history_causality(self):
  f=rolling_three_day_log_frames(self.d.counts);i=1000;a=history_sequence(f,i).copy();c=self.d.counts.copy();c[i:]+=1;b=history_sequence(rolling_three_day_log_frames(c),i);np.testing.assert_array_equal(a,b);self.assertRaises(ValueError,history_sequence,f,8)
 def test_split_totals(self):self.assertEqual(tuple(self.d.metadata["split_totals"].values()),(3425,1476,8431))
if __name__=="__main__":unittest.main()