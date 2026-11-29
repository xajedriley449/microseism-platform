import unittest, numpy as np,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from xy_segment_distance_ablation import finite_segment_distance,endpoint_group
class T(unittest.TestCase):
 def test_inside(self):self.assertEqual(finite_segment_distance(3,5,0,0,10),3)
 def test_endpoint(self):self.assertEqual(finite_segment_distance(3,10,0,0,10),3)
 def test_outside(self):self.assertAlmostEqual(finite_segment_distance(3,14,0,0,10),5)
 def test_non_decrease(self):
  x=np.array([1.,2.]);y=np.array([-3.,5.]);d=finite_segment_distance(x,y,0,0,10);self.assertTrue(np.all(d>=abs(x)))
 def test_groups(self):self.assertEqual(endpoint_group(0,5,0,0,10),'endpoint_inside');self.assertEqual(endpoint_group(0,11,0,0,10),'endpoint_outside');self.assertEqual(endpoint_group(0,5,0,0,10,False),'geometry_invalid')
if __name__=='__main__':unittest.main()