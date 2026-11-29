import sys,unittest,torch,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from xy_cross_stripe_diagnostic import stripe_stats,area_mask

class Tests(unittest.TestCase):
 def test_stripe_orientation(self):
  v=np.ones((4,5),bool);r=np.arange(4.)[:,None]*np.ones((1,5));c=np.ones((4,1))*np.arange(5.)
  self.assertGreater(stripe_stats(r,v)['row_variance_fraction'],.99)
  self.assertGreater(stripe_stats(c,v)['column_variance_fraction'],.99)
 def test_area_mask(self):
  p=np.array([[.9,.1]]);a=np.array([[1.,9.]])
  self.assertTrue(area_mask(p,a,.1)[0,0])
if __name__=='__main__':unittest.main()