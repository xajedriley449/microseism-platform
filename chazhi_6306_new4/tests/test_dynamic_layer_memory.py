import unittest, numpy as np
from src.dynamic_layer_memory import *

class TestDynamicLayerMemory(unittest.TestCase):
 def test_causal_and_restore(self):
  x=np.zeros((8,2));x[3,0]=2;s,p,_=causal_predictions(x,[1,1]);x2=x.copy();x2[7,1]=99;_,q,_=causal_predictions(x2,[1,1]);self.assertTrue(np.array_equal(p['14'][:7],q['14'][:7]))
 def test_mapping_mass_and_thin(self):
  I=[{'top_z_m':2,'bottom_z_m':1},{'top_z_m':1,'bottom_z_m':0}];p=interval_to_grid([.2,.8],I,np.array([0,.5,1,2.]));self.assertAlmostEqual(p.sum(),1);self.assertTrue(np.all(p>=0))
 def test_prefix_and_w1(self):
  e=np.array([0,1,3.]);m,a=height_prefix([.9,.1],e,.5);self.assertEqual(a,1);self.assertEqual(center_w1([1,0],[1,0],e),0)
if __name__=='__main__':unittest.main()