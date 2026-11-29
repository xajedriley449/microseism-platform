import unittest,numpy as np
from run_stage_a import entropy,t_axis,pair_fraction
class Tests(unittest.TestCase):
 def test_t_axis(self):
  p=np.array([.2,.3,.5]);q=t_axis(p,np.array([0,1,1]),1);self.assertAlmostEqual(q.sum(),1);self.assertEqual(q[0],0)
 def test_entropy(self):self.assertAlmostEqual(entropy(np.array([1.,0.])),0)
 def test_pair_proxy(self):
  e=(2,0,0,0,1,'1',0.,0.,0.,1.,'x');f=(2,0,0,0,1,'2',100.,0.,0.,1.,'y');self.assertEqual(pair_fraction([e,f],5,2.5)[0],1)
if __name__=='__main__':unittest.main()