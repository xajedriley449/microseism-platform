import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_cross_projection_diagnostic import *
class Tests(unittest.TestCase):
 def test_projection_and_nll_identity(self):
  p=np.arange(1,25,dtype=float).reshape(2,3,4);p/=p.sum();z,y,x=1,2,3;xy,xz,yz=projections(p);self.assertAlmostEqual(p.sum(),1);self.assertAlmostEqual(-np.log(p[z,y,x]),-np.log(xy[y,x])-np.log(p[z,y,x]/xy[y,x]));self.assertAlmostEqual(xy.sum(),xz.sum());self.assertAlmostEqual(xz.sum(),yz.sum())
 def test_nonuniform_overlap_and_density_peak(self):
  e=np.array([0,5,20.]);q=np.array([.4,.6]);self.assertAlmostEqual(overlap_mass(q,e,5,10),.8);self.assertEqual(conditional_axis(q,e,5,0)['density_peak_index'],0)
 def test_marginal_hit_does_not_force_joint_hit(self):
  p=np.zeros((2,2,2));p[0,0,1]=.5;p[0,1,0]=.5;p[1,0,0]=1e-6;p/=p.sum();xy,xz,yz=projections(p);self.assertGreater(xy[0,0],0);self.assertLess(p[1,0,0],1e-5)
if __name__=='__main__':unittest.main()