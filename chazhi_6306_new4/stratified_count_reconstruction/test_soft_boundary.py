import unittest,sys
from pathlib import Path
import numpy as np
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/"src"),str(Path(__file__).resolve().parent)]
from compare_soft_boundary import smooth_weight,unit_z,components,field
from compare_peak_preservation import fields,merge_original
class SoftBoundaryTests(unittest.TestCase):
 def setUp(self):
  self.L=[{"layer":6,"top_z_m":0.,"bottom_z_m":-5.,"lithology":"a"},{"layer":7,"top_z_m":-5.,"bottom_z_m":-10.,"lithology":"b"}];self.z=np.array([-10.,-7.,-5.,-2.,0.]);self.x=np.array([0.,5.,10.]);self.y=np.array([0.,5.,10.])
 def test_endpoints(self):
  g,t,u=unit_z(-5.,self.z,self.L,5);self.assertTrue(np.allclose(u,g));g,t,u=unit_z(-9.99,self.z,self.L,2.5);self.assertTrue(np.allclose(u,t))
 def test_nonnegative_total(self):
  for z in (-9.9,-5.1,-5.,-4.9,-.1):
   g,t,u=unit_z(z,self.z,self.L,5);self.assertGreaterEqual(u.min(),0);self.assertAlmostEqual(u.sum(),1)
 def test_continuity(self):
  for d in (2.5,5,10):
   a=unit_z(-5-.00001,self.z,self.L,d)[2];b=unit_z(-5+.00001,self.z,self.L,d)[2];self.assertLess(.5*abs(a-b).sum(),1e-4)
 def test_real_reconstruction_linearity_and_xy(self):
  e=(2,None,None,None,None,1,4.,4.,-4.,1.,"x")
  out=[];gxy=[]
  for n in (1,3,5):
   xyz,px,py,g,t,u,_,_=components([e]*n,self.x,self.y,self.z,self.L);out.append(field(u[5],px,py));gxy.append(field(g,px,py).sum(0))
  self.assertTrue(np.allclose(out[1],3*out[0]));self.assertTrue(np.allclose(out[2],5*out[0]));self.assertTrue(np.allclose(out[0].sum(0),gxy[0]))
 def test_old_G_T_reproduced(self):
  e=[(2,None,None,None,None,"1",4.,4.,-4.,1.,"x")];old,_=fields(e,self.x,self.y,self.z,5,2.5,self.L);xyz,px,py,g,t,u,_,_=components(e,self.x,self.y,self.z,self.L);self.assertTrue(np.allclose(old["G"],field(g,px,py)));self.assertTrue(np.allclose(old["T"],field(t,px,py)))
 def test_thin_layer_and_original_merge(self):
  L=[{"layer":6,"top_z_m":0.,"bottom_z_m":-.2,"lithology":"thin"},{"layer":7,"top_z_m":-.2,"bottom_z_m":-10.,"lithology":"thick"}];ze=np.array([-10.,-5.,-.2,0.]);g,t,u=unit_z(-.1,ze,L,5);self.assertAlmostEqual(t[-1],1);a=field(u[None,:],np.array([[.5,.5]]),np.array([[.5,.5]]));self.assertAlmostEqual(merge_original(a,ze,np.array([-10.,-5.,0.])).sum(),1)
if __name__=="__main__":unittest.main()