import sys,unittest,numpy as np,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from input_target_factorial import axis_mass,Supervision
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
class TestFactorial(unittest.TestCase):
 @classmethod
 def setUpClass(c):c.d=build_data();c.xz,c.yz,c.ze,*_=build_projections(c.d)
 def test_axis_mass_boundary(self):
  for x in (self.d.x_edges[0],self.d.x_edges[-1],self.d.x_edges[0]+2.3):
   q=axis_mass(self.d.x_edges,x,80);self.assertLess(abs(q.sum()-1),1e-5);self.assertTrue((q>=0).all())
 def test_target_mass(self):
  s=Supervision(self.d,self.ze,torch.device("cpu"));ids=[int(self.d.splits["validation"][0])];n=sum(e[4] for e in self.d.events[ids[0]])
  for k,(px,py,pz) in s.axes.items():self.assertLess(float(abs((px[s.by_day[ids[0]]].sum(1)*py[s.by_day[ids[0]]].sum(1)*pz[s.by_day[ids[0]]].sum(1)*s.w[s.by_day[ids[0]]]).sum()-n))/max(1,n),1e-5)
 def test_zero_day(self):
  s=Supervision(self.d,self.ze,torch.device("cpu"));i=next(i for i in self.d.splits["validation"] if not self.d.events[int(i)]);e,b=s.event_ids([int(i)]);self.assertEqual(len(e),0)
if __name__=="__main__":unittest.main()