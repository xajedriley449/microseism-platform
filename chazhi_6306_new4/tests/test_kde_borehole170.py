import unittest,numpy as np
from domain_data import build_data
from kde_borehole170 import load_layers,assign_layer,layer_fractions,precompute,event_table

class Borehole170Tests(unittest.TestCase):
 @classmethod
 def setUpClass(c):c.d=build_data();c.l=load_layers();c.p=precompute(c.d,c.l)
 def test_layers_and_thin_intersections(self):
  self.assertEqual(len(self.l),15);self.assertEqual(len({x['lithology'] for x in self.l}),8);f=layer_fractions(self.d.z_edges,self.l);np.testing.assert_allclose(f.sum(0),1,atol=1e-12);self.assertTrue(np.all(f.sum(1)>0));self.assertAlmostEqual(self.l[13]['thickness_m'],.61,places=6)
 def test_boundary_convention(self):
  self.assertEqual(assign_layer(-559.19,self.l),1);self.assertEqual(assign_layer(-559.190001,self.l),1);self.assertEqual(assign_layer(-659.61,self.l),14)
 def test_event_assignment_and_sources(self):
  e=event_table(self.d,self.l,self.p);self.assertEqual(len(e),13332);self.assertEqual(len({x['source_row'] for x in e}),13332);self.assertTrue(all(x['layer_index']>=0 for x in e))
 def test_transfer_conservation_and_noz_grid_crossing(self):
  e=event_table(self.d,self.l,self.p)[0];self.assertGreater(e['unit'][0].sum(),0);self.assertGreater(e['unit'][1].sum(),0)
  # 关闭Z平滑仍可因一个5m体素跨界而分给多个层。
  self.assertTrue(any(np.count_nonzero(self.p['transfer'][1,z]>1e-12)>1 for z in range(self.p['transfer'].shape[1])))
if __name__=='__main__':unittest.main()