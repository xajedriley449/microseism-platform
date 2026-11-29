import unittest,numpy as np
from src.dynamic_height_neural_comparison import z_marginal,event_metrics,layer_overlap

class TestDynamicHeightNeuralComparison(unittest.TestCase):
 def test_axis_and_normalization(self):
  p=np.arange(24,dtype=float).reshape(2,3,4)+1;p/=p.sum((1,2))[:,None,None];z=z_marginal(p);self.assertEqual(z.shape,(2,3));np.testing.assert_allclose(z.sum(1),1)
 def test_density_and_last_cell_budget(self):
  ze=np.array([0.,5.,10.,10.93]);p=np.array([.2,.3,.5]);e={'z_index':2,'z_m':10.5,'source_row':'1','event_id':'x','level':'C'};r=event_metrics(p,[e],ze)[0];self.assertAlmostEqual(np.exp(-r['density_nll']),.5/.93);self.assertLessEqual(r['thickness_0p2_m'],.2*10.93+1e-12)
 def test_layer_overlap_mass(self):
  ze=np.array([0.,5.,10.]);L=[{'bottom_z_m':0.,'top_z_m':3.},{'bottom_z_m':3.,'top_z_m':10.}];o=layer_overlap(ze,L);np.testing.assert_allclose(o.sum(0),1);np.testing.assert_allclose(o@np.array([.4,.6]),[.24,.76])
if __name__=='__main__':unittest.main()