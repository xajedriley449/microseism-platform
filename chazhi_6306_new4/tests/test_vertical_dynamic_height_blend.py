import unittest,numpy as np
from src.vertical_dynamic_height_blend import blend_height,select_lambda

class TestDynamicHeightBlend(unittest.TestCase):
 def test_identity_mass_marginal_condition(self):
  p=np.array([[.1,.2],[.3,.4]]);q=np.array([.6,.4])
  x,m=blend_height(p,q,0);self.assertTrue(np.array_equal(x,p));self.assertAlmostEqual(x.sum(),1);self.assertEqual(m['zero_rows'],0)
  y,_=blend_height(p,q,.5);self.assertTrue(np.allclose(y.sum(1),.5*p.sum(1)+.5*q));self.assertTrue(np.allclose(y/y.sum(1)[:,None],p/p.sum(1)[:,None]))
 def test_zero_row_uniform_and_selection(self):
  p=np.array([[0.,0.],[.4,.6]]);q=np.array([.2,.8]);y,m=blend_height(p,q,1);self.assertEqual(m['zero_rows'],1);self.assertTrue(np.allclose(y[0],[.1,.1]))
  rows=[{'lambda':0,'cd_nll':2,'d_nll':3},{'lambda':.25,'cd_nll':1,'d_nll':3},{'lambda':.5,'cd_nll':.5,'d_nll':3.1}]
  self.assertEqual(select_lambda(rows)['lambda'],.25)

if __name__=='__main__':unittest.main()