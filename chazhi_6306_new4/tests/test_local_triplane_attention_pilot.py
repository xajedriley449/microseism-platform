import unittest,torch
from src.local_triplane_attention_pilot import *

class TestPilot(unittest.TestCase):
 def setUp(self):torch.manual_seed(1);self.f=(torch.randn(2,4,3,4),torch.randn(2,4,2,4),torch.randn(2,4,2,3));self.base=(torch.log_softmax(torch.randn(2,4,3,4).flatten(2),2).reshape(2,4,3,4),torch.randn(2,4,2,4),torch.randn(2,4,2,3),torch.zeros(2))
 def test_counts(self):
  b,c=initialize_pair();self.assertEqual(parameter_count(b),894);self.assertEqual(parameter_count(c),892)
 def test_common_identical_and_zero(self):
  b,c=initialize_pair();self.assertTrue(all(torch.equal(x,y) for x,y in zip(b.common.state_dict().values(),c.common.state_dict().values())));self.assertEqual(float(chunk_scores(b,*self.f,0,2).abs().max()),0);self.assertEqual(float(chunk_scores(c,*self.f,0,2).abs().max()),0)
 def test_normalization(self):
  b,_=initialize_pair();lp=corrected_logprob(b,*self.f,*self.base,chunk=1);torch.testing.assert_close(lp.exp().sum((2,3,4)),torch.ones(2,4))
 def test_chunk_dense(self):
  b,_=initialize_pair();b.out.weight.data.normal_();a=corrected_logprob(b,*self.f,*self.base,chunk=1);q=corrected_logprob(b,*self.f,*self.base,chunk=2);torch.testing.assert_close(a,q)
 def test_attention_axis_and_gradient(self):
  _,c=initialize_pair();c.out.weight.data.normal_();lp=corrected_logprob(c,*self.f,*self.base,chunk=1);(-lp[0,2,0,0,0]).backward();self.assertIsNotNone(c.q.weight.grad);self.assertGreater(float(c.q.weight.grad.abs().sum()),0)
 def test_mu_invariance(self):
  b,_=initialize_pair();lp=corrected_logprob(b,*self.f,*self.base);mu=torch.rand(2,4);torch.testing.assert_close((mu[:,:,None,None,None]*lp.exp()).sum((2,3,4)),mu)
 def test_objective_dense_gradient(self):
  b,_=initialize_pair();b.out.weight.data.normal_();ev=torch.tensor([[0,2,1,1,2,3],[1,3,0,2,1,1]]);q=exact_chunked_objective(b,*self.f,*self.base,ev,1,False).sum();q.backward();g=b.out.weight.grad.clone();b.zero_grad();lp=corrected_logprob(b,*self.f,*self.base,chunk=2);d=-3*lp[0,2,1,1,2]-lp[1,3,0,2,1];d.backward();torch.testing.assert_close(q,d);torch.testing.assert_close(g,b.out.weight.grad)
 def test_checkpoint_gradient(self):
  b,_=initialize_pair();b.out.weight.data.normal_();ev=torch.tensor([[0,2,1,1,2,3]]);q=exact_chunked_objective(b,*self.f,*self.base,ev,1,False).sum();q.backward();g=b.out.weight.grad.clone();b.zero_grad();exact_chunked_objective(b,*self.f,*self.base,ev,1,True).sum().backward();torch.testing.assert_close(g,b.out.weight.grad)

if __name__=='__main__':unittest.main()