import unittest,torch

class TestAxis(unittest.TestCase):
 def test_z_marginal_and_old_axis_detected(self):
  lxy=torch.log_softmax(torch.arange(24,dtype=torch.float32).reshape(2,3,4),dim=(1 if False else 0))
  lxy=torch.log_softmax(torch.arange(24,dtype=torch.float32).reshape(2,-1),dim=1).reshape(2,3,4)
  hz=torch.arange(2*5*3*4,dtype=torch.float32).reshape(2,5,3,4)/17
  good=lxy[:,None]+hz-torch.logsumexp(hz,1,keepdim=True)
  torch.testing.assert_close(torch.logsumexp(good,1),lxy)
  bad=lxy[:,None]+hz-torch.logsumexp(hz,0,keepdim=True)
  self.assertGreater(float((torch.logsumexp(bad,1)-lxy).abs().max()),.1)
 def test_batch_axis_matches(self):
  lxy=torch.randn(2,4,3,2);hz=torch.randn(2,4,5,3,2)
  bat=lxy[:,:,None]+hz-torch.logsumexp(hz,2,keepdim=True)
  for b in range(2):
   one=lxy[b,:,None]+hz[b]-torch.logsumexp(hz[b],1,keepdim=True)
   torch.testing.assert_close(one,bat[b])
if __name__=="__main__":unittest.main()