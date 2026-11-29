from datetime import date,timedelta
import unittest,numpy as np,torch
from mining_features import raw5
from mining_fusion import MiningFusionModel

def rows(vals,invalid=()):
 d=date(2023,1,1);return {(d+timedelta(i)).isoformat():{"advance":float(v),"valid":i not in invalid,"source_rows":str(i),"issues":""} for i,v in enumerate(vals)}
class MiningFusionTests(unittest.TestCase):
 def test_raw_values_masks_zero_run_restart(self):
  r=rows([2,0,0,0,0,0,3]);x,m,_,_=raw5("2023-01-09",r);self.assertEqual(x.tolist(),[3,3,5,0,1]);self.assertTrue(m.all())
  r=rows([2,0,0,0,0,0,0]);x,m,_,_=raw5("2023-01-09",r);self.assertEqual(x[3],6);self.assertTrue(m[3])
 def test_missing_not_zero_and_windows_invalid(self):
  x,m,_,_=raw5("2023-01-09",rows([2,1,1,1,1,1,0],{5}));self.assertFalse(m[1]);self.assertFalse(m[2]);self.assertFalse(m[3]);self.assertTrue(m[0])
 def test_future_causal(self):
  r=rows([1]*12);a=raw5("2023-01-09",r)[0];r["2023-01-08"]["advance"]=999;r["2023-01-09"]["advance"]=999;np.testing.assert_array_equal(a,raw5("2023-01-09",r)[0])
 def test_zero_initialized_branch_neutral(self):
  area=np.ones((2,3),np.float32);agg=np.ones((2,4),np.float32)/2;m=MiningFusionModel(area,np.ones(3,bool),np.ones(2,bool),np.ones(2,bool),agg,np.ones(2));self.assertEqual(torch.count_nonzero(m.mining[-1].weight),0)