import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from baseline_stable_improvement import causal_features,metrics,choose_epoch
class T(unittest.TestCase):
 def test_causal(self):
  y=np.array([0.,1.,0.,2.]);H=np.zeros((4,2));m=np.zeros(4);a=causal_features(y,H,m);y[3]=99;self.assertTrue(np.array_equal(a[3],causal_features(y,H,m)[3]))
 def test_choice(self):
  b={'nll':1,'mae':1,'rmse':1};self.assertEqual(choose_epoch([{'epoch':0,'nll':1,'mae':1,'rmse':1}],b)['epoch'],0)
if __name__=='__main__':unittest.main()