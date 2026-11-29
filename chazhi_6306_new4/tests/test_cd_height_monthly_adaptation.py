import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from cd_height_monthly_adaptation import *
class Tests(unittest.TestCase):
 def test_months_and_causality(self):
  self.assertEqual(len(month_starts()),13);days=np.array(['2022-09-30','2022-10-03','2023-01-01'],dtype='datetime64[D]');s=[{'id':i} for i in range(3)];r,o=causal_pools(s,days,'2023-01-01');self.assertEqual(r.tolist(),[1]);self.assertEqual(o.tolist(),[0])
 def test_sampling_weights_and_duplicates(self):
  ix,w=sample_slots(np.array([2]),np.array([5]),np.random.default_rng(1));self.assertEqual(len(ix),32);self.assertAlmostEqual(float(w.sum()),1);self.assertEqual(set(ix),{2,5})
 def test_future_mutation_no_effect(self):
  d=np.array(['2022-12-31','2023-01-01']);a=[{'id':0},{'id':1}];self.assertEqual(causal_pools(a,d,'2023-01-01')[0].tolist(),[0]);a[1]['z']=999;self.assertEqual(causal_pools(a,d,'2023-01-01')[0].tolist(),[0])
if __name__=='__main__':unittest.main()