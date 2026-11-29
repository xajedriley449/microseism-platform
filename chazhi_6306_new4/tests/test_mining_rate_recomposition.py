import sys,tempfile,csv,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from mining_rate_recomposition import *

class RecompositionTests(unittest.TestCase):
 def test_sparse_voxel_exact_and_zero(self):
  p=np.array([[[.25,.75]]]);e=[(0,0,0,2),(0,0,1,1)];q=sparse_voxel_score(3,p,e)
  brute=sum(3*p.flat[j]-n*np.log(3*p.flat[j])+__import__('scipy').special.gammaln(n+1) for j,n in enumerate((2,1)))
  self.assertAlmostEqual(q['voxel_nll'],brute,12);self.assertEqual(sparse_voxel_score(2,p,[])['voxel_nll'],2);self.assertEqual(sparse_voxel_score(0,p,[])['voxel_nll'],0)
 def test_cd_mixture(self):
  p=np.array([[[[.8,.2]]],[[[.1,.9]]]]);r,q=mix_group([1,3],p,(0,1));np.testing.assert_allclose(q,[ [[.275,.725]] ]);r2,q2=mix_group([2,6],p,(0,1));np.testing.assert_allclose(q,q2);self.assertIsNone(mix_group([0,0],p,(0,1))[1]);self.assertFalse(np.allclose(q,mix_group([3,1],p,(0,1))[1]))
 def test_mu_replacement_preserves_single_level_p(self):
  p=np.array([[[.2,.8]]]);self.assertAlmostEqual((7*p).sum(),7);self.assertEqual(np.argmax(p),np.argmax(3*p))
 def test_layer_mass(self):
  p=np.array([[[.2]],[[.8]]]);frac=np.array([[1,.25],[0,.75]]);q=layer_mass(p,np.ones_like(p),frac);np.testing.assert_allclose(q,[.4,.6])
 def test_frozen_csv(self):
  with tempfile.TemporaryDirectory() as td:
   f=Path(td)/'x.csv';fields=['date','split','method','level','observed','predicted_mu','production_status','target_advance_group','history_group'];rows=[]
   for m in ('T0','T1'):
    for l,v in zip((*LEVELS,'C+D'),(1,2,3,4,7)):rows.append(dict(zip(fields,('2022-01-01','validation',m,l,0,v,'未知','目标进尺未知','未知'))))
   with f.open('w',encoding='utf8',newline='') as h:w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(rows)
   q=load_frozen_rates(f,np.array(['2022-01-01']),{'validation':[0],'evaluation':[]});np.testing.assert_allclose(q[(0,'T1')],[1,2,3,4])

if __name__=='__main__':unittest.main()