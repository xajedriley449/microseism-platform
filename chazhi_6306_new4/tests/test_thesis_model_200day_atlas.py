import unittest, numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import thesis_model_200day_atlas as a

class AtlasTests(unittest.TestCase):
    def test_sampling_unique_event_independent(self):
        c,s=a.select_200(1461)
        self.assertEqual((len(c),len(s),len(set(s))),(291,200,200))
        self.assertEqual((s[0],s[-1]),(9,1459))
        self.assertTrue(set(np.diff(s))<={5,10})
    def test_combination_and_projection(self):
        p=np.zeros((4,2,2,2)); p[2,0]=.125; p[2,1]=.125; p[3]=.125
        f,mu=a.combine_cd(np.array([0,0,2,3]),p)
        self.assertAlmostEqual(f.sum(),mu)
        self.assertTrue(all(abs(x.sum()-mu)<1e-12 for x in a.projections(f).values()))
        r=a.projections(f,(0,1,0,2)); self.assertTrue(all(abs(x.sum()-f[:,:1].sum())<1e-12 for x in r.values()))
    def test_density_budget_nonuniform(self):
        p=np.array([.5,.5]); v=np.array([1.,10.]); q=a.density_budget(p,v,1.)
        np.testing.assert_allclose(q,[1,0])

if __name__=="__main__": unittest.main()