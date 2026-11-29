import unittest,numpy as np,torch
from types import SimpleNamespace
from fouryear_data import build_data
from input_bandwidth_selection import (ball_union_mask,candidate_pass,evaluate_predictions,input_name,kde_candidate_pass,kde_predictions,selection_protocol,xy_features_band)
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import build_sparse_xyz

class InputBandwidthSelectionTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):
  c.d=build_data();c.xz,c.yz,c.ze,c.th,c.w,c.cuts,c.agg,_=build_projections(c.d);c.rec=build_sparse_xyz(c.d,c.ze);c.vol=np.diff(c.ze)[:,None,None]*c.d.areas[None]
 def test_raw_duplicate_and_positive_bands(self):
  raw=xy_features_band(self.d,"raw",None);np.testing.assert_array_equal(raw[:,:4],raw[:,4:]);a=xy_features_band(self.d,"gaussian",5);z=xy_features_band(self.d,"gaussian",80);self.assertFalse(np.array_equal(a[:,4:],z[:,4:]));self.assertFalse(np.array_equal(raw[:,4:],a[:,4:]))
 def test_80m_legacy_equivalence(self):
  from run_fouryear_kde_input import xy_features
  np.testing.assert_array_equal(xy_features_band(self.d,"gaussian",80),xy_features(self.d,True))
 def test_protocol_binds_mode_band_seed(self):
  a=selection_protocol(self.d,"raw",None,42);b=selection_protocol(self.d,"gaussian",5,42);c=selection_protocol(self.d,"gaussian",5,43);self.assertEqual(len({a["protocol_sha256"],b["protocol_sha256"],c["protocol_sha256"]}),3)
 def test_ball_union_deduplicates(self):
  e=next(e for day in self.d.events for e in day);m1=ball_union_mask(self.d,self.ze,[e],20);m2=ball_union_mask(self.d,self.ze,[e,e],20);np.testing.assert_array_equal(m1,m2)
 def test_kde_zero_keeps_z_smoothing_and_background(self):
  i,m,q=next(kde_predictions(self.d,self.rec,self.vol,0,10,ids=[int(self.d.splits["validation"][0])]));np.testing.assert_allclose(q.sum((1,2,3)),1,atol=1e-12);self.assertTrue(np.all(q>0));self.assertTrue(any(np.count_nonzero(q[g].sum((1,2))>0)>1 for g in range(4)))
 def test_fixed_tolerances(self):
  ref={"xyz_nll_per_event":10,"daily_mae":2,"volume_coverage_5pct":.2,"volume_coverage_10pct":.3,"ball20_probability_mass":.1};q=dict(ref);q.update(xyz_nll_per_event=10.099,daily_mae=2.099,volume_coverage_5pct=.181,volume_coverage_10pct=.281);self.assertTrue(candidate_pass(q,ref)[0]);q["xyz_nll_per_event"]=10.10001;self.assertFalse(candidate_pass(q,ref)[0])
 def test_kde_rule_excludes_fixed_total_mae(self):
  ref={"xyz_nll_per_event":10,"daily_mae":2,"volume_coverage_5pct":.2,"volume_coverage_10pct":.3,"ball20_probability_mass":.1};q=dict(ref);q["daily_mae"]=999;self.assertTrue(kde_candidate_pass(q,ref)[0]);self.assertNotIn("daily_mae",kde_candidate_pass(q,ref)[1])
 def test_stream_single_pass_matches_precomputed_and_checks_order(self):
  edges=np.array([0.,5.,10.]);areas=np.full((2,2),25.);ev0=(2,0,0,0,1,"r0",2.5,2.5,2.5);ev1=(3,1,1,1,1,"r1",7.5,7.5,7.5);d=SimpleNamespace(x_edges=edges,y_edges=edges,z_edges=edges,areas=areas,days=np.array(["2022-01-01","2022-01-02"]),splits={"validation":np.array([0,1])},events=[[ev0],[ev1]])
  p=np.full((4,2,2,2),1/8.,dtype=np.float64);mu=np.array([1.,1.,1.,1.]);dense=[(0,mu.copy(),p.copy()),(1,mu.copy(),p.copy())];vol=np.full((2,2,2),125.)
  a,da,ca=evaluate_predictions(d,None,edges,vol,iter(dense),"x",42,[0]);b,db,cb=evaluate_predictions(d,None,edges,vol,((i,m.copy(),q.copy()) for i,m,q in dense),"x",42,[0]);self.assertEqual(a,b);self.assertEqual(da,db);np.testing.assert_allclose(ca["2022-01-01"]["xy"],cb["2022-01-01"]["xy"],rtol=1e-8,atol=1e-10)
  with self.assertRaises(RuntimeError):evaluate_predictions(d,None,edges,vol,iter(dense[::-1]),"x",42)

if __name__=="__main__":unittest.main()