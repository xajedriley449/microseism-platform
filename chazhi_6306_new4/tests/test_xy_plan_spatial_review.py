import unittest,numpy as np
from src.xy_plan_spatial_review import *
class Tests(unittest.TestCase):
 def test_bootstrap_custom_index_method(self):
  rows=[]
  for method,v in [('grid',1.),('hotspot',.5)]:
   rows.append({'source_row':'x','method':method,'month':'2022-01','xy_nll':v,'hit_0p05':1,'distance_0p05':v})
  out,_=full_month_bootstrap(rows,['2022-01'],[('hotspot','grid')],['xy_nll'],10,42,index_method='grid')
  self.assertAlmostEqual(out[0]['point_estimate'],-.5)
 def test_integer_filter_differs_from_float(self):
  a=np.zeros((9,13),np.int64);a[4,6]=1;o,r,q=integer_smoothing_audit(a,1);self.assertEqual(o.dtype,a.dtype);self.assertGreater(np.abs(o-r).max(),0)
 def test_geometry_connectivity_boundary(self):
  m=np.array([[1,0],[0,1]],bool);p=np.ones((2,2))/4;self.assertEqual(region_geometry(m,p,4)['components'],2);self.assertEqual(region_geometry(m,p,8)['components'],1);self.assertEqual(boundary_length(np.ones((2,2),bool)),8*5)
 def test_rank_tie(self):
  q=rank_area(np.ones((2,3))/6,1,2);self.assertEqual(q['area_lower_fraction'],0);self.assertEqual(q['area_upper_fraction'],1);self.assertEqual(q['area_fixed_fraction'],1)
 def test_full_month_zero_and_p90(self):
  e=[]
  for s,m,a,b in [('a','2022-01',1,3),('b','2022-01',4,2)]:
   e +=[{'source_row':s,'month':m,'method':'P','x':a,'distance_0p05':a},{'source_row':s,'month':m,'method':'L','x':b,'distance_0p05':b}]
  z,_=full_month_bootstrap(e,['2022-01','2022-02'],[('P','L')],['x','distance_p90_source_0p05'],50,42);self.assertTrue(any(r['zero_event_resamples']>0 for r in z));self.assertAlmostEqual(z[1]['point_estimate'],np.percentile([1,4],90)-np.percentile([3,2],90))
if __name__=='__main__':unittest.main()