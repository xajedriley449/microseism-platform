import math
import numpy as np
from singleview_synthesis_complementarity import *

def test_patterns_partition_and_sets():
 rows=[{'xy_hit':a,'xz_hit':b,'yz_hit':c,'pattern':hit_pattern(a,b,c)} for a,b,c in [(0,0,0),(0,1,0),(0,0,1),(0,1,1),(1,0,0),(1,1,1)]]
 q=summarize_hits(rows);assert sum(q[f'pattern_{i:03b}'] for i in range(8))==6
 assert q['xy_miss_profile_any_hit_count']==3 and q['xy_miss_profile_both_hit_count']==1
 assert q['xy_xz_intersection']<=q['xy_hit'] and q['xy_xz_intersection']<=q['xy_xz_union']

def test_zero_denominator_is_na():
 q=summarize_hits([{'xy_hit':1,'xz_hit':1,'yz_hit':0,'pattern':'110'}]);assert math.isnan(q['xy_miss_profile_any_hit_rate'])

def test_js_symmetry_and_identity():
 p=np.array([.2,.3,.5]);q=np.array([.1,.7,.2]);assert js_divergence(p,p)==0;assert np.isclose(js_divergence(p,q),js_divergence(q,p))

def test_marginals_mass_and_axes():
 p=np.arange(6,dtype=float).reshape(2,3)+1
 for v in ('XY','XZ','YZ'):
  q=mass_marginals(p,v);assert all(np.isclose(x.sum(),p.sum()) for x in q.values())
