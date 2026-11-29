import numpy as np
from src.frozen_xy_profile_fusion import *

def test_a_condition_and_x_margin():
 p=np.array([[1.,0,3],[1,0,1]]);a=np.arange(1,10.).reshape(3,3);q,m=candidate_a(p,a);np.testing.assert_allclose(q.sum(0),a.sum(0)/a.sum());np.testing.assert_allclose(q[:,0]/q[:,0].sum(),p[:,0]/p[:,0].sum());assert m['zero_columns']==1
def test_b_nonsymmetric_and_x_margin():
 a=np.arange(1,13.).reshape(3,4);b=np.array([[1.,2.],[0,0],[4,1.]]);q,m=candidate_b(a,b);assert q.shape==(2,4);np.testing.assert_allclose(q.sum(0),a.sum(0)/a.sum());assert m['zero_rows']==1
def test_alpha_zero_identity_and_future_truth_independent():
 p=np.arange(1,13.).reshape(3,4);q=np.flip(p,0);np.testing.assert_array_equal(fuse(p,q,0),p/p.sum());assert np.allclose(fuse(p,q,.5).sum(),1)
def test_selection_constraints_and_tie():
 r=[{'alpha':0,'cd_density_nll':5,'d_density_nll':8,'coverage_5pct':.5},{'alpha':.1,'cd_density_nll':4,'d_density_nll':8,'coverage_5pct':.5},{'alpha':.25,'cd_density_nll':3,'d_density_nll':9,'coverage_5pct':.6}];assert select_alpha(r)['alpha']==.1
def test_shared_bootstrap_empty_month():
 r=[{'month':'2022-01','seed':s,'method':m,'events':1,'hits':int(m=='A'),'density_nll':1-int(m=='A')*.1} for s in (42,43,44) for m in ('P','A')];q=paired_month_bootstrap(r,'A','P','coverage',['2022-01','2022-02'],50);assert q['effective_resamples']>0