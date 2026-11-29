import numpy as np
from src.vertical_prediction_diagnostics import components,longest_vertical,layer_overlap,continuous_layer,common_miss

def test_components_four_neighbor_and_nonuniform_span():
    m=np.array([[1,0],[1,1],[0,0],[0,1]],bool);z=np.array([0,1,3,6,10.]);a=np.diff(z)[:,None]*np.ones((1,2))
    q=components(m,a,z);assert q['components']==2 and q['area_weighted_vertical_span_m']>0
    per,mx,j=longest_vertical(m,z);assert mx==4 and j==1

def test_mass_area_and_layer_mapping():
    z=np.array([0,2,5.]);L=[{'bottom_z_m':1,'top_z_m':4}];f=layer_overlap(z,L)
    assert np.allclose(f.sum(0),1) and np.allclose(f[0],[.5,2/3])
    assert continuous_layer(2,L)==0 and continuous_layer(4.5,L)==1

def test_common_miss_identity():
    e=[{'event_id':'a','z_index':0,'horizontal_index':0},{'event_id':'b','z_index':0,'horizontal_index':1}]
    n=np.array([[1,0]],bool);p=np.array([[0,1]],bool);c,r,l=common_miss(e,n,p)
    assert not c and r=={'b'} and l=={'a'}