import numpy as np
from src.vertical_height_encoding_diagnosis import weighted_and_daily,layer_mass,event_pair_status,empirical_cdf

def test_weighted_and_daily_are_distinct():
    d,w=weighted_and_daily([{'x':0,'events':1},{'x':1,'events':9}],'x')
    assert d==.5 and w==.9

def test_layer_mass_conserves_and_density_uses_thickness():
    m,d=layer_mass(np.array([.2,.8]),np.array([[1,.25],[0,.75]]),np.array([2.,6.]))
    assert np.allclose(m,[.4,.6]) and np.allclose(d,[.2,.1]) and np.isclose(m.sum(),1)

def test_event_pair_identity_and_empirical_cdf():
    e={'z_index':0,'horizontal_index':1};m={'P':np.array([[0,0]]),'A':np.array([[0,1]]),'B':np.array([[0,0]])}
    q=event_pair_status(e,m);assert q['A_vs_P']=='rescued' and q['B_vs_A']=='lost' and q['B_vs_P']=='common_miss'
    assert np.allclose(empirical_cdf([-1,1,3],[0,2]),[0,.5,1])