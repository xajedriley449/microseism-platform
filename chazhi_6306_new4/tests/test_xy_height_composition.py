import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parents[1]/"src"))
import numpy as np,torch
from xy_height_composition import *

def test_boundaries_unknown_and_capacity_conservation():
    I=equal_height_intervals(-15,0,15)
    q=assign_half_open([-15,-14,-1,0,1],I)
    assert tuple(q)==(0,1,14,14,15)
    class D:pass
    d=D();d.days=np.array(['a']);d.events=[[(0,0,0,'s',0,0,-7,1,'e')]];d.counts=np.zeros((1,4,1,1),int);d.counts[0,0,0,0]=1
    z,_=build_sparse_groups(d,'P_capacity',-15,0);assert raw_conservation(d,z,(1,1))<1e-6

def test_grouped_true_conservation_and_unknown():
    class D:pass
    d=D();d.days=np.array(['a']);d.events=[[(0,0,0,'s',0,0,-7,1,'e'),(2,0,0,'t',0,0,2,1,'f')]];d.counts=np.zeros((1,4,1,1),int);d.counts[0,0,0,0]=1;d.counts[0,2,0,0]=1
    z,m=build_sparse_groups(d,'P_height',-15,0);assert raw_conservation(d,z,(1,1))==0 and m['unknown_events']==1

def test_expanded_initial_output_and_parameter_count():
    from xy_clean_legacy_protocol import XYModel
    torch.manual_seed(4);old=XYModel(True);new=HeightXYModel();new.load_state_dict(expanded_state(old.state_dict()))
    x=torch.randn(2,9,2,5,7);xx=torch.cat((x,torch.randn(2,9,32,5,7)),2);c=torch.randn(2,20,5,7);a=torch.zeros(5,7)
    with torch.inference_mode():assert torch.equal(old(x,a,c),new(xx,a,c))
    assert sum(p.numel() for p in new.parameters())==10001

def test_area_prefix_and_no_future_window():
    p=np.arange(20).reshape(4,5);m=fixed_area_selection(p,.05);assert m.sum()==1 and m[3,4]
    base=np.zeros((12,2,1,1),np.float16);daily=[[] for _ in range(12)];daily[10]=[(0,0,0,0,99)]
    x=make_windows(base,daily,[10],[0,0],[1,1],'cpu');assert float(x[:, :, 2:].max())==0