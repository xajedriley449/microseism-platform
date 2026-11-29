import numpy as np
import torch

from src.vertical_projection_baseline import (
    VerticalProjectionModel, geology_unknown_interface, hard_area_prefix,
    history_reference, point_to_selected_rectangles, project_mining_conditions,
    wasserstein_histogram,
)


class TinyData:
    days=np.array([f"2020-01-{i:02d}" for i in range(1,13)])
    counts=np.zeros((12,4,3,4),np.int16)
    z_edges=np.array([0.,5.,10.,12.])
    horizontal_edges=np.arange(5)*5.
    @property
    def cell_areas(self):return np.diff(self.z_edges)[:,None]*np.diff(self.horizontal_edges)[None]


def test_projection_and_unknown_conservation():
    q=np.arange(2*20*3*4,dtype=np.float32).reshape(2,20,3,4)
    xz=project_mining_conditions(q,"XZ",3)
    yz=project_mining_conditions(q,"YZ",3)
    assert xz.shape==(2,20,3,4) and yz.shape==(2,20,3,3)
    assert np.allclose(xz[:,:,0],q.mean(2)) and np.allclose(yz[:,:,0],q.mean(3))
    f=geology_unknown_interface(np.array([0,5,7]),np.array([0,5,10]))
    assert f.shape==(16,2,2) and np.allclose(f.sum(0),1) and not f[:-1].any()


def test_probability_and_dminus1_cutoff():
    m=VerticalProjectionModel()
    x=torch.randn(2,9,2,5,7);c=torch.randn(2,20,5,7)
    area=torch.tensor(np.diff([0,5,10,15,20,22])[:,None]*np.ones((1,7))*5,dtype=torch.float32)
    lp=m(x,c,area.log())
    assert torch.allclose(lp.exp().sum((1,2)),torch.ones(2),atol=1e-6)
    d=TinyData();d.counts[10,2,1,2]=1
    before=history_reference(d,(2,3))[10].copy()
    d.counts[10,2,1,2]=100
    assert np.array_equal(before,history_reference(d,(2,3))[10])


def test_nonuniform_area_budget_and_metric_distance():
    area=np.array([[25.,25.],[10.,10.]])
    p=np.array([[.4,.3],[.2,.1]])
    mask,meta=hard_area_prefix(p,area,.5)
    assert meta["selected_area_m2"]==meta["target_area_m2"] and meta["selected_cells"]==2
    edges=np.array([0.,5.,7.]); he=np.array([0.,5.,10.])
    selected=np.array([[False,False],[False,True]])
    assert point_to_selected_rectangles(7.,6.,selected,he,edges)==0
    assert np.isclose(point_to_selected_rectangles(2.,1.,selected,he,edges),5.)
    assert np.isclose(wasserstein_histogram([1,0],[0,1],edges),5.)
