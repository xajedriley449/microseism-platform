import sys
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from xy_clean_legacy_protocol import XYModel,initial_pair,load_history_data

def test_n_loader_does_not_read_mining(monkeypatch):
 old=Path.open
 def guarded(path,*a,**k):
  if 'production' in str(path) or 'mining_position' in str(path):raise AssertionError(path)
  return old(path,*a,**k)
 monkeypatch.setattr(Path,'open',guarded);d=load_history_data();assert tuple(d.counts.sum((0,2,3)))==(6553,6088,637,54)

def test_initial_pair_and_gradient_chain():
 old=torch.load(ROOT/'results/xy_hotspot_decoder_v1/checkpoints/common_initial.pt',map_location='cpu',weights_only=False);n,p=initial_pair(42,old);x=torch.randn(2,9,2,8,9);c=torch.randn(2,20,8,9);la=torch.zeros(8,9)
 assert torch.equal(n(x,la),p(x,la,c));y=torch.zeros(2,8,9);y[:,2,3]=1;opt=torch.optim.SGD(n.parameters(),.1);(-(y*n(x,la)).sum()/2).backward();assert n.head.weight.grad.abs().sum()>0 and n.history.stem.weight.grad.abs().sum()==0;opt.step();opt.zero_grad();(-(y*n(x,la)).sum()/2).backward();assert torch.isfinite(n.history.stem.weight.grad).all() and n.history.stem.weight.grad.abs().sum()>0

def test_probability_conservation():
 m=XYModel(False);x=torch.randn(3,9,2,7,11);p=m(x,torch.zeros(7,11)).exp();torch.testing.assert_close(p.sum((1,2)),torch.ones(3))