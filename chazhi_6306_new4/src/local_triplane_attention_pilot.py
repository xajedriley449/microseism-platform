"""冻结direct_xyz后的同体素三平面轻量空间修正。"""
from __future__ import annotations
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class SharedProjection(nn.Module):
    def __init__(self):
        super().__init__();self.xy=nn.Linear(4,8);self.xz=nn.Linear(4,8);self.yz=nn.Linear(4,8);self.norm=nn.LayerNorm(8)
    def forward(self,fxy,fxz,fyz):
        return self.norm(torch.stack((self.xy(fxy),self.xz(fxz),self.yz(fyz)),dim=-2))

class JointMLP(nn.Module):
    name="B_joint_mlp"
    def __init__(self):
        super().__init__();self.common=SharedProjection();self.hidden=nn.Linear(24,26);self.out=nn.Linear(26,4);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,fxy,fxz,fyz):return self.out(F.silu(self.hidden(self.common(fxy,fxz,fyz).flatten(-2))))

class LocalAttention(nn.Module):
    name="C_local_crossplane_attention"
    def __init__(self):
        super().__init__();self.common=SharedProjection();self.q=nn.Linear(8,8);self.k=nn.Linear(8,8);self.v=nn.Linear(8,8);self.proj=nn.Linear(8,8);self.hidden=nn.Linear(24,16);self.out=nn.Linear(16,4);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)
    def forward(self,fxy,fxz,fyz):
        t=self.common(fxy,fxz,fyz);a=torch.softmax(self.q(t)@self.k(t).transpose(-1,-2)/math.sqrt(8),dim=-1);t=t+self.proj(a@self.v(t));return self.out(F.silu(self.hidden(t.flatten(-2))))

def initialize_pair(seed=420042):
    """公共层逐项相同；专属层来自固定独立RNG。"""
    with torch.random.fork_rng():
        torch.manual_seed(seed);b=JointMLP();torch.manual_seed(seed);c=LocalAttention()
    c.common.load_state_dict(b.common.state_dict());return b,c

def parameter_count(head):return sum(p.numel() for p in head.parameters())

def chunk_scores(head,fxy,fxz,fyz,z0,z1):
    """返回[B,4,z,y,x]；注意力序列轴恒为3。"""
    # 平面缓存为[B,4,Y,X]/[B,4,Z,X]/[B,4,Z,Y]
    fxy,fxz,fyz=fxy.float(),fxz.float(),fyz.float()
    a=fxy.permute(0,2,3,1)[:,None].expand(-1,z1-z0,-1,-1,-1)
    b=fxz[:,:,z0:z1].permute(0,2,3,1)[:,:,None].expand(-1,-1,fxy.shape[2],-1,-1)
    c=fyz[:,:,z0:z1].permute(0,2,3,1)[:,:,:,None].expand(-1,-1,-1,fxy.shape[3],-1)
    return head(a,b,c).permute(0,4,1,2,3)

def corrected_logprob(head,fxy,fxz,fyz,lxy,bx,cy,log_thickness,chunk=5):
    """精确全域归一；分块只节省前向峰值，不做块内softmax。"""
    Z=bx.shape[2];parts=[]
    for z0 in range(0,Z,chunk):
        z1=min(Z,z0+chunk);hz=bx[:,:,z0:z1,None,:]+cy[:,:,z0:z1,:,None]+log_thickness[None,None,z0:z1,None,None];all_hz=bx[:,:,:,None,:]+cy[:,:,:, :,None]+log_thickness[None,None,:,None,None];base=lxy[:,:,None]+hz-torch.logsumexp(all_hz,2,keepdim=True)
        parts.append(base+chunk_scores(head,fxy,fxz,fyz,z0,z1))
    raw=torch.cat(parts,2);return raw-torch.logsumexp(raw.flatten(2),2)[:,:,None,None,None]

def spatial_loss(head,cache,events,chunk=5):
    lp=corrected_logprob(head,*cache,chunk=chunk);loss=lp.new_zeros(lp.shape[:2])
    if len(events):
        b,g,z,y,x,w=events.T;loss.view(-1).scatter_add_(0,b*4+g,-w*lp[b,g,z,y,x])
    return loss,lp

def exact_chunked_objective(head,fxy,fxz,fyz,lxy,bx,cy,log_thickness,events,chunk=5,use_checkpoint=True):
    """N*logZ-sum event raw score；不保存整域token或概率场。"""
    hzall=bx[:,:,:,None,:]+cy[:,:,:, :,None]+log_thickness[None,None,:,None,None]
    zden=torch.logsumexp(hzall,2,keepdim=True);logz=None
    for z0 in range(0,bx.shape[2],chunk):
        z1=min(bx.shape[2],z0+chunk)
        def part(a,b,c,_z0=z0,_z1=z1):
            base=lxy[:,:,None]+hzall[:,:,_z0:_z1]-zden
            return torch.logsumexp((base+chunk_scores(head,a,b,c,_z0,_z1)).flatten(2),2)
        q=checkpoint(part,fxy,fxz,fyz,use_reentrant=False) if use_checkpoint else part(fxy,fxz,fyz)
        logz=q if logz is None else torch.logaddexp(logz,q)
    counts=logz.new_zeros(logz.shape);event_sum=logz.new_zeros(logz.shape)
    if len(events):
        ib,g,z,y,x,w=events.T;wf=w.to(logz.dtype);counts.view(-1).scatter_add_(0,ib*4+g,wf)
        # 事件很少，按事件向量化；三token轴仍为3。
        txy=fxy[ib,:,y,x].float();txz=fxz[ib,:,z,x].float();tyz=fyz[ib,:,z,y].float()
        r=head(txy,txz,tyz).gather(1,g[:,None]).squeeze(1)
        base=lxy[ib,g,y,x]+hzall[ib,g,z,y,x]-zden[ib,g,0,y,x]
        event_sum.view(-1).scatter_add_(0,ib*4+g,wf*(base+r))
    return counts*logz-event_sum
