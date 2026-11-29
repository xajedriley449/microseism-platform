"""历史采动向量对StructuredXYZModel的固定中性调制。"""
import copy,time,numpy as np,torch
from torch import nn
from torch.nn import functional as F
from run_fouryear_energy import seed_all
from run_fouryear_xyz_projection import StructuredXYZModel,loss_components,batch_events,sequences,shuffled_ids

class MiningFusionModel(StructuredXYZModel):
    def __init__(self,area,xvalid,yvalid,zvalid,agg,zthick):
        super().__init__(area,xvalid,yvalid,zvalid,agg,zthick);self.mining=nn.Sequential(nn.Linear(10,16),nn.SiLU(),nn.Linear(16,28));nn.init.zeros_(self.mining[-1].weight);nn.init.zeros_(self.mining[-1].bias)
    def forward(self,xy,xz,yz,hist,base,mining):
        fxy=self.xy(xy);fxz=self.xz(xz);fyz=self.yz(yz);gate=(mining[:,5:].sum(1,keepdim=True)>0).to(mining.dtype);o=self.mining(mining.float())*gate;gb=o[:,:24].reshape(-1,3,2,4)
        def mod(f,k):return f*(1+.5*torch.tanh(gb[:,k,0])[:,:,None,None])+.5*torch.tanh(gb[:,k,1])[:,:,None,None]
        fxy,fxz,fyz=mod(fxy,0),mod(fxz,1),mod(fyz,2);b,_,Y,X=fxy.shape
        ax=torch.einsum("kz,bczx->bckx",self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum("kz,bczy->bcky",self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X);f=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None];v=self.valid[None,None];mean=f.sum((-2,-1))/v.sum((-2,-1));maximum=f.masked_fill(~v,-torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):
            delta=self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(),maximum.float(),hist.float()),1))))+.75*torch.tanh(o[:,24:]);mu=torch.exp(torch.log(base.float())+delta);lxy=F.log_softmax((F.conv2d(f.float(),self.spatial.weight.float(),self.spatial.bias.float())+self.log_area[None,None]).masked_fill(~v,-torch.inf).flatten(2),2).reshape(b,4,Y,X);bx=F.conv2d(fxz.float(),self.height_x.weight.float(),self.height_x.bias.float());cy=F.conv2d(fyz.float(),self.height_y.weight.float(),self.height_y.bias.float());lrz=F.log_softmax(bx[:,:,:,None,:]+cy[:,:,:,:,None]+self.log_thickness[None,None,:,None,None],dim=2)
        return mu,lxy,lrz
def make_model(data,ze,agg,dev,seed):
    seed_all(seed);return MiningFusionModel(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,np.diff(ze)>0,agg,np.diff(ze)).to(dev)
def mining_batch(features,ids,dev,control):
    q=torch.as_tensor(np.asarray(ids),device=dev);x=features.index_select(0,q).clone();x[:,:5].zero_() if control else None;return x
def terms(model,cache,records,features,ids,control,micro=16):
    model.eval();s={k:np.zeros(4) for k in ("count","xyz","xy","xz","yz")};n=0
    with torch.inference_mode():
        for j in range(0,len(ids),micro):
            ii=np.asarray(ids[j:j+micro]);x,a,z,y,h,r=sequences(cache,ii);mf=mining_batch(features,ii,cache.device,control)
            with torch.cuda.amp.autocast(enabled=True):mu,lxy,lrz=model(x,a,z,h,r,mf)
            p=loss_components(mu,lxy,lrz,y,batch_events(records,ii,cache.device));n+=len(ii)
            for k in s:s[k]+=p[k].sum(0).double().cpu().numpy()
    return {k:v/n for k,v in s.items()}
def train(data,cache,records,features,ze,agg,control,seed,epochs=50,patience=8,effective=32,micro=4):
    m=make_model(data,ze,agg,cache.device,seed);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler();v=terms(m,cache,records,features,data.splits["validation"],control);joint=float((v["count"]+v["xyz"]).sum());hist=[{"epoch":0,"validation":{k:x.tolist() for k,x in v.items()},"validation_joint":joint}];best=(joint,0,copy.deepcopy(m.state_dict()));stale=0;t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    for ep in range(1,epochs+1):
        m.train();order=shuffled_ids(data.splits["train"],cache.device,seed+ep);tot={k:np.zeros(4) for k in v};seen=0
        for q0 in range(0,len(order),effective):
            chunk=order[q0:q0+effective];opt.zero_grad(set_to_none=True)
            for j in range(0,len(chunk),micro):
                ii=chunk[j:j+micro];x,a,z,y,h,r=sequences(cache,ii);mf=mining_batch(features,ii,cache.device,control)
                with torch.cuda.amp.autocast(enabled=True):mu,lxy,lrz=m(x,a,z,h,r,mf);p=loss_components(mu,lxy,lrz,y,batch_events(records,ii,cache.device));loss=(p["count"]+p["xyz"]).sum()/len(chunk)
                sc.scale(loss).backward();seen+=len(ii)
                for k in tot:tot[k]+=p[k].detach().sum(0).double().cpu().numpy()
            sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update()
        v=terms(m,cache,records,features,data.splits["validation"],control);joint=float((v["count"]+v["xyz"]).sum());hist.append({"epoch":ep,"train":{k:(x/seen).tolist() for k,x in tot.items()},"validation":{k:x.tolist() for k,x in v.items()},"validation_joint":joint});print("mining",control,seed,ep,joint,flush=True)
        if joint<best[0]-1e-7:best=(joint,ep,copy.deepcopy(m.state_dict()));stale=0
        else:
            stale+=1
            if stale>=patience:break
    m.load_state_dict(best[2]);return m,hist,best[1],time.perf_counter()-t,torch.cuda.max_memory_allocated()/2**20