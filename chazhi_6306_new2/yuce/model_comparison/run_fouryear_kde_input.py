"""固定80m逐帧高斯输入实验：重复计数等容量对照 vs 计数+高斯核。"""
import argparse,copy,csv,json,time
from pathlib import Path
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,rolling_three_day_log_frames,count_history_features,prior_recent_rate,LEVELS
from fouryear_model import energy_poisson_terms
from run_fouryear_energy import seed_all,configure_plot_font
from run_fouryear_threeview import (build_projections,rolling_views,Branch,evaluate,aggregate_status,
 infer,mask_for,groups,write,BUDGETS,full_poisson_nll)

ROOT=Path(__file__).resolve().parent;OUT=ROOT/'fouryear_kde_input_results';THREE=ROOT/'fouryear_threeview_results';KDE=ROOT/'fouryear_counthead_v2_results'/'kde_spatial_baseline'
NAMES=('xy_count_duplicate','xy_count_kde');CN={'gaussian_kde':'固定80m KDE','xy_information_control':'旧XY信息等容量','xy_count_duplicate':'重复计数等容量对照','xy_count_kde':'计数＋高斯核'}

def gaussian_count(frame,area,sigma=16.):
    """float64逐能级守恒平滑；零事件严格返回零。"""
    frame=np.asarray(frame,np.float64);area=np.asarray(area,np.float64);ap=area/area.sum();frac=area/25.;out=np.zeros_like(frame)
    for g in range(4):
        n=frame[g].sum()
        if n==0:continue
        h=gaussian_filter(frame[g],sigma=sigma,mode='constant',cval=0.,truncate=4.)*frac;h[area<=0]=0
        q=h/h.sum();out[g]=n*(.99*q+.01*ap);out[g,area<=0]=0
        if not np.isclose(out[g].sum(),n,rtol=0,atol=1e-9):raise AssertionError('高斯计数不守恒')
    return out

def xy_features(data,kde):
    raw=rolling_three_day_log_frames(data.counts).astype(np.float32);extra=np.empty_like(raw)
    if not kde:extra[:]=raw
    else:
        extra.fill(0)
        for j in range(2,len(data.days)):
            c=data.counts[j-2:j+1].sum(0,dtype=np.int32);extra[j]=np.log1p(gaussian_count(c,data.areas)).astype(np.float32)
    return np.concatenate((raw,extra),axis=1).astype(np.float16)

class WideXYBranch(nn.Module):
    def __init__(self,valid):super().__init__();self.gates=nn.Conv2d(12,16,3,padding=1);self.register_buffer('valid',torch.as_tensor(valid,dtype=torch.bool))
    def forward(self,s):
        b,_,_,h,w=s.shape;x=s.new_zeros(b,4,h,w);c=torch.zeros_like(x);v=self.valid[None,None]
        for f in s.unbind(1):
            i,ff,o,g=self.gates(torch.cat((f,x),1)).chunk(4,1);c=(torch.sigmoid(ff)*c+torch.sigmoid(i)*torch.tanh(g))*v;x=torch.sigmoid(o)*torch.tanh(c)*v
        return x

class KdeInputModel(nn.Module):
    def __init__(self,area,xvalid,yvalid,zvalid,agg):
        super().__init__();self.xy=WideXYBranch(area>0);self.xz=Branch(zvalid[:,None]&xvalid[None,:]);self.yz=Branch(zvalid[:,None]&yvalid[None,:]);self.register_buffer('agg',torch.as_tensor(agg.T,dtype=torch.float32));self.fuse=nn.Conv2d(36,4,1);self.spatial=nn.Conv2d(4,4,1);self.total_hidden=nn.Linear(20,32);self.total_out=nn.Linear(32,4);a=torch.as_tensor(area,dtype=torch.float32);self.register_buffer('valid',a>0);self.register_buffer('log_area',torch.where(a>0,a.log(),torch.zeros_like(a)));nn.init.zeros_(self.spatial.weight);nn.init.zeros_(self.spatial.bias);nn.init.zeros_(self.total_out.weight);nn.init.zeros_(self.total_out.bias)
    def forward(self,xy,xz,yz,hist,base):
        fxy=self.xy(xy);fxz=self.xz(xz);fyz=self.yz(yz);b,_,Y,X=fxy.shape;ax=torch.einsum('kz,bczx->bckx',self.agg.to(fxz.dtype),fxz).reshape(b,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum('kz,bczy->bcky',self.agg.to(fyz.dtype),fyz).reshape(b,16,Y)[:,:,:,None].expand(-1,-1,-1,X);f=(fxy+F.silu(self.fuse(torch.cat((fxy,ax,ay),1))))*self.valid[None,None];v=self.valid[None,None];mean=f.sum((-2,-1))/v.sum((-2,-1));maximum=f.masked_fill(~v,-torch.inf).amax((-2,-1))
        with torch.cuda.amp.autocast(enabled=False):delta=self.total_out(F.silu(self.total_hidden(torch.cat((mean.float(),maximum.float(),hist.float()),1))));mu=torch.exp(torch.log(base.float())+delta)
        lp=F.log_softmax((self.spatial(f)+self.log_area[None,None]).masked_fill(~v,-torch.inf).flatten(2),2).reshape_as(f);return mu,lp

class Cache:
    def __init__(self,data,xz,yz,w,kde,device):
        t=time.perf_counter();xy=xy_features(data,kde);_,a,b=rolling_views(data,xz,yz,w,True);dt=torch.float16 if device.type=='cuda' else torch.float32;self.xy=torch.from_numpy(xy).to(device=device,dtype=dt);self.xz=torch.from_numpy(a).to(device=device,dtype=dt);self.yz=torch.from_numpy(b).to(device=device,dtype=dt);self.target=torch.from_numpy(data.counts).to(device);h=count_history_features(data.counts);base,_=prior_recent_rate(data.counts,data.splits['train']);self.hist=torch.from_numpy(np.log1p(h).astype(np.float32)).to(device);self.base=torch.from_numpy(base.astype(np.float32)).to(device);self.device=device;self.seconds=time.perf_counter()-t
    def batches(self,ids,batch,shuffle=False,seed=42):
        q=torch.as_tensor(np.asarray(ids),device=self.device);q=q[q>=9]
        if shuffle:q=q[torch.randperm(len(q),generator=torch.Generator(device=self.device).manual_seed(seed),device=self.device)]
        for s in range(0,len(q),batch):
            z=q[s:s+batch];seq=lambda a:torch.stack([a.index_select(0,z-o) for o in range(7,0,-1)],1);yield seq(self.xy),seq(self.xz),seq(self.yz),self.target[z].float(),self.hist[z],self.base[z],z

def make_model(data,ze,agg,dev):return KdeInputModel(data.areas,data.areas.sum(0)>0,data.areas.sum(1)>0,np.diff(ze)>0,agg).to(dev)
def terms(m,c,ids,b):
    m.eval();cs=np.zeros(4);ps=np.zeros(4);n=0
    with torch.no_grad():
        for x,a,z,y,h,r,_ in c.batches(ids,b):
            with torch.cuda.amp.autocast(enabled=c.device.type=='cuda'):mu,lp=m(x,a,z,h,r);u,v=energy_poisson_terms(mu,lp,y)
            cs+=u.sum(0).double().cpu().numpy();ps+=v.sum(0).double().cpu().numpy();n+=len(y)
    return cs/n,ps/n
def train(data,c,ze,agg,seed,epochs,patience,batch,lr):
    seed_all(seed);m=make_model(data,ze,agg,c.device);opt=torch.optim.Adam(m.parameters(),lr=lr);sc=torch.cuda.amp.GradScaler(enabled=c.device.type=='cuda');vc,vp=terms(m,c,data.splits['validation'],batch);hist=[{'epoch':0,'validation_count_by_level':vc.tolist(),'validation_position_by_level':vp.tolist(),'validation_joint':float((vc+vp).sum())}];best=(hist[0]['validation_joint'],0,copy.deepcopy(m.state_dict()));stale=0;t=time.perf_counter();torch.cuda.reset_peak_memory_stats() if c.device.type=='cuda' else None
    for ep in range(1,epochs+1):
        m.train()
        for x,a,z,y,h,r,_ in c.batches(data.splits['train'],batch,True,seed+ep):
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=c.device.type=='cuda'):mu,lp=m(x,a,z,h,r);u,v=energy_poisson_terms(mu,lp,y);loss=(u+v).mean(0).sum()
            sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update()
        vc,vp=terms(m,c,data.splits['validation'],batch);joint=float((vc+vp).sum());hist.append({'epoch':ep,'validation_count_by_level':vc.tolist(),'validation_position_by_level':vp.tolist(),'validation_joint':joint});print(seed,ep,joint,flush=True)
        if joint<best[0]-1e-7:best=(joint,ep,copy.deepcopy(m.state_dict()));stale=0
        else:
            stale+=1
            if stale>=patience:break
    m.load_state_dict(best[2]);peak=torch.cuda.max_memory_allocated()/2**20 if c.device.type=='cuda' else 0;return m,hist,best[1],time.perf_counter()-t,peak

def summary(metrics):
    fs=['predicted_total','daily_mae','poisson_nll_per_day','position_nll_per_event','coverage_1pct','coverage_2.5pct','coverage_5pct','coverage_10pct','coverage_20pct'];out=[]
    for sp in ('validation','evaluation'):
     for m in NAMES:
      for l in (*LEVELS,'C+D'):
       z=[r for r in metrics if r['split']==sp and r['model']==m and r['level']==l];q={'split':sp,'model':m,'level':l,'observed_events':z[0]['observed_events']}
       for f in fs:v=[float(x[f]) for x in z];q[f+'_mean']=np.mean(v);q[f+'_min']=min(v);q[f+'_max']=max(v)
       out.append(q)
    return out
def paired(metrics):
    out=[]
    for sp in ('validation','evaluation'):
     for s in (42,43,44):
      for l in (*LEVELS,'C+D'):
       a=next(r for r in metrics if r['split']==sp and r['seed']==s and r['model']==NAMES[0] and r['level']==l);b=next(r for r in metrics if r['split']==sp and r['seed']==s and r['model']==NAMES[1] and r['level']==l);out.append({'split':sp,'seed':s,'level':l,**{f'kde_minus_duplicate_{f}':float(b[f])-float(a[f]) for f in ['daily_mae','poisson_nll_per_day','position_nll_per_event','coverage_1pct','coverage_2.5pct','coverage_5pct','coverage_10pct','coverage_20pct']}})
    return out

def plots(metrics,daily,krows,preds,data):
    configure_plot_font();s=summary(metrics);lk={(r['model'],r['level']):r for r in s if r['split']=='evaluation'};old=list(csv.DictReader((KDE/'spatial_summary.csv').open(encoding='utf-8-sig')));fig,ax=plt.subplots(1,5,figsize=(21,4),sharey=True,layout='constrained')
    for a,l in zip(ax,(*LEVELS,'C+D')):
      for m in ('gaussian_kde',*NAMES):
       if m in NAMES:r=lk[(m,l)];v=[r[f'coverage_{100*b:g}pct_mean'] for b in BUDGETS];lo=[r[f'coverage_{100*b:g}pct_min'] for b in BUDGETS];hi=[r[f'coverage_{100*b:g}pct_max'] for b in BUDGETS]
       else:r=next(x for x in old if x['split']=='evaluation' and x['model']==m and x['level']==l);v=[float(r[f'coverage_{100*b:g}pct']) for b in BUDGETS];lo=hi=v
       a.plot(BUDGETS,v,marker='o',label=CN[m]);a.fill_between(BUDGETS,lo,hi,alpha=.12)
      a.set_title(l);a.grid(alpha=.2)
    ax[-1].legend(fontsize=7);fig.savefig(OUT/'五能级多预算覆盖率.png',dpi=160);plt.close(fig)
    z=[r for r in daily if r['split']=='evaluation' and r['level']=='C+D' and r['seed']==42];dates=sorted({r['date'] for r in z});by={(r['model'],r['date']):r for r in z};fig,a=plt.subplots(figsize=(15,5));a.plot(np.asarray(dates,dtype='datetime64[D]'),[by[(NAMES[0],d)]['observed'] for d in dates],c='black',lw=.7,label='目录实际')
    for m in NAMES:a.plot(np.asarray(dates,dtype='datetime64[D]'),[by[(m,d)]['predicted_mu'] for d in dates],label=CN[m]);a.legend();a.grid(alpha=.2)
    fig.savefig(OUT/'CplusD逐日总量.png',dpi=160);plt.close(fig);fig,a=plt.subplots(figsize=(15,5))
    for m in NAMES:
      q=[r for r in z if r['model']==m];n=np.array([r['observed'] for r in q]);h=np.array([r['hit_events_10pct'] for r in q]);v=[h[max(0,j-6):j+1].sum()/n[max(0,j-6):j+1].sum() if n[max(0,j-6):j+1].sum() else np.nan for j in range(len(q))];a.plot(np.asarray([r['date'] for r in q],dtype='datetime64[D]'),v,label=CN[m])
    a.legend();a.grid(alpha=.2);fig.savefig(OUT/'CplusD_7日滚动覆盖率.png',dpi=160);plt.close(fig);fig,a=plt.subplots(figsize=(11,4));methods=['gaussian_kde_hit_10pct','xy_information_control_hit_10pct',NAMES[0]+'_hit_10pct',NAMES[1]+'_hit_10pct'];mat=np.array([[str(r[m]).lower()=='true' for m in methods] for r in krows]).T;a.imshow(mat,aspect='auto',cmap='RdYlGn',vmin=0,vmax=1);a.set_yticks(range(4),[CN['gaussian_kde'],CN['xy_information_control'],CN[NAMES[0]],CN[NAMES[1]]]);a.set_xticks(range(10),[r['date'] for r in krows],rotation=45,ha='right');fig.savefig(OUT/'D事件命中矩阵.png',dpi=160);plt.close(fig)

def run(seeds=(42,43,44),epochs=50,patience=8,batch=32,lr=.001):
    OUT.mkdir(exist_ok=False);data=build_data();xz,yz,ze,th,w,cuts,agg,rows=build_projections(data);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu');ids=np.r_[data.splits['validation'],data.splits['evaluation']];metrics=[];daily=[];runs={};preds={}
    for name,kde in ((NAMES[0],False),(NAMES[1],True)):
      c=Cache(data,xz,yz,w,kde,dev)
      for seed in seeds:
       m,h,ep,sec,peak=train(data,c,ze,agg,seed,epochs,patience,batch,lr);assert sum(x.numel() for x in m.parameters())==5052;torch.save({'state_dict':m.state_dict(),'model':name,'seed':seed,'selected_epoch':ep},OUT/f'{name}_seed{seed}.pt');pr=infer(m,c,ids,batch);preds[(name,seed)]=pr
       for sp in ('validation','evaluation'):a,b=evaluate(data,pr,sp,name,seed);metrics+=a;daily+=b
       runs[f'{name}_seed{seed}']={'selected_epoch':ep,'epoch0_selected':ep==0,'elapsed_seconds':sec,'peak_gpu_MiB':peak,'preprocess_seconds':c.seconds,'history':h}
       r=make_model(data,ze,agg,dev);r.load_state_dict(torch.load(OUT/f'{name}_seed{seed}.pt',map_location=dev)['state_dict']);i=int(data.splits['validation'][0]);q=infer(r,c,[i],1);np.testing.assert_allclose(q[i][0],pr[i][0],rtol=1e-6,atol=1e-8);np.testing.assert_allclose(q[i][1],pr[i][1],rtol=0,atol=1e-5);np.testing.assert_allclose(q[i][1].sum((1,2)),1,rtol=0,atol=1e-12)
      del c
    for seed in seeds:
      seed_all(seed);a=make_model(data,ze,agg,dev);seed_all(seed);b=make_model(data,ze,agg,dev);assert all(torch.equal(x,y) for x,y in zip(a.state_dict().values(),b.state_dict().values()))
    write(OUT/'metrics_by_level.csv',metrics);write(OUT/'daily_predictions.csv',daily);write(OUT/'metrics_by_production.csv',aggregate_status(daily));write(OUT/'seed_summary.csv',summary(metrics));write(OUT/'paired_differences.csv',paired(metrics));de=list(csv.DictReader((THREE/'D_events.csv').open(encoding='utf-8-sig')));dr=[]
    for r in de:
      i=int(np.where(data.days==r['date'])[0][0]);ix=np.searchsorted(data.x_edges,float(r['X']),side='right')-1;iy=np.searchsorted(data.y_edges,float(r['Y']),side='right')-1;q=dict(r)
      for name in NAMES:q[name+'_hit_10pct']=bool(mask_for(preds[(name,42)][i][1][3],data.areas,.1)[0][iy,ix])
      dr.append(q)
    write(OUT/'D_events.csv',dr);plots(metrics,daily,dr,preds,data);cfg={'pending_data':'监测目录事件；后期历史评价','source_sha256':data.metadata['source_sha256'],'command':'python yuce/model_comparison/run_fouryear_kde_input.py','feature':'每张三日历史图独立80m高斯守恒计数；无训练均值回退','sigma_cells':16,'background_area_probability':.01,'device':str(dev),'device_name':torch.cuda.get_device_name(0) if dev.type=='cuda' else 'CPU','seeds':list(seeds),'epochs':epochs,'patience':patience,'batch':batch,'lr':lr,'parameter_count_each':5052,'runs':runs};(OUT/'run_config_and_history.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8');report(summary(metrics));print('completed',OUT)

def report(s):
    z={(r['split'],r['model'],r['level']):r for r in s};lines=['# 计数＋高斯核输入对照实验','', '> **pending-data**：预测对象是监测目录事件；无记录日不能解释为真实无事件。后期为历史评价。','', '本轮输入是每张三日历史图的平滑计数特征；固定80m KDE参照仍是9日历史＋训练日均图，两者不是同一种预测方法。80m不解释为最优神经输入尺度或物理破裂半径。','', '## 后期结果（三种子均值）','','|能级|方法|日MAE|Poisson NLL|位置NLL|5%覆盖|10%覆盖|','|---|---|---:|---:|---:|---:|---:|']
    for l in (*LEVELS,'C+D'):
      for m in NAMES:
       r=z[('evaluation',m,l)];lines.append(f"|{l}|{CN[m]}|{r['daily_mae_mean']:.4f}|{r['poisson_nll_per_day_mean']:.4f}|{r['position_nll_per_event_mean']:.4f}|{r['coverage_5pct_mean']:.4f}|{r['coverage_10pct_mean']:.4f}|")
    lines+=['','## 结论','', '正式结论需按上述表、`paired_differences.csv`及固定80m KDE参照读取；训练完成不等于方法有效。重点为C/C+D位置NLL与5%/10%覆盖率。D仅10条，不作为唯一依据。','', '本轮完成后停止，不调带宽、不做输出混合、残差、六视图或地质约束。'];(OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seeds',default='42,43,44');p.add_argument('--epochs',type=int,default=50);p.add_argument('--patience',type=int,default=8);p.add_argument('--batch',type=int,default=32);a=p.parse_args();run(tuple(map(int,a.seeds.split(','))),a.epochs,a.patience,a.batch)