"""L/P匹配seed42纯XY训练、评价与静态交付。"""
import argparse,csv,json,hashlib,random,sys,time
from datetime import date,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from domain_data import build_data
from mining_features import build as mining_build
from xy_plan_conditioned import *
from cd_xy_translation_check import fixed_budget
from cd_xy_direct_ranker import rectangle_distance
from run_cd_xy_translation_check import b0_fields,sha,read,write,dump
OUT=ROOT/'results/xy_plan_conditioned_v1';CK=OUT/'checkpoints';FIG=OUT/'figures';REF=ROOT/'data/reference';SRC=ROOT/'data/source/events_local.csv';BUD=(.01,.025,.05,.1,.2)
def setup():
 d=build_data();tr=d.splits['train'];mf,trace,mm=mining_build(d.days,tr);raw=np.stack([np.log1p(d.counts[:,0:2].sum(1)),np.log1p(d.counts[:,2:4].sum(1))],1).astype(np.float32);smooth=np.empty_like(raw)
 for i in range(len(d.days)):
  for g in range(2):smooth[i,g]=np.log1p(gaussian_filter(d.counts[i,0:2].sum(0) if g==0 else d.counts[i,2:4].sum(0),16,mode='constant',truncate=4.))
 frames=np.concatenate([raw,smooth],1);idx=np.concatenate([np.arange(i-9,i) for i in tr if i>=9]);mean=frames[idx].mean((0,2,3));std=np.maximum(frames[idx].std((0,2,3)),1e-6);frames=((frames-mean[None,:,None,None])/std[None,:,None,None]).astype(np.float16)
 prod={r['source_day']:r for r in read(REF/'production_daily.csv')};face={r['source_day']:r for r in read(REF/'mining_positions_calibrated.csv')};valid_adv=[float(prod[str(d.days[i])]['advance_m']) for i in tr if prod.get(str(d.days[i]),{}).get('advance_valid')=='1'];q=max(1.,float(np.quantile(valid_adv,.95)));yc=(d.y_edges[:-1]+d.y_edges[1:])/2;xc=(d.x_edges[:-1]+d.x_edges[1:])/2;Y,X=np.meshgrid(yc,xc,indexing='ij')
 def condition(i,group):
  day=date.fromisoformat(str(d.days[i]))-timedelta(days=2 if group=='L' else 0);key=day.isoformat();fr=face.get(key);pr=prod.get(key);out=[];ok=fr and fr['chainage_status']=='reported_valid' and fr.get('interpolated','0') not in ('1','true')
  if ok:u=float(fr['face_u_m']);mid=(float(fr['v_min_m'])+float(fr['v_max_m']))/2;geo=[(X-u)/80,np.abs(X-u)/80,(Y-mid)/80,np.abs(Y-mid)/80,np.ones_like(X)]
  else:geo=[np.zeros_like(X)]*5
  out.extend(geo);av=bool(pr and pr['advance_valid']=='1');a=float(pr['advance_m']) if av else 0;out.extend([np.full_like(X,np.log1p(max(a,0))/np.log1p(q) if av else 0),np.full_like(X,av)])
  ov=bool(pr and pr['opinion_valid']=='1');op=pr['production_opinion'] if ov else '';out.extend([np.full_like(X,ov and op=='正常生产'),np.full_like(X,ov and op!='正常生产'),np.full_like(X,ov)]);out.extend([np.full_like(X,v) for v in mf[i]]);return np.stack(out).astype(np.float16),{'target_day':d.days[i],'group':group,'source_day':key,'geometry_valid':int(bool(ok)),'advance_valid':int(av),'opinion_valid':int(ov),'source_rows':pr['source_rows'] if pr else ''}
 cond={g:[] for g in ('L','P')};traces=[]
 for g in cond:
  for i in range(len(d.days)):a,b=condition(i,g);cond[g].append(a);traces.append(b)
 return d,frames,{g:np.stack(v) for g,v in cond.items()},mean,std,mm,traces
def days(d,split):return [int(i) for i in d.splits[split] if i>=9 and d.counts[i,2:4].sum()>0]
def tensors(d,frames,cond,ids,device):
 x=torch.as_tensor(np.stack([frames[i-9:i] for i in ids]),device=device);c=torch.as_tensor(cond[ids],device=device);y=torch.as_tensor(d.counts[ids,2:4].sum(1),device=device);return x,c,y
def val(model,d,frames,cond,ids,device,micro):
 model.eval();s=n=0
 with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
  for j in range(0,len(ids),micro):
   q=ids[j:j+micro];x,c,y=tensors(d,frames,cond,q,device);lp=model(x,c,torch.zeros_like(y[0]));s+=float(-(y*lp).sum());n+=int(y.sum())
 return s/n
def benchmark(d,frames,cond):
 dev='cuda';ids=days(d,'train')[:16];rows=[]
 for micro in (1,2,4,8,16):
  try:
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();m=PlanXY().cuda();opt=torch.optim.Adam(m.parameters(),1e-3)
   for rep in range(4):
    opt.zero_grad();
    for j in range(0,16,micro):
     x,c,y=tensors(d,frames,cond,ids[j:j+micro],dev)
     with torch.autocast('cuda',dtype=torch.float16):lp=m(x,c,torch.zeros_like(y[0]));loss=-(y*lp).sum()/sum(int(d.counts[i,2:4].sum()) for i in ids)
     loss.backward()
    opt.step();torch.cuda.synchronize()
    if rep==2:t0=time.perf_counter()
   sec=time.perf_counter()-t0;rows.append({'microbatch':micro,'seconds_effective16':sec,'peak_MiB':torch.cuda.max_memory_allocated()/2**20,'feasible':1})
  except torch.cuda.OutOfMemoryError:rows.append({'microbatch':micro,'seconds_effective16':'NA','peak_MiB':'NA','feasible':0});torch.cuda.empty_cache()
 write(OUT/'microbatch_benchmark.csv',rows);ok=[r for r in rows if r['feasible'] and 16384-float(r['peak_MiB'])>=2048];return min(ok,key=lambda r:float(r['seconds_effective16']))['microbatch']
def train(group,d,frames,cond,micro,initial):
 dev='cuda';m=PlanXY().cuda();m.load_state_dict(initial);opt=torch.optim.Adam(m.parameters(),lr=1e-3);scaler=torch.cuda.amp.GradScaler();td=days(d,'train');vd=days(d,'validation');best=val(m,d,frames,cond,vd,dev,micro);hist=[{'epoch':0,'train_nll':'NA','val_nll':best,'steps':0}];torch.save({'state_dict':m.state_dict(),'epoch':0,'val_nll':best},CK/f'{group}_best.pt');bad=steps=0
 for ep in range(1,51):
  order=np.random.default_rng(42+ep).permutation(td);m.train();tot=nev=0
  for a in range(0,len(order),16):
   batch=list(map(int,order[a:a+16]));den=sum(int(d.counts[i,2:4].sum()) for i in batch);opt.zero_grad(set_to_none=True)
   for j in range(0,len(batch),micro):
    q=batch[j:j+micro];x,c,y=tensors(d,frames,cond,q,dev)
    with torch.autocast('cuda',dtype=torch.float16):lp=m(x,c,torch.zeros_like(y[0]));loss=-(y*lp).sum()/den
    scaler.scale(loss).backward();tot+=float(-(y*lp.detach()).sum());nev+=int(y.sum())
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update();steps+=1
  v=val(m,d,frames,cond,vd,dev,micro);hist.append({'epoch':ep,'train_nll':tot/nev,'val_nll':v,'steps':steps});write(OUT/f'{group}_training_history.csv',hist)
  last={'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'epoch':ep,'steps':steps,'best_val':best,'bad_epochs':bad,'training_complete':False};torch.save(last,CK/f'{group}_last.pt')
  if v<best-1e-7:best=v;bad=0;torch.save({'state_dict':m.state_dict(),'epoch':ep,'val_nll':v},CK/f'{group}_best.pt')
  else:bad+=1
  print(json.dumps({'group':group,**hist[-1]}),flush=True)
  if bad>=8:break
 last=torch.load(CK/f'{group}_last.pt',map_location='cpu',weights_only=False);last['training_complete']=True;torch.save(last,CK/f'{group}_last.pt');return steps
def evaluate(d,frames,conds,micro):
 models={};
 for g in ('L','P'):m=PlanXY().cuda();m.load_state_dict(torch.load(CK/f'{g}_best.pt',map_location='cuda',weights_only=False)['state_dict']);m.eval();models[g]=m
 b0,_=b0_fields();rows=[];metrics=[]
 with torch.inference_mode():
  for sp in ('validation','evaluation'):
   for i in days(d,sp):
    fields={}
    for g,m in models.items():
     x,c,y=tensors(d,frames,conds[g],[i],'cuda')
     with torch.autocast('cuda',dtype=torch.float16):fields[g]=m(x,c,torch.zeros_like(y[0]))[0].exp().cpu().numpy()
    fields['B0']=b0[i];cd=d.counts[i-9:i,2:4].sum((0,1));k=gaussian_filter(cd.astype(float),16,mode='constant',truncate=4);fields['H_CD']=.99*k/k.sum()+.01*d.areas/d.areas.sum() if k.sum() else d.areas/d.areas.sum()
    sels={n:{b:fixed_budget(p,b) for b in BUD} for n,p in fields.items()}
    for ev in d.events[i]:
     g,z,y0,x0,n,sr,cx,cy,cz,e,eid=ev
     if g<2:continue
     for name,p in fields.items():
      r={'split':sp,'month':str(d.days[i])[:7],'date':d.days[i],'source_row':sr,'level':'ABCD'[g],'method':name,'probability':p[y0,x0],'xy_nll':-np.log(max(p[y0,x0],1e-300))}
      for bu in BUD:sel,lo,hi,cut=sels[name][bu];tag=str(bu).replace('.','p');r['hit_'+tag]=int(sel[y0,x0]);r['hit_lower_'+tag]=int(lo[y0,x0]);r['hit_upper_'+tag]=int(hi[y0,x0]);r['distance_'+tag]=rectangle_distance(cx,cy,sel,d.x_edges,d.y_edges)
      rows.append(r)
 write(OUT/'event_diagnostics.csv',rows)
 for sp in ('validation','evaluation'):
  for lev in ('all','C','D'):
   for name in ('L','P','B0','H_CD'):
    z=[r for r in rows if r['split']==sp and r['method']==name and (lev=='all' or r['level']==lev)];ds=np.array([r['distance_0p05'] for r in z]);metrics.append({'split':sp,'level':lev,'method':name,'events':len(z),'xy_nll':np.mean([r['xy_nll'] for r in z]),'coverage_5pct':np.mean([r['hit_0p05'] for r in z]),'distance_mean_m':ds.mean(),'distance_median_m':np.median(ds),'distance_p90_m':np.percentile(ds,90),'miss_distance_mean_m':ds[np.array([not r['hit_0p05'] for r in z])].mean()})
 write(OUT/'metrics_by_period.csv',metrics);return rows,metrics
def postprocess(rows):
 monthly=[]
 for sp in ('validation','evaluation'):
  for month in sorted({r['month'] for r in rows if r['split']==sp}):
   for name in ('L','P','B0','H_CD'):
    z=[r for r in rows if r['split']==sp and r['month']==month and r['method']==name];monthly.append({'split':sp,'month':month,'method':name,'events':len(z),'xy_nll':np.mean([r['xy_nll'] for r in z]),'coverage_5pct':np.mean([r['hit_0p05'] for r in z]),'distance_mean_m':np.mean([r['distance_0p05'] for r in z])})
 write(OUT/'metrics_by_month.csv',monthly);paired=[]
 for sp in ('validation','evaluation'):
  z=[r for r in rows if r['split']==sp];by={(r['source_row'],r['method']):r for r in z};months=sorted({r['month'] for r in z});rng=np.random.default_rng(42)
  for ref in ('L','B0','H_CD'):
   vals=[{'month':by[(sr,'P')]['month'],'dnll':by[(sr,'P')]['xy_nll']-by[(sr,ref)]['xy_nll'],'dhit':by[(sr,'P')]['hit_0p05']-by[(sr,ref)]['hit_0p05'],'ddist':by[(sr,'P')]['distance_0p05']-by[(sr,ref)]['distance_0p05']} for sr in sorted({r['source_row'] for r in z})]
   for key in ('dnll','dhit','ddist'):
    boot=[]
    for _ in range(1000):
     draw=rng.choice(months,len(months),replace=True);a=[v[key] for m in draw for v in vals if v['month']==m];boot.append(np.mean(a))
    lo,md,hi=np.quantile(boot,[.025,.5,.975]);paired.append({'split':sp,'comparison':'P-'+ref,'metric':key,'mean':np.mean([v[key] for v in vals]),'ci_low':lo,'bootstrap_median':md,'ci_high':hi,'zero_event_resamples':0})
 write(OUT/'paired_intervals.csv',paired)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--evaluate-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);prot=[SRC,REF/'production_daily.csv',REF/'mining_positions_calibrated.csv'];before={str(p):sha(p) for p in prot};t=time.perf_counter();d,frames,conds,mean,std,mm,traces=setup();td=days(d,'train');assert len(td)==164 and sum(int(d.counts[i,2:4].sum()) for i in td)==515;write(OUT/'train_event_manifest.csv',[{'date':d.days[i],'source_row':e[5],'level':'ABCD'[e[0]]} for i in td for e in d.events[i] if e[0]>=2]);write(OUT/'field_trace.csv',traces);dump(OUT/'protocol.json',{'seed':42,'groups':['L_D-2','P_D_actual_as_plan'],'history':'D-9..D-1 9 frames; target/future microseismic forbidden','effective_batch_days':16,'network':'4->8 stem; ConvGRU8; concat condition20; 28->16->1','parameters':parameter_count(PlanXY()),'normalization':{'mean':mean.tolist(),'std':std.tolist()},'mining':mm})
 initial=None;torch.manual_seed(42);np.random.seed(42);random.seed(42);initial={k:v.cpu().clone() for k,v in PlanXY().state_dict().items()};torch.save({'state_dict':initial,'seed':42},CK/'common_initial.pt');micro=benchmark(d,frames,conds['L']);dump(OUT/'preflight.json',{'status':'passed','train_days':164,'train_events':515,'microbatch':micro,'gpu':torch.cuda.get_device_name(0),'future_microseismic_channels':0})
 if a.preflight:print(json.dumps({'status':'preflight_passed','microbatch':micro}));return
 steps={g:int(torch.load(CK/f'{g}_last.pt',map_location='cpu',weights_only=False).get('steps',0)) for g in ('L','P') if (CK/f'{g}_last.pt').exists()}
 if not a.evaluate_only:
  for g in ('L','P'):
   last=CK/f'{g}_last.pt'
   if last.exists() and torch.load(last,map_location='cpu',weights_only=False).get('training_complete'):steps[g]=torch.load(last,map_location='cpu',weights_only=False)['steps']
   else:steps[g]=train(g,d,frames,conds[g],micro,initial)
 rows,metrics=evaluate(d,frames,conds,micro);postprocess(rows);q={(r['split'],r['level'],r['method']):r for r in metrics};useful=all(float(q[(sp,'all','P')]['coverage_5pct'])>float(q[(sp,'all','L')]['coverage_5pct']) and float(q[(sp,'all','P')]['xy_nll'])<=float(q[(sp,'all','L')]['xy_nll']) and float(q[(sp,'all','P')]['distance_p90_m'])<=float(q[(sp,'all','L')]['distance_p90_m']) for sp in ('validation','evaluation'));fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained')
 for name in ('L','P','B0','H_CD'):
  z=[r for r in rows if r['method']==name];ax[0].plot([100*b for b in BUD],[np.mean([r['hit_'+str(b).replace('.','p')] for r in z]) for b in BUD],marker='o',label=name);ax[1].hist([r['distance_0p05'] for r in z],bins=20,histtype='step',label=name)
 for g in ('L','P'):h=read(OUT/f'{g}_training_history.csv');ax[2].plot([int(r['epoch']) for r in h if r['val_nll']!='NA'],[float(r['val_nll']) for r in h if r['val_nll']!='NA'],label=g)
 for a0 in ax:a0.legend();fig.savefig(FIG/'summary.png',dpi=180);fig.savefig(FIG/'summary.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'summary','png':'figures/summary.png','pdf':'figures/summary.pdf'}]);after={str(p):sha(p) for p in prot};check={'status':'completed_and_stopped','formal_training_runs':2,'seed':42,'steps':steps,'events':175,'event_rows':len(rows),'protected_unchanged':before==after,'target_condition_consistent_gain':useful,'promotion_recommended':False};dump(OUT/'numeric_checks.json',check);dump(OUT/'completion.json',check);dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t,'gpu':torch.cuda.get_device_name(0),'peak_MiB':torch.cuda.max_memory_allocated()/2**20});dump(OUT/'source_manifest.json',before);(OUT/'README_中文.md').write_text('# 目标日计划条件纯XY\n\nL/P各seed42匹配训练一次。P使用D日actual_as_plan，不使用D日或未来微震。状态completed_and_stopped。目标日条件双期一致点估计收益：'+str(useful)+'。无工程容差，不能声称达到部署精度；D样本少，后期为回顾评价。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(check),flush=True)
if __name__=='__main__':main()