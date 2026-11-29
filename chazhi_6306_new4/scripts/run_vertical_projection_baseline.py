"""XZ/YZ独立预测参照：预检、六次训练、统一终评、静态图与岩层接口。"""
from __future__ import annotations
import argparse,csv,hashlib,json,math,os,random,sys,time,uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,torch
from vertical_projection_baseline import *
from xy_clean_legacy_protocol import load_history_data,build_mining_conditions,rng_state,restore_rng

TASK='vertical_projection_baseline_v1';OUT=ROOT/'results'/TASK;CK=OUT/'checkpoints';FIG=OUT/'figures'
PLAN=ROOT/'.ai-bridge/current-plan.md';SEEDS=(42,43,44);RUNS=tuple((v,s) for v in VIEWS for s in SEEDS)
PLAN_SHA=sha256(PLAN);BUDGETS=(.01,.05,.10)
def dump(p,x):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def write(p,rows):
 rows=list(rows);Path(p).parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r));h=Path(p).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,fields);w.writeheader();w.writerows(rows);h.close()
def atom(q,p):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp');torch.save(q,t);os.replace(t,p)
def protocol_hash(data,frames,mining):
 q={'task':TASK,'plan':PLAN_SHA,'source':data.source_hash,'domain':data.domain_hash,'view':data.view,'frames':hashlib.sha256(frames.tobytes()).hexdigest(),'mining':hashlib.sha256(mining.tobytes()).hexdigest(),'training':'Adam .001 wd0 batch16 clip5 max50 patience8 delta1e-7 AMP'}
 return hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest()
def setup_view(view,xy_mining):
 data=load_projection_data(view);frames,mean,std=history_frames(data);mining=project_mining_conditions(xy_mining,view,len(data.z_edges)-1)
 hs={'task_id':TASK,'plan_hash':PLAN_SHA,'view':view,'source_hash':data.source_hash,'domain_hash':data.domain_hash,'feature_hash':hashlib.sha256(frames.tobytes()).hexdigest(),'mining_hash':hashlib.sha256(mining.tobytes()).hexdigest(),'protocol_hash':protocol_hash(data,frames,mining)}
 return data,frames,mining,mean,std,hs
def initial(view,seed):
 torch.manual_seed(seed);m=VerticalProjectionModel();nnz=int(torch.count_nonzero(m.head.weight)+torch.count_nonzero(m.head.bias));
 if nnz:raise AssertionError('head非零')
 return m
def indices(data,split):return valid_days(data,split)
def batch(arr,target,cond,ids,device):
 ii=np.asarray(ids,int);seq=np.stack([arr[i-9:i] for i in ii]);return torch.as_tensor(seq,device=device),torch.as_tensor(target[ii],device=device,dtype=torch.float32),torch.as_tensor(cond[ii],device=device)
def validate(m,data,frames,mining,ids,device):
 m.eval();num=den=0.;la=torch.as_tensor(np.log(data.cell_areas),device=device,dtype=torch.float32)
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,y,c=batch(frames,data.counts[:,2:4].sum(1),mining,ids[a:a+16],device)
   with torch.autocast(device_type='cuda',dtype=torch.float16):lp=m(x,c,la)
   num+=float(-(y*lp).sum());den+=float(y.sum())
 return num/den
def payload(view,seed,m,opt,sc,epoch,steps,best,bestep,bad,hist,complete,hs):
 return {**hs,'seed':seed,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'scaler':sc.state_dict(),'epoch':epoch,'optimizer_steps':steps,'best_val':best,'best_epoch':bestep,'bad_epochs':bad,'history':hist,'rng':rng_state(),'training_complete':complete}
def train(view,seed,data,frames,mining,hs):
 device='cuda';last=CK/f'{view}_seed{seed}_last.pt';bestp=CK/f'{view}_seed{seed}_best.pt';q=torch.load(last,map_location='cpu',weights_only=False) if last.exists() else None
 if q:
  for k,v in {**hs,'seed':seed}.items():
   if q.get(k)!=v:raise RuntimeError(f'{last} {k} mismatch')
  if q['training_complete']:return q
 m=initial(view,seed).to(device);opt=torch.optim.Adam(m.parameters(),lr=.001);sc=torch.cuda.amp.GradScaler();td=indices(data,'train');vd=indices(data,'validation')
 if q:m.load_state_dict(q['state_dict']);opt.load_state_dict(q['optimizer']);sc.load_state_dict(q['scaler']);epoch=q['epoch'];steps=q['optimizer_steps'];best=q['best_val'];bestep=q['best_epoch'];bad=q['bad_epochs'];hist=q['history'];restore_rng(q['rng'])
 else:
  best=validate(m,data,frames,mining,vd,device);bestep=steps=bad=0;epoch=1;hist=[{'view':view,'seed':seed,'epoch':0,'train_nll':'NA','validation_nll':best,'optimizer_steps':0}];atom({'state_dict':m.state_dict(),'epoch':0,'validation_nll':best,**hs,'seed':seed},bestp)
 la=torch.as_tensor(np.log(data.cell_areas),device=device,dtype=torch.float32);target=data.counts[:,2:4].sum(1);started=time.perf_counter()
 while epoch<=50 and bad<8:
  m.train();num=den=0.;order=np.random.default_rng(seed+epoch).permutation(td)
  for a in range(0,len(order),16):
   x,y,c=batch(frames,target,mining,order[a:a+16],device);d=float(y.sum());opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.float16):n=-(y*m(x,c,la)).sum();loss=n/d
   sc.scale(loss).backward();sc.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);sc.step(opt);sc.update();steps+=1;num+=float(n.detach());den+=d
  val=validate(m,data,frames,mining,vd,device)
  if val<best-1e-7:best=val;bestep=epoch;bad=0;atom({'state_dict':m.state_dict(),'epoch':epoch,'validation_nll':val,**hs,'seed':seed},bestp)
  else:bad+=1
  hist.append({'view':view,'seed':seed,'epoch':epoch,'train_nll':num/den,'validation_nll':val,'optimizer_steps':steps});write(OUT/f'{view}_seed{seed}_training_history.csv',hist);epoch+=1;complete=bad>=8 or epoch>50;atom(payload(view,seed,m,opt,sc,epoch,steps,best,bestep,bad,hist,complete,hs),last);print(json.dumps({'view':view,'seed':seed,'epoch':epoch-1,'best_epoch':bestep,'val':val,'elapsed_s':time.perf_counter()-started}),flush=True)
 return torch.load(last,map_location='cpu',weights_only=False)
def geology_audit(datas):
 paths=[ROOT/'data/reference/canonical_profiles.csv',ROOT/'data/reference/collars.csv',ROOT/'data/reference/coal3_anchors.csv',ROOT/'data/reference/geology_model.json',ROOT/'data/reference/geology_summary.json',ROOT/'data/source/output_source_manifest.json']
 model=json.loads(paths[3].read_text(encoding='utf8'));summary=json.loads(paths[4].read_text(encoding='utf8'));rows=list(csv.DictReader(paths[0].open(encoding='utf-8-sig')))
 observed=sum(r['is_observed_3d_truth'].lower()=='true' for r in rows);audit={'status':'interface_ready_pending_3d_geology','files':{str(p.relative_to(ROOT)):sha256(p) for p in paths},'canonical_rows':len(rows),'boreholes':summary['boreholes'],'observed_3d_truth_rows':observed,'model_mode':model['mode'],'z_datum_verified':model['z_datum_verified'],'geology_as_of_availability_verified':summary['geology_as_of_availability_verified'],'mean_unknown_fraction_over_legacy_domain':summary['mean_unknown_fraction_over_domain'],'decision':'现有8孔条件粗模型及170孔层序可作条件情景/图件参照，不作为本轮完整5m域已知三维真值；不静默水平延伸。','required_future_source':'经Z基准核验、带XY定位且覆盖研究域的三维层界/体积分数；缺失区保持unknown。','interface':{}}
 for d in datas:
  f=geology_unknown_interface(d.z_edges,d.horizontal_edges);p=OUT/'geology_interface'/f'{d.view}_unknown_interface.npz';p.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(p,fractions=f,z_edges=d.z_edges,horizontal_edges=d.horizontal_edges,channels=np.array([f'L{i:02d}' for i in range(6,21)]+['unknown']))
  audit['interface'][d.view]={'path':str(p.relative_to(ROOT)),'shape':list(f.shape),'fraction_sum_max_error':float(np.max(abs(f.sum(0)-1))),'known_fraction':float(f[:-1].sum()),'unknown_fraction':1.0,'sha256':sha256(p)}
 dump(OUT/'geology_source_audit.json',audit);return audit
def preflight(contexts):
 checks=[];man=[]
 for view,(data,frames,mining,mean,std,hs) in contexts.items():
  assert data.counts.shape[2:]==(75,304 if view=='XZ' else 107);assert len(indices(data,'train'))==164;assert sum(int(data.counts[i,2:4].sum()) for i in indices(data,'train'))==515;assert sum(int(data.counts[i,2:4].sum()) for i in indices(data,'validation'))==36;assert sum(int(data.counts[i,2:4].sum()) for i in indices(data,'evaluation'))==139
  assert np.allclose(data.cell_areas.sum(),(data.horizontal_edges[-1]-data.horizontal_edges[0])*(data.z_edges[-1]-data.z_edges[0]));assert data.cell_areas[-1,0]<25
  for seed in SEEDS:
   m=initial(view,seed);x=torch.as_tensor(np.stack([frames[0:9],frames[1:10]]),dtype=torch.float32);c=torch.as_tensor(mining[9:11],dtype=torch.float32);la=torch.as_tensor(np.log(data.cell_areas),dtype=torch.float32);p=m(x,c,la).exp();assert torch.allclose(p.sum((1,2)),torch.ones(2),atol=1e-6);state=state_sha256(m.state_dict());man.append({'view':view,'seed':seed,'initial_state_sha256':state,'parameters':sum(v.numel() for v in m.parameters()),'head_zero':1});checks.append({'view':view,'seed':seed,'probability_sum_error':float(abs(p.sum((1,2))-1).max())})
 assert event_keys(contexts['XZ'][0],'evaluation')==event_keys(contexts['YZ'][0],'evaluation')
 write(OUT/'initialization_manifest.csv',man);dump(OUT/'protocol.json',{'title':'XZ/YZ独立条件空间预测参照','task_id':TASK,'plan_sha256':PLAN_SHA,'views':['XZ','YZ'],'seeds':list(SEEDS),'formal_training_runs':6,'target':'daily C+D count distribution','history':'D-9..D-1 AB/CD raw projected counts','conditions':'P-style 20 XY mining channels reduced over eliminated axis and broadcast over Z','background':'physical section area; final Z cell thickness 0.93m','reference':'D-9..D-1 CD; Gaussian sigma horizontal=80m, vertical=10m; 99% history + 1% area','training':{'Adam_lr':.001,'weight_decay':0,'batch':16,'AMP':True,'clip':5,'max_epochs':50,'patience':8,'min_delta':1e-7},'evaluation':'2023-01-01..2024-01-18 one-shot; C/D/CD; full domain; hard physical-area budgets 1/5/10%'});dump(OUT/'preflight.json',{'status':'passed','formal_training_runs_started':0,'expected_runs':[f'{v}{s}' for v,s in RUNS],'gpu':torch.cuda.get_device_name(0),'checks':checks,'train_days':164,'train_cd_events':515,'validation_cd_events':36,'evaluation_cd_events':139,'event_manifest_cross_view_exact':True})
def predict_model(data,frames,mining,view,seed):
 q=torch.load(CK/f'{view}_seed{seed}_best.pt',map_location='cpu',weights_only=False);m=VerticalProjectionModel().cuda().eval();m.load_state_dict(q['state_dict']);ids=indices(data,'evaluation');out=[];la=torch.as_tensor(np.log(data.cell_areas),device='cuda',dtype=torch.float32)
 with torch.inference_mode():
  for a in range(0,len(ids),16):
   x,_,c=batch(frames,data.counts[:,2:4].sum(1),mining,ids[a:a+16],'cuda')
   with torch.autocast(device_type='cuda',dtype=torch.float16):p=m(x,c,la).exp().cpu().numpy()
   out.extend(p)
 return ids,np.asarray(out),q
def evaluate_method(data,ids,preds,method,model_seed='NA'):
 rows=[];target_all=data.counts
 for idx,p in zip(ids,preds):
  for subset,lev in [('C',(2,)),('D',(3,)),('CD',(2,3))]:
   target=target_all[idx,list(lev)].sum(0,dtype=np.int64);n=int(target.sum());
   if not n:continue
   tiny=np.finfo(float).tiny;density=p/data.cell_areas;row={'view':data.view,'method':method,'seed':model_seed,'date':data.days[idx],'subset':subset,'events':n,'nll':float(-(target*np.log(np.maximum(p,tiny))).sum()/n),'density_nll':float(-(target*np.log(np.maximum(density,tiny))).sum()/n),**z_marginal_metrics(p,target,data.z_edges)}
   ev=[e for e in data.events[idx] if e['level_index'] in lev]
   for frac in BUDGETS:
    mask,meta=hard_area_prefix(p,data.cell_areas,frac);row[f'coverage_{int(frac*100)}pct']=sum(mask[e['z_index'],e['horizontal_index']] for e in ev)/n;dist=[point_to_selected_rectangles(e['horizontal_m'],e['z_m'],mask,data.horizontal_edges,data.z_edges) for e in ev];row[f'distance_{int(frac*100)}pct_m']=float(np.mean(dist));row[f'area_{int(frac*100)}pct_m2']=meta['selected_area_m2']
   rows.append(row)
 return rows
def finalize(contexts):
 daily=[];cache={};runrows=[]
 for view,(data,frames,mining,mean,std,hs) in contexts.items():
  ids=indices(data,'evaluation');refcd=history_reference(data,(2,3));refab=history_reference(data,(0,1));daily+=evaluate_method(data,ids,refcd[ids],'history_CD');daily+=evaluate_method(data,ids,refab[ids],'history_AB')
  for seed in SEEDS:
   ids,p,q=predict_model(data,frames,mining,view,seed);daily+=evaluate_method(data,ids,p,'learned',seed);cache[(view,seed)]=(ids,p);last=torch.load(CK/f'{view}_seed{seed}_last.pt',map_location='cpu',weights_only=False);runrows.append({'view':view,'seed':seed,'selected_epoch':q['epoch'],'validation_nll':q['validation_nll'],'last_epoch':last['epoch']-1,'optimizer_steps':last['optimizer_steps'],'training_complete':last['training_complete'],'best_state_sha256':state_sha256(q['state_dict'])})
 write(OUT/'daily_metrics.csv',daily);write(OUT/'training_runs.csv',runrows)
 summary=[]
 for key in sorted({(r['view'],r['method'],str(r['seed']),r['subset']) for r in daily}):
  rr=[r for r in daily if (r['view'],r['method'],str(r['seed']),r['subset'])==key];w=np.array([r['events'] for r in rr],float);q={'view':key[0],'method':key[1],'seed':key[2],'subset':key[3],'days':len(rr),'events':int(w.sum())}
  for metric in ['nll','density_nll','z_nll','z_density_nll','z_w1_m']+[f'{x}_{b}pct'+('_m' if x=='distance' else '') for x in ('coverage','distance') for b in (1,5,10)]:q[metric]=float(np.average([r[metric] for r in rr],weights=w))
  summary.append(q)
 write(OUT/'summary_metrics.csv',summary);FIG.mkdir(parents=True,exist_ok=True)
 # 训练曲线
 fig,ax=plt.subplots(1,2,figsize=(12,4));
 for j,v in enumerate(VIEWS):
  for s in SEEDS:
   h=list(csv.DictReader((OUT/f'{v}_seed{s}_training_history.csv').open(encoding='utf-8-sig')));ax[j].plot([int(r['epoch']) for r in h],[float(r['validation_nll']) for r in h],label=f'seed{s}')
  ax[j].set(title=f'{v} validation',xlabel='epoch',ylabel='NLL/event');ax[j].legend()
 fig.tight_layout();fig.savefig(FIG/'training_curves.png',dpi=180);plt.close(fig)
 # 汇总与代表日
 fig,ax=plt.subplots(1,2,figsize=(12,4));
 for j,v in enumerate(VIEWS):
  rr=[r for r in summary if r['view']==v and r['subset']=='CD'];labels=[f"{r['method']}\n{r['seed']}" for r in rr];ax[j].bar(range(len(rr)),[r['nll'] for r in rr]);ax[j].set_xticks(range(len(rr)),labels,rotation=30,ha='right');ax[j].set_title(f'{v} 2023-2024 CD NLL')
 fig.tight_layout();fig.savefig(FIG/'evaluation_nll.png',dpi=180);plt.close(fig)
 for view,(data,frames,mining,*_) in contexts.items():
  ids,p=cache[(view,42)];pos=int(np.argmax([data.counts[i,2:4].sum() for i in ids]));i=ids[pos];truth=data.counts[i,2:4].sum(0);ref=history_reference(data,(2,3))[i];extent=[data.horizontal_edges[0],data.horizontal_edges[-1],data.z_edges[0],data.z_edges[-1]];fig,ax=plt.subplots(1,3,figsize=(15,4),sharey=True)
  for a,q,t in zip(ax,[truth,ref,p[pos]],['truth counts','history CD','learned seed42']):im=a.imshow(q,origin='lower',aspect='auto',extent=extent,cmap='magma');a.set_title(t);a.set_xlabel(view[0]+' (m)');fig.colorbar(im,ax=a)
  ax[0].set_ylabel('catalog Z (m)');fig.suptitle(f'{view} representative high-count day {data.days[i]}');fig.tight_layout();fig.savefig(FIG/f'{view}_representative_day.png',dpi=180);plt.close(fig)
 # 地质接口静态图
 fig,ax=plt.subplots(1,2,figsize=(10,3));
 for a,v in zip(ax,VIEWS):d=contexts[v][0];a.imshow(geology_unknown_interface(d.z_edges,d.horizontal_edges)[-1],origin='lower',aspect='auto',vmin=0,vmax=1,cmap='Greys');a.set_title(f'{v}: unknown=1 (pending 3D source)')
 fig.tight_layout();fig.savefig(FIG/'geology_interface_status.png',dpi=180);plt.close(fig)
 best={v:min([r for r in summary if r['view']==v and r['method']=='learned' and r['subset']=='CD'],key=lambda r:r['nll']) for v in VIEWS};hist={v:[r for r in summary if r['view']==v and r['method']=='history_CD' and r['subset']=='CD'][0] for v in VIEWS};geo=json.loads((OUT/'geology_source_audit.json').read_text(encoding='utf8'))
 text='# XZ/YZ独立预测参照与岩层接口阶段总结\n\n本阶段严格执行六次正式训练（XZ/YZ × seeds 42/43/44），随后一次性评价2023-01-01至2024-01-18；未扩展能级、分期、5m网格或计算域。\n\n## 结果\n'
 for v in VIEWS:text+=f"- {v}最佳seed={best[v]['seed']}，CD全域NLL/事件={best[v]['nll']:.6f}；固定历史CD参照={hist[v]['nll']:.6f}；Z-W1={best[v]['z_w1_m']:.3f}m。\n"
 text+='\n评价同时保存C/D/CD的概率NLL、物理面积密度NLL、1%/5%/10%硬面积覆盖与到选区矩形的米制距离、Z边缘NLL/密度NLL/W1。模型是独立剖面参照，不是原XY P的Z外推。\n\n## 岩层来源与接口\n现有canonical_profiles/collars/coal3_anchors可追溯到旧stage输出，但geology_model明确is_observed_3d_truth=false、Z基准未核验，旧条件模型未知比例高；因此未把水平/平面延伸当全域三维真值。已生成守恒unknown接口（每格unknown=1），未来仅接受经Z基准核验且带XY覆盖的三维层界/体积分数，缺失保持unknown。\n\n## 停止\n完成后停止；未启动地质融合训练、KDE、标签搜索、额外seed或任何后续实验。\n'
 (OUT/'README_中文.md').write_text(text,encoding='utf8');dump(OUT/'completion.json',{'status':'completed_stopped','formal_training_runs':6,'training_runs':runrows,'best_learned_cd':best,'history_cd':hist,'geology_status':geo['status'],'figures':sorted(str(p.relative_to(OUT)) for p in FIG.glob('*.png'))})
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--preflight',action='store_true');ap.add_argument('--finalize-only',action='store_true');a=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True);CK.mkdir(exist_ok=True)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 xy=load_history_data();xy_mining,audit,meta=build_mining_conditions(xy);contexts={v:setup_view(v,xy_mining) for v in VIEWS};geology_audit([contexts[v][0] for v in VIEWS]);preflight(contexts)
 if a.preflight:print('{"status":"preflight_passed","formal_training_runs_started":0}');return
 if not a.finalize_only:
  runs=[]
  for v,s in RUNS:q=train(v,s,*contexts[v][:3],contexts[v][5]);runs.append({'view':v,'seed':s,'best_epoch':q['best_epoch'],'complete':q['training_complete']})
  dump(OUT/'training_complete.json',{'status':'trained_waiting_for_finalize','formal_training_runs':6,'runs':runs})
 finalize(contexts);print(json.dumps({'status':'completed_stopped','output':str(OUT)},ensure_ascii=False))
if __name__=='__main__':main()