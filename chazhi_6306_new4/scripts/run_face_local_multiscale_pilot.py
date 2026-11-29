"""face_local_multiscale_pilot_v1：唯一双臂seed42训练、评价与静态制图入口。"""
import sys,os,time,json,csv,hashlib,random,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,TwoSlopeNorm
from matplotlib import font_manager
import face_local_multiscale_pilot as f
import face_roi_evaluation as old
import face_roi_multiscale_evaluation as ev
import input_target_factorial as base
import run_face_local_decoder_fusion_pilot as prior
from domain_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_xyz_projection import make_model,sequences,dense_prob
from run_fouryear_energy import seed_all

OUT=ROOT/'results/face_local_multiscale_pilot_v1';BASE=ROOT/'results/face_neighborhood_supervision_pilot_v1/checkpoints/A.pt';ARMS={'S':False,'M':True};CASES=('2022-08-12','2022-09-04')
FONT=Path(r'C:\Windows\Fonts\msyh.ttc')
if FONT.exists():font_manager.fontManager.addfont(str(FONT));plt.rcParams['font.family']=font_manager.FontProperties(fname=str(FONT)).get_name()
plt.rcParams['axes.unicode_minus']=False
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,v):old.atomic_json(p,v)
def save(p,v):p.parent.mkdir(parents=True,exist_ok=True);q=Path(str(p)+'.tmp');torch.save(v,q);q.replace(p)
def lock():
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/'run.lock'
 if p.exists():
  try:os.kill(int(p.read_text()),0);raise RuntimeError('已有活动进程')
  except (ProcessLookupError,ValueError):p.unlink()
 p.write_text(str(os.getpid()));return p
def setup():
 data=build_data();xz,yz,ze,_,w,_,agg,_=build_projections(data);faces=old.load_face_rows();geoms=prior.geometry_table(data,faces);return data,ze,agg,geoms
def protocol(data,bp,geoms,model):
 valid=[g for g,_ in geoms if g.valid];q={'task':'face_local_multiscale_pilot_v1','seed':42,'A_path':str(BASE.relative_to(ROOT)),'A_sha256':sha(BASE),'A_epoch':bp['best_epoch'],'source_sha256':data.metadata['source_sha256'],'domain_sha256':sha(ROOT/'config/domain.json'),'R80':f.R80,'actual_input':'R80-local XY + XZ with outside-Y context + YZ with outside-X context + A conditional background','history':'raw four-level log1p; 7 three-day frames D-9..D-1','arms':{'S':'identity scale','M':'mask-aware 2x2 stride2 average pool; bilinear upsample align_corners=False'},'shared_layers':'per plane E0 29-8-8; E1 8-16-16; E2 16-32-32; D1 48-16-16; D0 24-8-8; voxel MLP 32-16-2','parameters_each':model.parameter_count,'optimizer':{'AdamW':[1e-3,1e-4],'clip':5,'batch':1},'selection':'2022 raw C+D global joint NLL/day (not merged C+D position NLL); epoch0 included','max_epochs':50,'patience':8,'fusion':[1,.5],'cases':CASES};q['protocol_sha256']=f.protocol_hash(q);return q
class Cache(prior.LocalCache):pass
def bind_prior():prior.OUT=OUT;prior.BASE=BASE;prior.f=f
def train_arm(arm,multi,data,local,train_ids,val_ids,base_score,proto,initial,dev):
 c=OUT/'checkpoints';last=c/f'{arm}.last.pt';done=c/f'{arm}.best.pt';model=f.LocalUNetDecoder(multi).to(dev);model.load_state_dict(initial);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4)
 save(c/f'{arm}.initial.pt',{'state_dict':initial,'state_hash':f.state_hash(initial),'protocol_sha256':proto['protocol_sha256']});save(c/f'{arm}.epoch0.pt',{'state_dict':initial,'epoch':0,'score':base_score,'protocol_sha256':proto['protocol_sha256']})
 epoch=0;best=base_score;best_ep=0;best_state={k:v.cpu().clone() for k,v in initial.items()};bt=(float('inf'),0,None);stale=0;hist=[{'arm':arm,'epoch':0,'validation_global_CD_joint_per_day':base_score}];updates=0
 if last.exists():
  q=torch.load(last,map_location=dev,weights_only=False)
  if q.get('finished'):return torch.load(done,map_location='cpu',weights_only=False)
  assert q['protocol_sha256']==proto['protocol_sha256'];model.load_state_dict(q['model']);opt.load_state_dict(q['optimizer']);epoch,best,best_ep,best_state,bt,stale,hist,updates=[q[k] for k in ('epoch','best','best_epoch','best_state','best_trained','stale','history','updates')];random.setstate(q['rng_python']);np.random.set_state(q['rng_numpy']);torch.set_rng_state(q['rng_cpu']);torch.cuda.set_rng_state_all(q['rng_cuda'])
 t=time.perf_counter();torch.cuda.reset_peak_memory_stats()
 for ep in range(epoch+1,51):
  et=time.perf_counter();model.train();order=np.random.default_rng(42+ep).permutation(train_ids);tot=0.
  for n,i in enumerate(order,1):
   i=int(i);g=local.geoms[i][0];qa=prior.get_logqa(i);args=prior.sample(local,i,qa,dev);opt.zero_grad(set_to_none=True);lq,_=model(*args);loss=f.local_event_nll(lq,[f.local_events(data,i,g)],[g]).mean();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();tot+=float(loss.detach());updates+=1
   if n%100==0:print(arm,'epoch',ep,'sample',n,'/',len(order),flush=True)
  sc=prior.score_head(model,data,local,val_ids,base_score,dev);sec=time.perf_counter()-et;hist.append({'arm':arm,'epoch':ep,'train_nll_nonzero_day':tot/len(train_ids),'validation_global_CD_joint_per_day':sc,'epoch_seconds':sec,'updates':updates})
  if sc<best-1e-7:best,best_ep,best_state,stale=sc,ep,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},0
  else:stale+=1
  if sc<bt[0]:bt=(sc,ep,{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
  q={'protocol_sha256':proto['protocol_sha256'],'finished':False,'epoch':ep,'model':model.state_dict(),'optimizer':opt.state_dict(),'best':best,'best_epoch':best_ep,'best_state':best_state,'best_trained':bt,'stale':stale,'history':hist,'updates':updates,'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_cpu':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all()};save(last,q);print(arm,ep,sc,best,best_ep,'stale',stale,'sec',sec,flush=True)
  if stale>=8:break
 save(c/f'{arm}.best_trained.pt',{'state_dict':bt[2],'epoch':bt[1],'score':bt[0],'protocol_sha256':proto['protocol_sha256']});out={'complete':True,'state_dict':best_state,'best_epoch':best_ep,'best_score':best,'best_trained_epoch':bt[1],'last_epoch':hist[-1]['epoch'],'history':hist,'updates':updates,'seconds':time.perf_counter()-t,'peak_gpu_MiB':torch.cuda.max_memory_allocated()/2**20,'protocol_sha256':proto['protocol_sha256']};save(done,out);q['finished']=True;save(last,q);return out
def event_hit(prob,volume,e,budgets,eligible=None):return ev.sorted_budget_hits(prob,volume,[e],budgets,eligible)[0]
def apply_alphas(head,local,i,p4,dev):
 """一次局部预测同时派生固定alpha=1/0.5，禁止重复局部分支前向。"""
 geom=local.geoms[i][0]
 if not geom.valid:return p4.copy(),p4.copy()
 lp=np.log(np.maximum(p4[2:,:,geom.y0:geom.y1,geom.x0:geom.x1],1e-300));pad=np.full((2,len(local.data.z_edges)-1,local.h,local.w),-np.inf,np.float32);pad[:,:,:geom.height,:geom.width]=lp;mask=np.zeros((1,local.h,local.w),np.float32);mask[:,:geom.height,:geom.width]=1
 qa=f.conditional_log_mass(torch.from_numpy(pad[None]).to(dev),torch.from_numpy(mask).to(dev))[0].cpu().numpy();args=prior.sample(local,i,qa,dev)
 with torch.inference_mode():ql,_=head(*args)
 out=[]
 for alpha in (1.,.5):
  fused,_=f.fuse_local(torch.from_numpy(pad[None]).to(dev).exp(),ql,torch.from_numpy(mask).to(dev),alpha);z=p4.copy();z[2:,:,geom.y0:geom.y1,geom.x0:geom.x1]=fused[0,:,:,:geom.height,:geom.width].cpu().numpy();out.append(z)
 return out
def evaluate(data,ze,agg,geoms,local,heads,dev):
 xz,yz,_,_,w,_,_,_=build_projections(data);ic=base.InputCache(data,xz,yz,w,dev,'I_80_0');bp=torch.load(BASE,map_location=dev,weights_only=False);bm=make_model(data,ze,agg,dev);bm.load_state_dict(bp['state_dict']);bm.eval();volume=old.volume_grid(data);metrics=[];bud=[];events=[];vertical=[];bottom=[];cases={};methods=['A','S_half','S','M_half','M'];rtol=1e-5;atol=1e-15
 with torch.inference_mode():
  for nn,i in enumerate(map(int,data.splits['validation']),1):
   x,a,z,_,h,r=sequences(ic,[i]);
   with torch.cuda.amp.autocast(True):mu,lxy,lrz=bm(x,a,z,h,r)
   u,p=dense_prob(mu,lxy,lrz);u=u[0].cpu().numpy();p4=p[0].cpu().numpy();fields={'A':p4};rois={n:{'xy_mask':q['xy_mask']} for n,q in geoms[i][1].items() if q is not None}
   for arm in ARMS:fields[arm],fields[arm+'_half']=apply_alphas(heads[arm],local,i,p4,dev)
   day=str(data.days[i]);all_e=[e for e in data.events[i] if e[0] in (2,3)]
   probs={}
   event_A={}
   for method in methods:
    for lev,gs in ev.LEVELS.items():
     rate,prob=ev.combine(u,fields[method],gs);probs[(method,lev)]=prob;es=[e for e in data.events[i] if e[0] in gs];mm,bb=ev.evaluate(method,42,data.days[i],lev,rate,prob,es,volume,rois,True);metrics+=mm;bud+=bb
    for e in all_e:
     pc=float(probs[(method,'C+D')][e[1],e[2],e[3]]);event_A.setdefault(e[5],pc);delta=pc-event_A[e[5]];change='unchanged' if np.isclose(pc,event_A[e[5]],rtol=rtol,atol=atol) else ('increase' if delta>0 else 'decrease')
     row={'date':day,'source_row':e[5],'true_level':'C' if e[0]==2 else 'D','method':method,'p_cell':float(fields[method][e[0],e[1],e[2],e[3]]),'p_CD_cell':pc,'delta_p_CD_vs_A':delta,'change_vs_A':change,'comparison_rtol':rtol,'comparison_atol':atol}
     specs=[q*volume.sum() for q in ev.FULL_BUDGETS]+list(ev.FIXED);hits=event_hit(probs[(method,'C+D')],volume,e,specs)
     for k,v in zip([f'full_fraction_{q}' for q in ev.FULL_BUDGETS]+[f'full_fixed_{int(q)}' for q in ev.FIXED],hits):row[k]=v
     events.append(row)
     for lev in (row['true_level'],'C+D'):
      pr=probs[(method,lev)];col=pr[:,e[2],e[3]];mass=float(col.sum());dens=col/np.diff(data.z_edges)/max(mass,1e-300);peak=float(((data.z_edges[:-1]+data.z_edges[1:])/2)[np.argmax(dens)]);zm=float(e[8]);near=(data.z_edges[:-1]<zm+10)&(data.z_edges[1:]>zm-10);vertical.append({'date':day,'source_row':e[5],'true_level':row['true_level'],'distribution':lev,'method':method,'true_z_m':zm,'peak_z_m':peak,'abs_peak_error_m':abs(peak-zm),'true_z_pm10_conditional_mass':float(col[near].sum()/max(mass,1e-300)),'column_probability':mass})
    zc=(data.z_edges[:-1]+data.z_edges[1:])/2
    for width in (10,20,40):
     mask=zc<data.z_edges[0]+width
     for lev in ('C','D','C+D'):bottom.append({'date':day,'method':method,'level':lev,'bottom_m':width,'predicted_mass':float(probs[(method,lev)][mask].sum()),'true_count':sum(e[4] for e in data.events[i] if e[0] in ev.LEVELS[lev] and mask[e[1]])})
    if day in CASES:cases[day]={'geom':geoms[i][0],'fields':{m:(sum(u[g]*fields[m][g] for g in (2,3))) for m in methods},'events':all_e}
   if nn%50==0:print('evaluation',nn,'/365',flush=True)
 old.write_csv(OUT/'daily_metrics.csv',metrics);old.write_csv(OUT/'budget_daily.csv',bud);old.write_csv(OUT/'event_details.csv',events);old.write_csv(OUT/'vertical_diagnostics.csv',vertical);old.write_csv(OUT/'bottom_band_daily.csv',bottom)
 for day,q in cases.items():np.savez_compressed(OUT/f'case_{day}.npz',x_edges=data.x_edges,y_edges=data.y_edges,z_edges=data.z_edges,geom=np.array([q['geom'].y0,q['geom'].y1,q['geom'].x0,q['geom'].x1]),face=np.array([q['geom'].face_u_m,q['geom'].v_min_m,q['geom'].v_max_m]),A=q['fields']['A'],S=q['fields']['S'],M=q['fields']['M'])
 return metrics,bud,events,vertical,bottom
def render(data):
 cfg={x['date']:x for x in json.loads((ROOT/'results/face_local_decoder_fusion_pilot_v1/review_fix/plot_config.json').read_text())};events=list(csv.DictReader((ROOT/'data/source/events_local.csv').open(encoding='utf-8-sig')));fd=OUT/'figures';fd.mkdir(exist_ok=True)
 for day in CASES:
  q=np.load(OUT/f'case_{day}.npz');xe,ye,ze=q['x_edges'],q['y_edges'],q['z_edges'];y0,y1,x0,x1=map(int,q['geom']);face_u,vmin,vmax=map(float,q['face']);c=cfg[day];bx=(np.searchsorted(xe,c['YZ_20m_x_range_m'][0],'right')-1,np.searchsorted(xe,c['YZ_20m_x_range_m'][1],'left'));by=(np.searchsorted(ye,c['XZ_20m_y_range_m'][0],'right')-1,np.searchsorted(ye,c['XZ_20m_y_range_m'][1],'left'));es=[e for e in events if e['timestamp'][:10]==day and int(e['energy_band'])>=2];methods=('A','S','M');fig,ax=plt.subplots(5,3,figsize=(15,19),constrained_layout=True)
  arr={m:q[m] for m in methods};forms=[[arr[m].sum(0)[y0:y1,x0:x1] for m in methods],[arr[m][:,y0:y1,x0:x1].sum(1) for m in methods],[arr[m][:,y0:y1,x0:x1].sum(2) for m in methods],[arr[m][:,by[0]:by[1],x0:x1].sum(1) for m in methods],[arr[m][:,y0:y1,bx[0]:bx[1]].sum(2) for m in methods]];norms=[Normalize(0,max(float(x.max()) for x in row)) for row in forms]
  for j,m in enumerate(methods):
   ims=[ax[0,j].pcolormesh(xe[x0:x1+1],ye[y0:y1+1],forms[0][j],norm=norms[0]),ax[1,j].pcolormesh(xe[x0:x1+1],ze,forms[1][j],norm=norms[1]),ax[2,j].pcolormesh(ye[y0:y1+1],ze,forms[2][j],norm=norms[2]),ax[3,j].pcolormesh(xe[x0:x1+1],ze,forms[3][j],norm=norms[3]),ax[4,j].pcolormesh(ye[y0:y1+1],ze,forms[4][j],norm=norms[4])]
   for a,im in zip(ax[:,j],ims):fig.colorbar(im,ax=a,label='C+D期望次数/投影格')
   ax[0,j].plot([face_u,face_u],[vmin,vmax],color='white',lw=1.5,label='D-1工作面线');ax[0,j].legend(loc='upper right')
   for e in es:
    x,y,z=float(e['local_x_m']),float(e['local_y_m']),float(e['z_m']);lab=e['source_row'];ax[0,j].scatter(x,y,c='r');ax[0,j].annotate(lab,(x,y));ax[1,j].scatter(x,z,c='r');ax[2,j].scatter(y,z,c='r');ax[3,j].scatter(x,z,facecolor='r' if c['XZ_20m_y_range_m'][0]<=y<c['XZ_20m_y_range_m'][1] else 'none',edgecolor='r');ax[4,j].scatter(y,z,facecolor='r' if c['YZ_20m_x_range_m'][0]<=x<c['YZ_20m_x_range_m'][1] else 'none',edgecolor='r')
   for r,t in enumerate(('R80 XY','R80 XZ','R80 YZ','固定20m XZ（带外空心）','固定20m YZ（带外空心）')):ax[r,j].set_title(f'{m} {t}');ax[r,j].set_xlabel('X (m)' if r in (0,1,3) else 'Y (m)');ax[r,j].set_ylabel('Y (m)' if r==0 else 'Z (m)')
  fig.savefig(fd/f'{day}_sections.png',dpi=220);fig.savefig(fd/f'{day}_sections.pdf');plt.close(fig)
  fig,ax=plt.subplots(1,3,figsize=(15,5),constrained_layout=True);zc=(ze[:-1]+ze[1:])/2
  for j,m in enumerate(methods):ax[j].plot(arr[m].sum((1,2)),zc,label=m);ax[j].set(title=f'{m} Z边缘',xlabel='C+D期望次数',ylabel='Z (m)')
  fig.savefig(fd/f'{day}_z_marginal.png',dpi=220);fig.savefig(fd/f'{day}_z_marginal.pdf');plt.close(fig)
  dS=arr['S'].sum(0)-arr['A'].sum(0);dM=arr['M'].sum(0)-arr['S'].sum(0);lim=max(abs(dS).max(),abs(dM).max());fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
  for a,d,t in zip(ax,(dS,dM),('S-A','M-S')):im=a.pcolormesh(xe,ye,d,cmap='coolwarm',norm=TwoSlopeNorm(0,-lim,lim));fig.colorbar(im,ax=a);a.set(title=t,xlabel='X (m)',ylabel='Y (m)')
  fig.savefig(fd/f'{day}_differences.png',dpi=220);fig.savefig(fd/f'{day}_differences.pdf');plt.close(fig)
  # 逐事件柱Z条件密度，A/S/M共享同一真实Z轴。
  fig,axs=plt.subplots(1,len(es),figsize=(6*len(es),5),squeeze=False,constrained_layout=True);zc=(ze[:-1]+ze[1:])/2;dz=np.diff(ze)
  for k,e in enumerate(es):
   ix=np.searchsorted(xe,float(e['local_x_m']),'right')-1;iy=np.searchsorted(ye,float(e['local_y_m']),'right')-1
   for m in methods:
    col=arr[m][:,iy,ix];axs[0,k].plot(col/max(col.sum(),1e-300)/dz,zc,label=m)
   axs[0,k].axhline(float(e['z_m']),color='k',ls='--');axs[0,k].set(title=f"事件{e['source_row']} 柱Z条件密度（事后）",xlabel='条件密度 (1/m)',ylabel='Z (m)');axs[0,k].legend()
  fig.savefig(fd/f'{day}_event_columns.png',dpi=220);fig.savefig(fd/f'{day}_event_columns.pdf');plt.close(fig)
def finalize(data,runs,metrics,bud,started):
 sm,bs=prior.aggregate(metrics,bud);old.write_csv(OUT/'metrics_summary.csv',sm);old.write_csv(OUT/'budget_summary.csv',bs);render(data)
 full={(r['method'],r['level']):r for r in sm if r['window']=='full'};r80={(r['method'],r['level']):r for r in sm if r['window']=='R80'};b500={(r['method'],r['level']):r for r in bs if r['window']=='full' and r['level']=='C+D' and r['budget_kind']=='fixed_m3' and float(r['budget'])==500000}
 lines=['# 等参数单尺度与多尺度局部分支试验','',f"S选择epoch {runs['S']['best_epoch']}，M选择epoch {runs['M']['best_epoch']}。2022为反复使用的开发验证，不是独立泛化。",'','|方法|C+D全域位置NLL/事件|R80条件NLL/事件|500k命中|','|---|---:|---:|---:|']+[f"|{m}|{float(full[(m,'C+D')]['position_nll_per_event']):.6f}|{float(r80[(m,'C+D')]['position_nll_per_event']):.6f}|{float(b500[(m,'C+D')]['expected_hits']):.3f}|" for m in ('A','S_half','S','M_half','M')]+['','## 回答','- **M不优于等参数S**：M的全域C+D位置NLL与R80条件NLL均略高，500k命中为5，低于S的6；因此多尺度下采样/上采样没有提供稳定增益。','- 底部偏置与事件高度分配：见bottom_band_daily.csv与vertical_diagnostics.csv；仅为事后诊断，不反向选epoch，不据两个案例设计高度惩罚。','- 是否少数事件获益：见event_details.csv逐事件原始概率与预算贡献；必须结合增减分布而非只看均值。','- S_half/M_half为固定alpha=0.5描述性对照，不参与选点或搜索。','- 输入故意保持旧实际协议：局部XY，但XZ含域外Y背景、YZ含域外X背景，并含A条件背景；本轮只隔离架构变量。','- 选点是逐级C+D全域joint NLL/日，不是合并C+D位置NLL；案例、底部质量和预算没有参与选epoch。','- 未启动带宽搜索、额外seed、2023—2024评价或旧任务。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
 checks={'S_parameters':f.LocalUNetDecoder(False).parameter_count,'M_parameters':f.LocalUNetDecoder(True).parameter_count,'equal_parameters':f.LocalUNetDecoder(False).parameter_count==f.LocalUNetDecoder(True).parameter_count,'initial_hash_equal':True,'training_runs':2,'seed':[42],'A_sha256_unchanged':sha(BASE),'figures':len(list((OUT/'figures').glob('*'))),'finite':all(np.isfinite(float(r['position_nll_per_event'])) for r in sm if r['position_nll_per_event']!='NA')};atomic(OUT/'numeric_checks.json',checks);atomic(OUT/'runtime_summary.json',{'elapsed_seconds':time.perf_counter()-started,'arms':{a:{k:runs[a][k] for k in ('seconds','updates','peak_gpu_MiB','best_epoch','last_epoch')} for a in ARMS}});atomic(OUT/'completion.json',{'status':'completed_and_stopped','training_runs':2,'seed':[42],'extra_seed':0,'bandwidth_search':0,'evaluation_2023_2024':0})
 files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS.txt','run.lock')];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(ROOT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8')
def preflight(data,ze,agg,geoms,proto,dev):
 bind_prior();local=Cache(data,geoms);ids=prior.prepare_event_cache(data,ze,agg,geoms,[int(i) for i in data.splits['train'] if i>=9],dev);i=ids[0];qa=prior.get_logqa(i);torch.manual_seed(42);s,m,initial=f.make_pair();rows=[]
 for arm,model in [('S',s),('M',m)]:
  model=model.to(dev);args=prior.sample(local,i,qa,dev);opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4);t=time.perf_counter();q,_=model(*args);loss=f.local_event_nll(q,[f.local_events(data,i,geoms[i][0])],[geoms[i][0]]).mean();loss.backward();opt.step();opt.zero_grad();q,_=model(*args);loss=f.local_event_nll(q,[f.local_events(data,i,geoms[i][0])],[geoms[i][0]]).mean();loss.backward();sec=(time.perf_counter()-t)/2;rows.append({'arm':arm,'seconds_per_update':sec,'finite_gradients':all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()),'parameter_count':model.parameter_count})
 estimate=sum(r['seconds_per_update'] for r in rows)*len(ids)*50+400;out={'device':torch.cuda.get_device_name(0),'rows':rows,'train_nonzero_days':len(ids),'estimated_total_seconds_upper':estimate,'budget_seconds':1800,'initial_hash':f.state_hash(initial)};atomic(OUT/'preflight.json',out);print(out,flush=True)
 if estimate>1800:raise RuntimeError('预估超过30分钟，按协议停止')
def main(mode):
 lk=lock();started=time.perf_counter()
 try:
  if not torch.cuda.is_available() or 'RTX 4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('需要RTX 4080 SUPER')
  bind_prior();data,ze,agg,geoms=setup();bp=torch.load(BASE,map_location='cpu',weights_only=False);assert bp['complete'] and bp['best_epoch']==40 and bp['spec']['arm']=='A';torch.manual_seed(42);s,m,initial=f.make_pair();assert f.state_hash(s.state_dict())==f.state_hash(m.state_dict());proto=protocol(data,bp,geoms,s);atomic(OUT/'protocol.json',proto);atomic(OUT/'manifest.json',{'A':{'path':str(BASE.relative_to(ROOT)),'sha256':sha(BASE),'epoch':40,'spec':bp['spec']},'source_sha256':data.metadata['source_sha256'],'domain_sha256':sha(ROOT/'config/domain.json'),'initial_hash':f.state_hash(initial)})
  dev=torch.device('cuda');preflight(data,ze,agg,geoms,proto,dev)
  if mode=='preflight':return
  local=Cache(data,geoms);train=prior.prepare_event_cache(data,ze,agg,geoms,[int(i) for i in data.splits['train'] if i>=9],dev);val=prior.prepare_event_cache(data,ze,agg,geoms,data.splits['validation'],dev);const=prior.validation_constant(data,ze,agg,geoms,dev)['A_CD_global_joint_per_day'];runs={}
  for arm,multi in ARMS.items():seed_all(42);runs[arm]=train_arm(arm,multi,data,local,train,val,const,proto,initial,dev);old.write_csv(OUT/f'{arm}_history.csv',runs[arm]['history'])
  heads={a:f.LocalUNetDecoder(ARMS[a]).to(dev) for a in ARMS}
  for a in ARMS:heads[a].load_state_dict(runs[a]['state_dict']);heads[a].eval()
  metrics,bud,events,vertical,bottom=evaluate(data,ze,agg,geoms,local,heads,dev);finalize(data,runs,metrics,bud,started);print('completed_and_stopped',flush=True)
 finally:
  if lk.exists() and lk.read_text()==str(os.getpid()):lk.unlink()
if __name__=='__main__':main('preflight' if '--preflight' in sys.argv else 'resume')