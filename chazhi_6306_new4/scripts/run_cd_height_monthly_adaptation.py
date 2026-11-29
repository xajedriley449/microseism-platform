"""2023起共享CD高度单轨迹月度因果滚动；父模型只读。"""
from __future__ import annotations
import copy,csv,hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from xy_local_gated_spatial_head import make_model
from shared_cd_height_finetune import SharedCDDecoder,event_logq,full_height_logq
from cd_height_monthly_adaptation import *
from history_preserving_xy_residual import tie_fraction_selections
from cd_height_failure_attribution import interval_mass,density_peak_distance
from run_fouryear_energy import seed_all
OUT=ROOT/'results/cd_height_monthly_adaptation_v1';CP=OUT/'checkpoints';FIG=OUT/'figures';SH=ROOT/'results/shared_cd_height_finetune_v1/checkpoints/best.pt';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt';XY=ROOT/'results/history_preserving_xy_residual_v1/checkpoints/best.pt';CACHE=ROOT/'results/xyz_joint_height_residual_v1/cache';OLD=ROOT/'results/shared_cd_height_finetune_v1/event_diagnostics.csv';ATTR=ROOT/'results/cd_height_failure_attribution_v1/event_height_attribution.csv';EV2='0fe4b33c95801febe9c1979d01b3117ebb78c097635bcc49bf857aea6df80645';EXY='aa7af4169796fe5afb59a9a008d684258bd1140d3a94f5fb6963ca92991d7190'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def save(x,p):t=Path(str(p)+'.tmp');torch.save(x,t);os.replace(t,p)
def main():
 for p in (OUT,CP,FIG):p.mkdir(parents=True,exist_ok=True)
 finalize=(OUT/'trajectory_complete.json').exists() or (CP/'after_2024-01.pt').exists();dev=torch.device('cuda')
 if not torch.cuda.is_available() or '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX 4080 SUPER required')
 if sha(V2)!=EV2 or sha(XY)!=EXY:raise RuntimeError('parent mismatch')
 t0=time.perf_counter();data=build_data();xz,yz,ze,_,_,_,agg,_=build_projections(data);dz=np.diff(ze);logdz=torch.as_tensor(np.log(dz),device=dev);proj=TrueProjectionCache(data,xz,yz,_,dev);rec=xp.build_sparse_xyz(data,ze)
 parent=make_model(data,ze,agg,dev);parent.load_state_dict(torch.load(V2,map_location=dev,weights_only=False)['state_dict']);parent.eval().requires_grad_(False);base=torch.load(SH,map_location=dev,weights_only=False);assert base['selected_epoch']==9
 fd={d['id']:d for d in torch.load(CACHE/'full_planes.pt',map_location='cpu',weights_only=False)['days']};samples=torch.load(CACHE/'event_columns.pt',map_location='cpu',weights_only=False)['samples'];all_samples=[s for s in samples if s['split'] in ('train','validation','evaluation')];evals=[s for s in all_samples if s['split']=='evaluation'];months=month_starts();protocol={'task':'cd_height_monthly_adaptation_v1','seed':42,'start_checkpoint_epoch':9,'updates':len(months),'recent_days':90,'steps_per_nonempty_month':20,'lr':1e-4,'slots_recent':16,'slots_old':16,'source_sha256':data.metadata['source_sha256'],'causal_availability_assumption':'previous-day labels available by next 00:00','no_model_selection':True};dump(OUT/'protocol.json',protocol)
 def model(state=None):
  mx=copy.deepcopy(parent.xz).to(dev);my=copy.deepcopy(parent.yz).to(dev);de=SharedCDDecoder().to(dev);q=base['state_dict'] if state is None else state;mx.load_state_dict(q['xz']);my.load_state_dict(q['yz']);de.load_state_dict(q['decoder']);return mx,my,de
 def state(mx,my,de):return {'xz':copy.deepcopy(mx.state_dict()),'yz':copy.deepcopy(my.state_dict()),'decoder':copy.deepcopy(de.state_dict())}
 def slot_loss(mx,my,de,ix,w):
  chosen=[all_samples[int(j)] for j in ix];ids=np.array(sorted(set(int(s['id']) for s in chosen)));pos={i:j for j,i in enumerate(ids)};_,xs,ys,_,_,_=xp.sequences(proj,ids);fxy=torch.stack([fd[i]['fxy'].float() for i in ids]).to(dev)
  with torch.cuda.amp.autocast(True):fx=mx(xs);fy=my(ys)
  eb=torch.tensor([pos[int(s['id'])] for s in chosen],device=dev);ey=torch.tensor([s['y'] for s in chosen],device=dev);ex=torch.tensor([s['x'] for s in chosen],device=dev);z=torch.tensor([s['z'] for s in chosen],device=dev);wt=torch.as_tensor(w,device=dev);q=event_logq(de,fxy,fx,fy,eb,ey,ex,logdz);return -(q.gather(1,z[:,None]).squeeze()*wt).sum(),len(ids)
 schedule=[];audit=[];history=[];snap={};steps=0;micro=16
 if finalize:
  if (OUT/'trajectory_complete.json').exists():
   meta=json.load(open(OUT/'trajectory_complete.json'));steps=meta['optimizer_steps'];schedule=read(OUT/'monthly_update_schedule.csv');history=read(OUT/'training_history.csv')
  else:
   # Training reached and atomically saved after_2024-01 before a reporting-only date error.
   for k,T in enumerate(months):
    key=str(T)[:7];r,o=causal_pools(all_samples,data.days,T);ck=torch.load(CP/f'after_{key}.pt',map_location='cpu',weights_only=False);ms=20 if len(r) else 0;steps=int(ck['global_step']);rng=np.random.default_rng(42+k)
    for s in range(ms):
     ix,w=sample_slots(r,o,rng);history.append({'month':key,'step':s+1,'global_step':'recovered_from_atomic_month_checkpoint','loss':'NA','unique_days':'NA'});audit.extend({'month':key,'step':s+1,'slot':j,'source_row':all_samples[int(v)]['source_row'],'pool':'recent' if j<16 else 'old'} for j,v in enumerate(ix))
    schedule.append({'month':key,'cutoff':str(T),'recent_events':len(r),'old_events':len(o),'steps':ms,'global_steps':steps,'before_sha256':sha(CP/f'before_{key}.pt'),'after_sha256':sha(CP/f'after_{key}.pt'),'prediction_start':str(T),'prediction_end_exclusive':str(months[k+1]) if k+1<len(months) else str(np.datetime64(data.days[-1])+np.timedelta64(1,'D'))})
   write(OUT/'monthly_update_schedule.csv',schedule);write(OUT/'update_sample_audit.csv',audit);write(OUT/'training_history.csv',history);dump(OUT/'trajectory_complete.json',{'optimizer_steps':steps,'months':len(months),'training_runs':1,'recovered_after_reporting_error':True})
  snap={r['month']:torch.load(CP/f"after_{r['month']}.pt",map_location=dev,weights_only=False)['state_dict'] for r in schedule};print('finalize-only protected trajectory',steps,flush=True)
 else:
  # Real-shape preflight without optimizer step.
  r,o=causal_pools(all_samples,data.days,next(T for T in months if len(causal_pools(all_samples,data.days,T)[0])));bench=[]
  for mb in (1,2,4,8,16):
   mx,my,de=model();ix,w=sample_slots(r,o,np.random.default_rng(42));ix=ix[:max(2,mb*2)];w=np.full(len(ix),1/len(ix),np.float32)
   for _ in range(3):mx.zero_grad();my.zero_grad();de.zero_grad();slot_loss(mx,my,de,ix,w)[0].backward()
   torch.cuda.synchronize();st=time.perf_counter()
   for _ in range(5):mx.zero_grad();my.zero_grad();de.zero_grad();slot_loss(mx,my,de,ix,w)[0].backward()
   torch.cuda.synchronize();bench.append({'microbatch_unique_day_cap':mb,'seconds':(time.perf_counter()-st)/5,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20})
  write(OUT/'microbatch_benchmark.csv',bench);mx,my,de=model()
  for k,T in enumerate(months):
   key=str(T)[:7];r,o=causal_pools(all_samples,data.days,T);before=sha(SH) if k==0 else schedule[-1]['after_sha256'];save({'state_dict':state(mx,my,de),'month':key},CP/f'before_{key}.pt');rng=np.random.default_rng(42+k);month_steps=0
   if len(r):
    opt=torch.optim.Adam(list(mx.parameters())+list(my.parameters())+list(de.parameters()),lr=1e-4);scaler=torch.cuda.amp.GradScaler(True)
    for s in range(20):
     ix,w=sample_slots(r,o,rng);opt.zero_grad(set_to_none=True);loss,nd=slot_loss(mx,my,de,ix,w);scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(list(mx.parameters())+list(my.parameters())+list(de.parameters()),5);scaler.step(opt);scaler.update();steps+=1;month_steps+=1;history.append({'month':key,'step':s+1,'global_step':steps,'loss':float(loss.detach()),'unique_days':nd});audit.extend({'month':key,'step':s+1,'slot':j,'source_row':all_samples[int(v)]['source_row'],'pool':'recent' if j<16 else 'old'} for j,v in enumerate(ix))
   st=state(mx,my,de);save({'state_dict':st,'month':key,'global_step':steps},CP/f'after_{key}.pt');snap[key]=st;after=sha(CP/f'after_{key}.pt');schedule.append({'month':key,'cutoff':str(T),'recent_events':len(r),'old_events':len(o),'steps':month_steps,'global_steps':steps,'before_sha256':before,'after_sha256':after,'prediction_start':str(T),'prediction_end_exclusive':str(months[k+1]) if k+1<len(months) else str(data.days[-1]+np.timedelta64(1,'D'))})
   print('month',key,'pools',len(r),len(o),'steps',month_steps,flush=True)
  write(OUT/'monthly_update_schedule.csv',schedule);write(OUT/'update_sample_audit.csv',audit);write(OUT/'training_history.csv',history);dump(OUT/'trajectory_complete.json',{'optimizer_steps':steps,'months':len(months),'training_runs':1})
 # Unified evaluation: adapted and frozen recomputed; B0 accepted common-field values.
 frozen_state=base['state_dict'];old={(r['split'],r['source_row']):r for r in read(OLD) if r['model']=='B0'};truez={r['source_row']:float(r['true_z']) for r in read(ATTR) if r['split']=='evaluation' and r['reference']=='H0'};rows=[];vol=dz[:,None,None]*data.areas[None];byid={}
 for s in evals:byid.setdefault(int(s['id']),[]).append(s)
 for name,states in [('F',None),('A',snap)]:
  current=None;models=None
  for i,ss in sorted(byid.items()):
   key=str(data.days[i])[:7];qstate=frozen_state if name=='F' else states[key]
   if key!=current or name=='F' and models is None:models=model(qstate);current=key
   mx,my,de=models;_,xs,ys,_,_,_=xp.sequences(proj,[i]);fxy=fd[i]['fxy'].float().to(dev);mu=fd[i]['mu'].numpy();pxy=fd[i]['pxy'].numpy();pcd=(mu[2]*pxy[0]+mu[3]*pxy[1])/(mu[2]+mu[3])
   with torch.no_grad(),torch.cuda.amp.autocast(True):fx=mx(xs)[0];fy=my(ys)[0]
   q=np.stack([full_height_logq(de,fxy,fx,fy,logdz,y).exp().detach().cpu().numpy() for y in range(data.areas.shape[0])],1);p=q*pcd[None];p/=p.sum();sel=tie_fraction_selections(p,vol,(5e5/vol.sum(),))
   for s in ss:
    z,y,x=s['z'],s['y'],s['x'];tz=truez[str(s['source_row'])];cond=q[:,y,x];pk=density_peak_distance(cond,ze,tz);rows.append({'date':str(data.days[i]),'source_row':s['source_row'],'level':s['level'],'model':name,'height_nll':-math.log(max(cond[z],1e-300)),'xyz_nll':-math.log(max(p[z,y,x],1e-300)),'mass10':interval_mass(cond,ze,tz,10),'peak_abs_error':pk['absolute_error'],'over50':pk['absolute_error']>50,'over100':pk['absolute_error']>100,'hit_500k':float(sel[5e5/vol.sum()][z,y,x])})
 for s in evals:
  r=old['evaluation',str(s['source_row'])];rows.append({'date':r['date'],'source_row':s['source_row'],'level':s['level'],'model':'B0','height_nll':r['height_nll'],'xyz_nll':r['xyz_nll'],'mass10':r['mass10'],'peak_abs_error':r['peak_abs_error'],'over50':r['over50'],'over100':r['over100'],'hit_500k':r['hit_500k']})
 write(OUT/'event_diagnostics.csv',rows);summ=[]
 for lev in ('C','D','C+D'):
  for name in ('A','F','B0'):
   z=[r for r in rows if r['model']==name and (lev=='C+D' or r['level']==lev)];summ.append({'level':lev,'model':name,'events':len(z),'height_nll':np.mean([float(r['height_nll']) for r in z]),'xyz_nll':np.mean([float(r['xyz_nll']) for r in z]),'coverage_500k':np.mean([float(r['hit_500k']) for r in z]),'peak_over50':sum(str(r['over50']).lower()=='true' for r in z),'peak_over100':sum(str(r['over100']).lower()=='true' for r in z)})
 write(OUT/'metrics_overall.csv',summ);monthly=[]
 for m in sorted(set(r['date'][:7] for r in rows)):
  for name in ('A','F','B0'):
   z=[r for r in rows if r['model']==name and r['date'].startswith(m)];monthly.append({'month':m,'model':name,'events':len(z),'height_nll':np.mean([float(r['height_nll']) for r in z]) if z else 'NA','coverage_500k':np.mean([float(r['hit_500k']) for r in z]) if z else 'NA','peak_over50':sum(str(r['over50']).lower()=='true' for r in z)})
 write(OUT/'metrics_monthly.csv',monthly);write(OUT/'metrics_by_level.csv',summ);interval=[]
 for b in ('F','B0'):
  for metric in ('height_nll','hit_500k'):
   p,l,h,n=paired_month_bootstrap(rows,'A',b,metric);interval.append({'contrast':f'A-{b}','metric':metric,'point':p,'low':l,'high':h,'valid_bootstrap':n})
 write(OUT/'paired_intervals.csv',interval)
 lk={(r['model'],r['level']):r for r in summ};fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for name in ('A','F','B0'):
  z=[r for r in monthly if r['model']==name and r['events']];ax[0].plot([r['month'] for r in z],[r['height_nll'] for r in z],marker='o',label=name);ax[1].plot([r['month'] for r in z],[r['coverage_500k'] for r in z],marker='o',label=name)
 for a in ax:a.tick_params(axis='x',rotation=60);a.legend();ax[0].set_ylabel('height NLL');ax[1].set_ylabel('500k m³ coverage');fig.savefig(FIG/'monthly_metrics.png',dpi=180);fig.savefig(FIG/'monthly_metrics.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'monthly_metrics','png':'figures/monthly_metrics.png','pdf':'figures/monthly_metrics.pdf'}])
 A,F,B=lk['A','C+D'],lk['F','C+D'],lk['B0','C+D'];checks={'status':'completed_and_stopped','training_runs':1,'finalize_training_runs':0 if finalize else None,'planned_updates':13,'executed_updates':sum(int(r['steps'])>0 for r in schedule),'optimizer_steps':steps,'event_rows':len(rows),'parent_shared_unchanged':torch.load(SH,map_location='cpu',weights_only=False)['selected_epoch']==9,'promotion_recommended':False};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'runtime.json',{'gpu':torch.cuda.get_device_name(0),'total_seconds':time.perf_counter()-t0});dump(OUT/'cache_manifest.json',{'parent_days_reused':len(fd),'full_calendar_index_days':len(data.days),'no_parent_cache_rescan':True})
 lines=['# 非平稳高度滚动适应：2023起按月更新的单轨迹GPU对照','',f"状态：`completed_and_stopped`。从共享高度epoch9起点执行{checks['executed_updates']}/13个月更新、{steps} optimizer steps；不替换主模型。",'', '## 全期evaluation',f"- 条件高度NLL A/F/B0：{A['height_nll']:.4f}/{F['height_nll']:.4f}/{B['height_nll']:.4f}。",f"- 500k m³覆盖 A/F/B0：{A['coverage_500k']:.3f}/{F['coverage_500k']:.3f}/{B['coverage_500k']:.3f}。",f"- >50m错高 A/F/B0：{A['peak_over50']}/{F['peak_over50']}/{B['peak_over50']}；>100m：{A['peak_over100']}/{F['peak_over100']}/{B['peak_over100']}。",'', '## 解释边界','- 这是前一日标签次日00:00可用假设下的回顾性因果时间回放，不是实际前瞻或已验证报告延迟。','- A与F隔离月更新机制；与B0比较是实用参照。XY和mu冻结，不能修复水平漏点或发生预测。没有超参搜索、回退或主模型替换。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False),flush=True)
if __name__=='__main__':main()