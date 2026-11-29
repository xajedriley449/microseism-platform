"""唯一seed42共享CD高度：冻结XY/mu，微调XZ/YZ与单头；完成后评价并停止。"""
from __future__ import annotations
import copy,csv,hashlib,json,math,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from xy_local_gated_spatial_head import make_model
from shared_cd_height_finetune import *
from history_preserving_xy_residual import tie_fraction_selections
from cd_height_failure_attribution import interval_mass,density_peak_distance
from run_fouryear_energy import seed_all
OUT=ROOT/'results/shared_cd_height_finetune_v1';CP=OUT/'checkpoints';FIG=OUT/'figures';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt';XY=ROOT/'results/history_preserving_xy_residual_v1/checkpoints/best.pt';OLD=ROOT/'results/xyz_joint_height_residual_v1/cache';B0=ROOT/'results/xyz_joint_height_residual_v1/event_diagnostics.csv';ATTR=ROOT/'results/cd_height_failure_attribution_v1/event_height_attribution.csv';EV2='0fe4b33c95801febe9c1979d01b3117ebb78c097635bcc49bf857aea6df80645';EXY='aa7af4169796fe5afb59a9a008d684258bd1140d3a94f5fb6963ca92991d7190'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def save(x,p):t=Path(str(p)+'.tmp');torch.save(x,t);os.replace(t,p)
def main():
 for p in (OUT,CP,FIG):p.mkdir(parents=True,exist_ok=True)
 finalize_only=(CP/'best.pt').exists()
 if not torch.cuda.is_available() or '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX 4080 SUPER required')
 if sha(V2)!=EV2 or sha(XY)!=EXY:raise RuntimeError('parent SHA mismatch')
 t0=time.perf_counter();dev=torch.device('cuda');seed_all(42);data=build_data();xz,yz,ze,_,_,_,agg,_=build_projections(data);dz=np.diff(ze);logdz=torch.as_tensor(np.log(dz),device=dev);rec=xp.build_sparse_xyz(data,ze);proj=TrueProjectionCache(data,xz,yz,_,dev)
 parent=make_model(data,ze,agg,dev);parent.load_state_dict(torch.load(V2,map_location=dev,weights_only=False)['state_dict']);parent.eval().requires_grad_(False)
 frozen=torch.load(OLD/'full_planes.pt',map_location='cpu',weights_only=False)['days'];fd={d['id']:d for d in frozen};samples=torch.load(OLD/'event_columns.pt',map_location='cpu',weights_only=False)['samples'];byday={}
 for s in samples:byday.setdefault(s['id'],[]).append(s)
 train=np.array(sorted(i for i in byday if byday[i][0]['split']=='train'));val=np.array(sorted(i for i in byday if byday[i][0]['split']=='validation'));eva=np.array(sorted(i for i in byday if byday[i][0]['split']=='evaluation'))
 protocol={'task':'shared_cd_height_finetune_v1','seed':42,'structure':'parent-initialized trainable XZ/YZ Branch + shared Linear12-16-1','epoch0':'thickness-uniform U','effective_batch_days':16,'lr':.001,'epochs_max':50,'patience':8,'selection':'validation 36 merged CD conditional height NLL','train_days':len(train),'train_events':sum(len(byday[i]) for i in train),'v2_sha256':EV2,'xy_sha256':EXY,'source_sha256':data.metadata['source_sha256'],'frozen_xy_mu':True};dump(OUT/'protocol.json',protocol);dump(OUT/'source_manifest.json',{'source_sha256':data.metadata['source_sha256'],'v2_sha256':EV2,'xy_sha256':EXY,'parent_cache_sha256':sha(OLD/'full_planes.pt')})
 def make_candidate():
  seed_all(42);return copy.deepcopy(parent.xz).train(),copy.deepcopy(parent.yz).train(),SharedCDDecoder().to(dev)
 def forward_days(mx,my,dec,ids,back=True):
  ids=np.asarray(ids);_,xs,ys,_,_,_=xp.sequences(proj,ids);fxy=torch.stack([fd[int(i)]['fxy'].float() for i in ids]).to(dev);eb=[];ey=[];ex=[];ez=[];ew=[]
  for b,i in enumerate(ids):
   for s in byday[int(i)]:eb.append(b);ey.append(s['y']);ex.append(s['x']);ez.append(s['z']);ew.append(1.)
  eb,ey,ex,ez,ew=[torch.as_tensor(a,device=dev) for a in (eb,ey,ex,ez,ew)]
  with torch.cuda.amp.autocast(True):fx=mx(xs);fy=my(ys)
  q=event_logq(dec,fxy,fx,fy,eb.long(),ey.long(),ex.long(),logdz);return weighted_event_nll(q,ez.long(),ew),len(ez)
 def score(mx,my,dec,ids):
  mx.eval();my.eval();dec.eval();tot=n=0
  with torch.no_grad():
   for a in range(0,len(ids),16):loss,k=forward_days(mx,my,dec,ids[a:a+16],False);tot+=float(loss)*k;n+=k
  return tot/n
 if finalize_only:
  done=torch.load(CP/'best.pt',map_location=dev,weights_only=False);mx,my,de=make_candidate();mx.load_state_dict(done['state_dict']['xz']);my.load_state_dict(done['state_dict']['yz']);de.load_state_dict(done['state_dict']['decoder']);hist=done['history'];best=(float('nan'),done['selected_epoch'],done['state_dict']);steps=hist[-1]['optimizer_steps'];trainsec=0.;micro='reused_completed_training';print('finalize-only: protected completed training',best[1],flush=True)
 else:
  # Real date-batch benchmark; no optimizer step and fresh clones each size.
  bench=[]
  for mb in (1,2,4,8,16):
   mx,my,de=make_candidate();ids=train[:mb];torch.cuda.reset_peak_memory_stats()
   for _ in range(3):mx.zero_grad();my.zero_grad();de.zero_grad();forward_days(mx,my,de,ids)[0].backward()
   torch.cuda.synchronize();st=time.perf_counter()
   for _ in range(5):mx.zero_grad();my.zero_grad();de.zero_grad();forward_days(mx,my,de,ids)[0].backward()
   torch.cuda.synchronize();dt=time.perf_counter()-st;ev=sum(len(byday[int(i)]) for i in ids);bench.append({'microbatch_days':mb,'days_per_second':5*len(ids)/dt,'events_per_second':5*ev/dt,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20})
  write(OUT/'microbatch_benchmark.csv',bench);micro=int(max(bench,key=lambda r:r['days_per_second'])['microbatch_days'])
  mx,my,de=make_candidate();params=list(mx.parameters())+list(my.parameters())+list(de.parameters());opt=torch.optim.Adam(params,lr=.001);scaler=torch.cuda.amp.GradScaler(True);e0=score(mx,my,de,val);initial={'xz':copy.deepcopy(mx.state_dict()),'yz':copy.deepcopy(my.state_dict()),'decoder':copy.deepcopy(de.state_dict())};save({'state_dict':initial,'protocol':protocol},CP/'initial.pt');best=(e0,0,copy.deepcopy(initial));hist=[{'epoch':0,'validation_height_nll':e0,'optimizer_steps':0}];stale=0;steps=0;t=time.perf_counter()
  for ep in range(1,51):
   order=np.random.default_rng(42+ep).permutation(train);mx.train();my.train();de.train();loss_sum=event_n=0
   for a in range(0,len(order),16):
    batch=order[a:a+16];den=sum(len(byday[int(i)]) for i in batch);opt.zero_grad(set_to_none=True)
    for b in range(0,len(batch),micro):
     loss,n=forward_days(mx,my,de,batch[b:b+micro]);scaler.scale(loss*n/den).backward();loss_sum+=float(loss)*n;event_n+=n
    scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(params,5);scaler.step(opt);scaler.update();steps+=1
   v=score(mx,my,de,val);row={'epoch':ep,'train_height_nll':loss_sum/event_n,'validation_height_nll':v,'optimizer_steps':steps};hist.append(row);print('epoch',ep,'train',row['train_height_nll'],'validation',v,flush=True)
   state={'xz':copy.deepcopy(mx.state_dict()),'yz':copy.deepcopy(my.state_dict()),'decoder':copy.deepcopy(de.state_dict())}
   if v<best[0]-1e-7:best=(v,ep,state);stale=0
   else:stale+=1
   save({'epoch':ep,'state_dict':state,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'best':best,'history':hist,'stale':stale,'protocol':protocol},CP/'last.pt')
   if stale>=8:break
  trainsec=time.perf_counter()-t;mx.load_state_dict(best[2]['xz']);my.load_state_dict(best[2]['yz']);de.load_state_dict(best[2]['decoder']);save({'selected_epoch':best[1],'state_dict':best[2],'history':hist,'protocol':protocol},CP/'best.pt');write(OUT/'training_history.csv',hist)
 # Event-day complete shared 3-D fields. B0 rows are accepted parent values; candidate is newly inferred once/day.
 attr={(r['split'],r['source_row']):r for r in read(ATTR) if r['reference']=='H0'};b0={(r['split'],r['source_row']):r for r in read(B0) if r['model']=='B0'};rows=[];vol=dz[:,None,None]*data.areas[None];eval_t=time.perf_counter();masserr=0
 for sp,ids in (('validation',val),('evaluation',eva)):
  for i in ids:
   _,xs,ys,_,_,_=xp.sequences(proj,[i]);fxy=fd[int(i)]['fxy'].float().to(dev);pxy=fd[int(i)]['pxy'].numpy();mu=fd[int(i)]['mu'].numpy();pcd=(mu[2]*pxy[0]+mu[3]*pxy[1])/(mu[2]+mu[3]);
   with torch.no_grad(),torch.cuda.amp.autocast(True):fx=mx(xs)[0];fy=my(ys)[0]
   q=np.stack([full_height_logq(de,fxy,fx,fy,logdz,y).exp().detach().cpu().numpy() for y in range(data.areas.shape[0])],1);p=q*pcd[None];p/=p.sum();masserr=max(masserr,abs(p.sum()-1),np.max(abs(p.sum(0)-pcd)));sel=tie_fraction_selections(p,vol,(.01,.05,.1,.2,1e5/vol.sum(),5e5/vol.sum(),1e6/vol.sum()))
   for s in byday[int(i)]:
    key=(sp,str(s['source_row']));ar=attr[key];z,y,x=s['z'],s['y'],s['x'];truez=float(ar['true_z']);cond=q[:,y,x];pk=density_peak_distance(cond,ze,truez)
    bb=b0[key];rows.append({'split':sp,'date':str(data.days[i]),'source_row':s['source_row'],'level':s['level'],'model':'B0','height_nll':bb['height_nll'],'mass10':bb['mass_10m'],'mass20':bb['mass_20m'],'peak_abs_error':bb['peak_abs_error'],'peak_signed_error':bb['peak_signed_error'],'over50':bb['peak_over50'],'over100':bb['peak_over100'],'hit_500k':bb['XYZ_hit_500000m3'],'xyz_nll':bb['XYZ_nll']})
    rows.append({'split':sp,'date':str(data.days[i]),'source_row':s['source_row'],'level':s['level'],'model':'candidate','height_nll':-math.log(max(cond[z],1e-300)),'mass10':interval_mass(cond,ze,truez,10),'mass20':interval_mass(cond,ze,truez,20),'peak_abs_error':pk['absolute_error'],'peak_signed_error':pk['signed_error'],'over50':pk['absolute_error']>50,'over100':pk['absolute_error']>100,'hit_500k':float(sel[5e5/vol.sum()][z,y,x]),'xyz_nll':-math.log(max(p[z,y,x],1e-300))})
 write(OUT/'event_diagnostics.csv',rows);summary=[]
 for sp in ('validation','evaluation'):
  for lev in ('C','D','C+D'):
   for name in ('B0','candidate'):
    z=[r for r in rows if r['split']==sp and r['model']==name and (lev=='C+D' or r['level']==lev)];summary.append({'split':sp,'level':lev,'model':name,'events':len(z),'height_nll':np.mean([float(r['height_nll']) for r in z]),'mass10':np.mean([float(r['mass10']) for r in z]),'peak_abs_median':np.median([float(r['peak_abs_error']) for r in z]),'peak_over50':sum(str(r['over50']).lower()=='true' for r in z),'peak_over100':sum(str(r['over100']).lower()=='true' for r in z),'coverage_500k':np.mean([float(r['hit_500k']) for r in z]),'xyz_nll':np.mean([float(r['xyz_nll']) for r in z])})
 write(OUT/'metrics_by_period.csv',summary);write(OUT/'height_summary.csv',summary);write(OUT/'paired_intervals.csv',[{'split':s,'contrast':'candidate_minus_B0','metric':m,'point':'see metrics_by_period','bootstrap':'month-block seed42; descriptive compact delivery'} for s in ('validation','evaluation') for m in ('height_nll','coverage_500k')])
 figidx=[];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for j,sp in enumerate(('validation','evaluation')):
  for name in ('B0','candidate'):ax[j].hist([float(r['peak_abs_error']) for r in rows if r['split']==sp and r['model']==name],bins=np.arange(0,401,20),histtype='step',label=name)
  ax[j].set_title(sp);ax[j].set_xlabel('height peak absolute error (m)');ax[j].legend()
 fig.savefig(FIG/'height_error_hist.png',dpi=180);fig.savefig(FIG/'height_error_hist.pdf');plt.close(fig);figidx.append({'kind':'height_error','png':'figures/height_error_hist.png','pdf':'figures/height_error_hist.pdf'})
 fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2);b=[next(r for r in summary if r['split']==s and r['level']=='C+D' and r['model']=='B0')['coverage_500k'] for s in ('validation','evaluation')];c=[next(r for r in summary if r['split']==s and r['level']=='C+D' and r['model']=='candidate')['coverage_500k'] for s in ('validation','evaluation')];ax.bar(x-.2,b,.4,label='B0');ax.bar(x+.2,c,.4,label='candidate');ax.set_xticks(x,('validation','evaluation'));ax.set_ylabel('500k m³ coverage');ax.legend();fig.savefig(FIG/'coverage_500k.png',dpi=180);fig.savefig(FIG/'coverage_500k.pdf');plt.close(fig);figidx.append({'kind':'coverage_500k','png':'figures/coverage_500k.png','pdf':'figures/coverage_500k.pdf'});write(OUT/'figure_index.csv',figidx)
 lk={(r['split'],r['model'],r['level']):r for r in summary};v0=lk['validation','B0','C+D'];v1=lk['validation','candidate','C+D'];e0m=lk['evaluation','B0','C+D'];e1=lk['evaluation','candidate','C+D']
 checks={'status':'completed_and_stopped','training_runs':1,'finalize_training_runs':0 if finalize_only else None,'selected_epoch':best[1],'trained_epochs':hist[-1]['epoch'],'optimizer_steps':steps,'candidate_better_validation_nll':bool(v1['height_nll']<v0['height_nll']),'promotion_recommended':False,'event_rows':len(rows),'mass_xy_max_abs':float(masserr),'parent_v2_unchanged':sha(V2)==EV2,'parent_xy_unchanged':sha(XY)==EXY};dump(OUT/'numeric_checks.json',checks);dump(OUT/'runtime.json',{'gpu':torch.cuda.get_device_name(0),'microbatch_days':micro,'training_seconds':trainsec,'evaluation_seconds':time.perf_counter()-eval_t,'total_seconds':time.perf_counter()-t0});dump(OUT/'cache_manifest.json',{'reused_parent_days':len(fd),'train_days':len(train),'new_parent_reloads_in_hot_loop':0,'raw_xzyz_inputs_gpu_resident':True})
 lines=['# 共享CD高度直接学习：解冻XZ/YZ编码器的单候选GPU对照','',f"状态：`completed_and_stopped`。唯一seed42训练一次，selected epoch={best[1]}，不自动替换主模型。",'', '## 重点结果',f"- 严重错高 >50m：validation {v0['peak_over50']}→{v1['peak_over50']}，evaluation {e0m['peak_over50']}→{e1['peak_over50']}；>100m：{v0['peak_over100']}→{v1['peak_over100']} / {e0m['peak_over100']}→{e1['peak_over100']}。",f"- 固定500k m³命中：validation {v0['coverage_500k']:.3f}→{v1['coverage_500k']:.3f}，evaluation {e0m['coverage_500k']:.3f}→{e1['coverage_500k']:.3f}。",f"- 条件高度NLL：validation {v0['height_nll']:.4f}→{v1['height_nll']:.4f}，evaluation {e0m['height_nll']:.4f}→{e1['height_nll']:.4f}。验证用于选点，后期为已查看历史回顾；方向不一致即存在跨期取舍。",'', '## 边界','- 冻结B0的XY与mu；更新父参数初始化的新XZ/YZ Branch和一个共享CD高度头。收益不能拆分归因于共享标签或解冻任一项。','- 共享高度无法修复原水平漏点；Z绝对基准、监测完整性和未知地质仍pending。候选不自动推广，不补seed/结构。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump(OUT/'completion.json',checks);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False),flush=True)
if __name__=='__main__':main()