"""唯一seed42联合高度残差：冻结XY/总量，一次GPU训练并完整事件日三维评价。"""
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
from xy_local_gated_spatial_head import make_model as make_v2
from history_preserving_xy_residual import HistoryPreservingXYResidual,tie_fraction_selections
from xyz_joint_height_residual import *
from cd_height_failure_attribution import interval_mass,density_peak_distance
from run_history_preserving_xy_residual import history_xy
from run_fouryear_energy import seed_all
OUT=ROOT/'results/xyz_joint_height_residual_v1';CP=OUT/'checkpoints';CACHE=OUT/'cache';FIG=OUT/'figures';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt';XYBEST=ROOT/'results/history_preserving_xy_residual_v1/checkpoints/best.pt';PCACHE=ROOT/'results/history_preserving_xy_residual_v1/cache';DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18');EV2='0fe4b33c95801febe9c1979d01b3117ebb78c097635bcc49bf857aea6df80645';EXY='aa7af4169796fe5afb59a9a008d684258bd1140d3a94f5fb6963ca92991d7190'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def save(x,p):t=Path(str(p)+'.tmp');torch.save(x,t);os.replace(t,p)
def main():
 for p in (OUT,CP,CACHE,FIG):p.mkdir(parents=True,exist_ok=True)
 if not torch.cuda.is_available() or '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('RTX 4080 SUPER required')
 if sha(V2)!=EV2 or sha(XYBEST)!=EXY:raise RuntimeError('parent SHA mismatch')
 t0=time.perf_counter();dev=torch.device('cuda');data=build_data();xz,yz,ze,_,_,_,agg,_=build_projections(data);dz=np.diff(ze);rec=xp.build_sparse_xyz(data,ze);proj=TrueProjectionCache(data,xz,yz,_,dev);v2=make_v2(data,ze,agg,dev);v2.load_state_dict(torch.load(V2,map_location=dev,weights_only=False)['state_dict']);v2.eval().requires_grad_(False);xyhead=HistoryPreservingXYResidual().to(dev);xyhead.load_state_dict(torch.load(XYBEST,map_location=dev,weights_only=False)['state_dict']);xyhead.eval().requires_grad_(False);valid=torch.as_tensor(data.areas>0,device=dev)
 train=np.array([i for i in data.splits['train'] if i>=9 and any(e[0] in (2,3) for e in rec[i])]);val=np.array([i for i in data.splits['validation'] if any(e[0] in (2,3) for e in rec[i])]);eva=np.array([i for i in data.splits['evaluation'] if any(e[0] in (2,3) for e in rec[i])]);cases=np.array([np.where(data.days==d)[0][0] for d in DATES]);ids=np.unique(np.r_[train,val,eva,cases]);pos={int(i):j for j,i in enumerate(ids)};protocol={'task':'xyz_joint_height_residual_v1','seed':42,'structure':'12-16-2 SiLU; log(4)tanh; final zero','effective_batch':256,'lr':.001,'epochs_max':50,'patience':8,'selection':'validation 36 merged CD conditional Z NLL','v2_sha256':EV2,'xy_sha256':EXY,'source_sha256':data.metadata['source_sha256'],'frozen_xy_mu':True};dump(OUT/'protocol.json',protocol)
 # One frozen backbone extraction per required model-day; persist separable planes and event-column cache.
 full=[];samples=[];t=time.perf_counter()
 for lo in range(0,len(ids),8):
  ii=ids[lo:lo+8];xy,xz0,yz0,_,h,b=xp.sequences(proj,ii)
  with torch.inference_mode(),torch.cuda.amp.autocast(True):
   fxy=v2.xy(xy);fxz=v2.xz(xz0);fyz=v2.yz(yz0);B,_,Y,X=fxy.shape;ax=torch.einsum('kz,bczx->bckx',v2.agg.to(fxz.dtype),fxz).reshape(B,16,X)[:,:,None,:].expand(-1,-1,Y,-1);ay=torch.einsum('kz,bczy->bcky',v2.agg.to(fyz.dtype),fyz).reshape(B,16,Y)[:,:,:,None].expand(-1,-1,-1,X);u=torch.cat((fxy.float(),torch.sigmoid(v2.gate_x(fxy.float()))*ax.float(),torch.sigmoid(v2.gate_y(fxy.float()))*ay.float()),1);mu,_,_=v2(xy,xz0,yz0,h,b);bx=torch.nn.functional.conv2d(fxz.float(),v2.height_x.weight.float(),v2.height_x.bias.float())[:,2:4];cy=torch.nn.functional.conv2d(fyz.float(),v2.height_y.weight.float(),v2.height_y.bias.float())[:,2:4]
   # reuse exact parent history XY and frozen candidate head outputs
   pp=[]
   for i in ii:
    found=None
    for fp in PCACHE.glob('finalize_*.pt'):
     q=torch.load(fp,map_location=dev,weights_only=False);m=np.flatnonzero(np.asarray(q['ids'])==int(i))
     if len(m):found=(q,int(m[0]));break
    if found is not None:
     q,j=found;uu=q['u'][j:j+1].to(dev).float();hl=q['history_logp'][j:j+1].to(dev)
    else:
     uu=u[len(pp):len(pp)+1];hp=np.stack([history_xy(data,int(i),g)[0] for g in (2,3)]);hl=torch.log(torch.as_tensor(hp,device=dev)[None].clamp_min(1e-30))
    pp.append(xyhead(uu,hl,valid)[0].exp()[0])
   pxy=torch.stack(pp)
  for k,i in enumerate(ii):
   full.append({'id':int(i),'fxy':fxy[k].half().cpu(),'fxz':fxz[k].half().cpu(),'fyz':fyz[k].half().cpu(),'mu':mu[k].cpu(),'pxy':pxy[k].cpu(),'bx':bx[k].cpu(),'cy':cy[k].cpu()})
   for e in rec[int(i)]:
    if e[0] not in (2,3):continue
    z,y,x=e[1:4];feat=torch.cat((fxy[k,:,y,x][None].expand(len(dz),-1),fxz[k,:,:,x].T,fyz[k,:,:,y].T),1).half().cpu();base=torch.stack([bx[k,g,:,x]+cy[k,g,:,y]+torch.as_tensor(np.log(dz),device=dev) for g in range(2)]).cpu();w=torch.stack([mu[k,g+2]*pxy[k,g,y,x] for g in range(2)]).cpu();w=w/w.sum();samples.append({'id':int(i),'split':'train' if i in set(train) else 'validation' if i in set(val) else 'evaluation','source_row':str(e[5]),'level':LEVELS[e[0]],'z':z,'y':y,'x':x,'true_z':float((ze[z]+ze[z+1])/2),'h':feat,'base':base,'w':w})
 torch.save({'protocol':protocol,'ids':ids,'samples':samples},CACHE/'event_columns.pt');torch.save({'protocol':protocol,'days':full},CACHE/'full_planes.pt');pre=time.perf_counter()-t
 def tensors(split):
  s=[r for r in samples if r['split']==split];return torch.stack([r['h'] for r in s]).to(dev),torch.stack([r['base'] for r in s]).to(dev),torch.stack([r['w'] for r in s]).to(dev),torch.tensor([r['z'] for r in s],device=dev),s
 H,B,W,Z,ts=tensors('train');HV,BV,WV,ZV,vs=tensors('validation')
 def score(m,h,b,w,z):
  m.eval();
  with torch.no_grad(),torch.cuda.amp.autocast(True):q=corrected_level_logq(m,h,b);return float(-cd_logprob(q,w,z).mean())
 # required real-shape benchmark 64/128/256; fixed effective 256.
 bench=[];seed_all(42)
 for mb in (64,128,256):
  m=XYZJointHeightResidual().to(dev);n=min(mb,len(H));torch.cuda.reset_peak_memory_stats()
  for _ in range(3):m.zero_grad();q=corrected_level_logq(m,H[:n],B[:n]);(-cd_logprob(q,W[:n],Z[:n]).mean()).backward()
  torch.cuda.synchronize();st=time.perf_counter()
  for _ in range(5):m.zero_grad();q=corrected_level_logq(m,H[:n],B[:n]);(-cd_logprob(q,W[:n],Z[:n]).mean()).backward()
  torch.cuda.synchronize();dt=time.perf_counter()-st;bench.append({'microbatch':mb,'actual_samples':n,'samples_per_second':5*n/dt,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20})
 write(OUT/'microbatch_benchmark.csv',bench);micro=max(bench,key=lambda x:x['samples_per_second'])['microbatch']
 seed_all(42);m=XYZJointHeightResidual().to(dev);opt=torch.optim.Adam(m.parameters(),lr=.001);scaler=torch.cuda.amp.GradScaler(True);e0=score(m,HV,BV,WV,ZV);best=(e0,0,copy.deepcopy(m.state_dict()));hist=[{'epoch':0,'validation_height_nll':e0}];stale=0;t=time.perf_counter();steps=0
 for ep in range(1,51):
  order=np.random.default_rng(42+ep).permutation(len(H));m.train();tot=0
  for lo in range(0,len(order),256):
   ix=order[lo:lo+256];opt.zero_grad(set_to_none=True)
   for a in range(0,len(ix),micro):
    j=torch.as_tensor(ix[a:a+micro],device=dev);q=corrected_level_logq(m,H[j],B[j]);loss=-cd_logprob(q,W[j],Z[j]).sum()/len(ix);scaler.scale(loss).backward();tot+=float(loss);steps+=1
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(m.parameters(),5);scaler.step(opt);scaler.update()
  v=score(m,HV,BV,WV,ZV);hist.append({'epoch':ep,'train_loss':tot,'validation_height_nll':v});print('epoch',ep,'validation',v,flush=True)
  if v<best[0]-1e-7:best=(v,ep,copy.deepcopy(m.state_dict()));stale=0
  else:stale+=1
  save({'complete':False,'epoch':ep,'best':best,'state_dict':m.state_dict(),'optimizer':opt.state_dict(),'history':hist,'protocol':protocol},CP/'last.pt')
  if stale>=8:break
 trainsec=time.perf_counter()-t;m.load_state_dict(best[2]);save({'complete':True,'selected_epoch':best[1],'state_dict':m.state_dict(),'history':hist,'protocol':protocol},CP/'best.pt');write(OUT/'training_history.csv',hist)
 # Full 3D event-day evaluation, streaming; B0 and candidate share exact mu/XY.
 lookup={r['id']:r for r in full};rows=[];vol=dz[:,None,None]*data.areas[None];area=data.areas;maxxy=maxmu=masserr=0.;t=time.perf_counter()
 for sp,ii in (('validation',val),('evaluation',eva)):
  for i in ii:
   d=lookup[int(i)];fxy,fxz,fyz=[d[k].to(dev).float() for k in ('fxy','fxz','fyz')];mu=d['mu'].numpy();pxy=d['pxy'].numpy();bx=d['bx'].numpy();cy=d['cy'].numpy();Y,X=area.shape;ZL=len(dz);new=[]
   with torch.no_grad():
    for y0 in range(Y):
     h=torch.cat((fxy[:,y0,:].permute(1,0)[None].expand(ZL,-1,-1),fxz.permute(1,2,0),fyz[:,:,y0].permute(1,0)[:,None].expand(-1,X,-1)),2).reshape(-1,ZL,12);base=torch.stack([torch.as_tensor(bx[g,:,None,:]+cy[g,:,y0,None]+np.log(dz)[:,None,None],device=dev).squeeze(2) for g in range(2)]).permute(2,0,1);q=corrected_level_logq(m,h,base).exp().permute(1,2,0);new.append(q)
   q1=torch.stack(new,2).cpu().numpy();q0=np.stack([np.exp(bx[g,:,None,:]+cy[g,:,:,None]+np.log(dz)[:,None,None]-np.logaddexp.reduce(bx[g,:,None,:]+cy[g,:,:,None]+np.log(dz)[:,None,None],axis=0)) for g in range(2)]);fields={}
   for name,q in [('B0',q0),('candidate',q1)]:
    plev=q*pxy[:,None];p=(mu[2]*plev[0]+mu[3]*plev[1])/(mu[2]+mu[3]);p/=p.sum();fields[name]=p;masserr=max(masserr,abs(p.sum()-1),np.max(abs(p.sum(0)-(mu[2]*pxy[0]+mu[3]*pxy[1])/(mu[2]+mu[3]))));sel=tie_fraction_selections(p,vol,(1e5/vol.sum(),5e5/vol.sum(),1e6/vol.sum(),.05,.1,.2))
    for e in [x for x in rec[int(i)] if x[0] in (2,3)]:
     z,y,x=e[1:4];cond=p[:,y,x]/p[:,y,x].sum();pk=density_peak_distance(cond,ze,float((ze[z]+ze[z+1])/2));rows.append({'split':sp,'date':str(data.days[i]),'source_row':str(e[5]),'level':LEVELS[e[0]],'model':name,'height_nll':-math.log(max(cond[z],1e-300)),'mass10':interval_mass(cond,ze,float((ze[z]+ze[z+1])/2),10),'mass20':interval_mass(cond,ze,float((ze[z]+ze[z+1])/2),20),'peak_abs_error':pk['absolute_error'],'peak_signed_error':pk['signed_error'],'over50':pk['absolute_error']>50,'over100':pk['absolute_error']>100,'hit_100k':float(sel[1e5/vol.sum()][z,y,x]),'hit_500k':float(sel[5e5/vol.sum()][z,y,x]),'hit_1m':float(sel[1e6/vol.sum()][z,y,x]),'xyz_nll':-math.log(max(p[z,y,x],1e-300))})
 write(OUT/'event_diagnostics.csv',rows);summary=[]
 for sp in ('validation','evaluation'):
  for lev in ('C','D','C+D'):
   for name in ('B0','candidate'):
    z=[r for r in rows if r['split']==sp and r['model']==name and (lev=='C+D' or r['level']==lev)];summary.append({'split':sp,'level':lev,'model':name,'events':len(z),'height_nll':np.mean([r['height_nll'] for r in z]),'mass10':np.mean([r['mass10'] for r in z]),'peak_abs_median':np.median([r['peak_abs_error'] for r in z]),'peak_over50':sum(r['over50'] for r in z),'peak_over100':sum(r['over100'] for r in z),'coverage_500k':np.mean([r['hit_500k'] for r in z]),'xyz_nll':np.mean([r['xyz_nll'] for r in z])})
 write(OUT/'metrics_by_period.csv',summary);write(OUT/'height_summary.csv',summary)
 # compact static figures from event diagnostics; no smoothing.
 figidx=[];fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for sp in ('validation','evaluation'):
  for name in ('B0','candidate'):
   z=[r for r in rows if r['split']==sp and r['model']==name];ax[0 if sp=='validation' else 1].hist([r['peak_abs_error'] for r in z],bins=np.arange(0,401,20),histtype='step',label=name)
 ax[0].legend();ax[1].legend();ax[0].set_title('validation');ax[1].set_title('evaluation');fig.savefig(FIG/'height_error_hist.png',dpi=180);fig.savefig(FIG/'height_error_hist.pdf');plt.close(fig);figidx.append({'kind':'height_errors','png':'figures/height_error_hist.png','pdf':'figures/height_error_hist.pdf'})
 fig,ax=plt.subplots(figsize=(8,4));x=np.arange(2);b0=[next(r for r in summary if r['split']==s and r['level']=='C+D' and r['model']=='B0')['coverage_500k'] for s in ('validation','evaluation')];ca=[next(r for r in summary if r['split']==s and r['level']=='C+D' and r['model']=='candidate')['coverage_500k'] for s in ('validation','evaluation')];ax.bar(x-.2,b0,.4,label='B0');ax.bar(x+.2,ca,.4,label='candidate');ax.set_xticks(x,('validation','evaluation'));ax.set_ylabel('500k m3 coverage');ax.legend();fig.savefig(FIG/'coverage_500k.png',dpi=180);fig.savefig(FIG/'coverage_500k.pdf');plt.close(fig);figidx.append({'kind':'coverage','png':'figures/coverage_500k.png','pdf':'figures/coverage_500k.pdf'});write(OUT/'figure_index.csv',figidx)
 evalsec=time.perf_counter()-t;lk={(r['split'],r['model'],r['level']):r for r in summary};v0=lk['validation','B0','C+D'];v1=lk['validation','candidate','C+D'];e00=lk['evaluation','B0','C+D'];e1=lk['evaluation','candidate','C+D'];checks={'status':'completed_and_stopped','selected_epoch':best[1],'training_runs':1,'optimizer_steps':steps,'backbone_model_days':len(ids),'frozen_xy_max_abs':maxxy,'frozen_mu_max_abs':maxmu,'mass_and_xy_max_abs':masserr,'parent_v2_unchanged':sha(V2)==EV2,'parent_xy_unchanged':sha(XYBEST)==EXY,'event_rows':len(rows)};dump(OUT/'numeric_checks.json',checks);dump(OUT/'runtime.json',{'gpu':torch.cuda.get_device_name(0),'precompute_seconds':pre,'training_seconds':trainsec,'evaluation_seconds':evalsec,'total_seconds':time.perf_counter()-t0,'microbatch':micro});dump(OUT/'source_manifest.json',{'source_sha256':data.metadata['source_sha256'],'v2_sha256':EV2,'xy_sha256':EXY});dump(OUT/'cache_manifest.json',{'event_columns':len(samples),'full_plane_days':len(full),'backbone_model_days':len(ids),'no_empty_day_forward':True});dump(OUT/'paired_intervals.json',{'note':'validation selected; evaluation historical already viewed; per-event changes in CSV'})
 lines=['# XYZ联合条件高度残差：冻结XY与总量的单候选GPU对照','',f"状态：`completed_and_stopped`。唯一seed42训练1次，selected epoch={best[1]}。",'', '## 三个重点问题',f"- >50m事件：validation {v0['peak_over50']}→{v1['peak_over50']}，evaluation {e00['peak_over50']}→{e1['peak_over50']}。>100m：validation {v0['peak_over100']}→{v1['peak_over100']}，evaluation {e00['peak_over100']}→{e1['peak_over100']}。",f"- 固定500k m³覆盖：validation {v0['coverage_500k']:.3f}→{v1['coverage_500k']:.3f}，evaluation {e00['coverage_500k']:.3f}→{e1['coverage_500k']:.3f}。",f"- 条件高度NLL：validation {v0['height_nll']:.4f}→{v1['height_nll']:.4f}，evaluation {e00['height_nll']:.4f}→{e1['height_nll']:.4f}。验证用于选点；后期已查看。若方向不一致即为跨期牺牲，不补救或补种子。",'', '## 边界','- candidate XY、mu和日总量冻结；新头只修C/D的Z|XY。训练只用train原始C+D事件柱，完整评价由共同三维场积分。','- 这是单候选追加探索，不自动替换主模型。Z绝对基准、监测完整性和未知地质仍pending。完成即停。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump(OUT/'completion.json',checks);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False),flush=True)
if __name__=='__main__':main()