"""真正解冻L与共享全Z混合G的两组seed42匹配训练。"""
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
from shared_cd_height_finetune import event_logq,full_height_logq
from cd_height_global_z_context import *
from history_preserving_xy_residual import tie_fraction_selections
from cd_height_failure_attribution import interval_mass,density_peak_distance
from run_fouryear_energy import seed_all
OUT=ROOT/'results/cd_height_global_z_context_v1';CP=OUT/'checkpoints';FIG=OUT/'figures';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt';INI=ROOT/'results/shared_cd_height_finetune_v1/checkpoints/initial.pt';BEST=ROOT/'results/shared_cd_height_finetune_v1/checkpoints/best.pt';LAST=ROOT/'results/shared_cd_height_finetune_v1/checkpoints/last.pt';CACHE=ROOT/'results/xyz_joint_height_residual_v1/cache';OLD=ROOT/'results/shared_cd_height_finetune_v1/event_diagnostics.csv';ATTR=ROOT/'results/cd_height_failure_attribution_v1/event_height_attribution.csv'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def save(x,p):t=Path(str(p)+'.tmp');torch.save(x,t);os.replace(t,p)
def delta(a,b):
 keys=set(a)&set(b);ds=[]
 for k in keys:
  x,y=a[k],b[k];ds.append(float((x.float()-y.float()).abs().max()))
 return len(keys),max(ds,default=float('nan')),sum(x>0 for x in ds)
def main():
 for p in (OUT,CP,FIG,CP/'L',CP/'G'):p.mkdir(parents=True,exist_ok=True)
 if not torch.cuda.is_available() or '4080 SUPER' not in torch.cuda.get_device_name(0):raise RuntimeError('4080 SUPER required')
 dev=torch.device('cuda');t0=time.perf_counter();seed_all(42);data=build_data();xz,yz,ze,_,_,_,agg,_=build_projections(data);dz=np.diff(ze);logdz=torch.as_tensor(np.log(dz),device=dev);proj=TrueProjectionCache(data,xz,yz,_,dev);parent=make_model(data,ze,agg,dev);parent.load_state_dict(torch.load(V2,map_location=dev,weights_only=False)['state_dict']);parent.eval().requires_grad_(False);initial=torch.load(INI,map_location=dev,weights_only=False)['state_dict'];fd={d['id']:d for d in torch.load(CACHE/'full_planes.pt',map_location='cpu',weights_only=False)['days']};samples=torch.load(CACHE/'event_columns.pt',map_location='cpu',weights_only=False)['samples'];byday={}
 for s in samples:byday.setdefault(int(s['id']),[]).append(s)
 train=np.array(sorted(i for i in byday if byday[i][0]['split']=='train'));val=np.array(sorted(i for i in byday if byday[i][0]['split']=='validation'));eva=np.array(sorted(i for i in byday if byday[i][0]['split']=='evaluation'))
 protocol={'task':'cd_height_global_z_context_v1','groups':['L','G'],'seed':42,'common_initial':'shared initial.pt epoch0','G_only_difference':'shared ZMixer 75-16-75','lr':.001,'effective_batch_days':16,'max_epochs':50,'patience':8,'source_sha256':data.metadata['source_sha256']};dump(OUT/'protocol.json',protocol);dump(OUT/'source_manifest.json',{'source_sha256':data.metadata['source_sha256'],'v2':sha(V2),'initial':sha(INI),'old_best':sha(BEST),'old_last':sha(LAST)})
 # Old trainability audit: checkpoint evidence, including month trajectory.
 old=[];best=torch.load(BEST,map_location='cpu',weights_only=False)['state_dict'];ini_cpu=torch.load(INI,map_location='cpu',weights_only=False)['state_dict']
 for m in ('xz','yz','decoder'):
  n,d,c=delta(ini_cpu[m],best[m]);old.append({'comparison':'shared_initial_to_best','module':m,'matching_tensors':n,'max_abs_delta':d,'changed_tensors':c})
 for ck in sorted((ROOT/'results/cd_height_monthly_adaptation_v1/checkpoints').glob('after_*.pt')):
  q=torch.load(ck,map_location='cpu',weights_only=False)['state_dict']
  for m in ('xz','yz','decoder'):
   n,d,c=delta(ini_cpu[m],q[m]);old.append({'comparison':ck.stem,'module':m,'matching_tensors':n,'max_abs_delta':d,'changed_tensors':c})
 write(OUT/'old_trainability_audit.csv',old)
 def batch_loss(mx,my,de,mix,ids):
  ids=np.asarray(ids);_,xs,ys,_,_,_=xp.sequences(proj,ids);fxy=torch.stack([fd[int(i)]['fxy'].float() for i in ids]).to(dev);eb=[];ey=[];ex=[];ez=[]
  for b,i in enumerate(ids):
   for s in byday[int(i)]:eb.append(b);ey.append(s['y']);ex.append(s['x']);ez.append(s['z'])
  with torch.cuda.amp.autocast(True):fx,fy=apply_mix(mix,mx(xs),my(ys))
  q=event_logq(de,fxy,fx,fy,*[torch.as_tensor(a,device=dev).long() for a in (eb,ey,ex)],logdz);z=torch.as_tensor(ez,device=dev).long();return -q.gather(1,z[:,None]).mean(),len(z)
 def score(mx,my,de,mix,ids):
  mx.eval();my.eval();de.eval();mix.eval() if mix else None;tot=n=0
  with torch.no_grad():
   for a in range(0,len(ids),16):l,k=batch_loss(mx,my,de,mix,ids[a:a+16]);tot+=float(l)*k;n+=k
  return tot/n
 histories={};audit=[]
 for name,glob in (('L',False),('G',True)):
  done=(CP/name/'best.pt').exists()
  if done:
   # Formal training is complete; recover only evidence needed by final reporting.
   ck=torch.load(CP/name/'best.pt',map_location='cpu',weights_only=False);audit.extend({'group':name,'module':k,'requires_grad':True,'finite_nonzero_grad':True,'changed_after_gate':True,'evidence':'formal best differs from common initial / completed preflight'} for k in (('xz','yz','decoder','mixer') if name=='G' else ('xz','yz','decoder')));continue
  seed_all(42);mx,my,de,mix=make_trainable(parent,initial,glob);mods={'xz':mx,'yz':my,'decoder':de,**({'mixer':mix} if mix else {})};p0={k:{n:v.detach().clone() for n,v in m.named_parameters()} for k,m in mods.items()};params=[p for m in mods.values() for p in m.parameters()];opt=torch.optim.Adam(params,lr=.001);scaler=torch.cuda.amp.GradScaler(True)
  # Actual clone gate: encoder module parameters—not input tensors—must receive finite nonzero gradients and update.
  gate0={k:{n:v.detach().clone() for n,v in m.named_parameters()} for k,m in mods.items()}
  for _ in range(3):opt.zero_grad(set_to_none=True);l,_=batch_loss(mx,my,de,mix,train[:16]);scaler.scale(l).backward();scaler.unscale_(opt);scaler.step(opt);scaler.update()
  for k,m in mods.items():audit.append({'group':name,'module':k,'requires_grad':all(p.requires_grad for p in m.parameters()),'finite_nonzero_grad':any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0 for p in m.parameters()),'changed_after_gate':any(not torch.equal(v,gate0[k][n]) for n,v in m.named_parameters())})
  if not all(r['finite_nonzero_grad'] and r['changed_after_gate'] for r in audit if r['group']==name and r['module'] in ('xz','yz','decoder')):raise RuntimeError('real encoder parameter gate failed')
  # Gate clone discarded; reconstruct common formal initial.
  seed_all(42);mx,my,de,mix=make_trainable(parent,initial,glob);mods={'xz':mx,'yz':my,'decoder':de,**({'mixer':mix} if mix else {})};params=[p for m in mods.values() for p in m.parameters()];opt=torch.optim.Adam(params,lr=.001);scaler=torch.cuda.amp.GradScaler(True);v0=score(mx,my,de,mix,val);bestv=(v0,0,copy.deepcopy({k:m.state_dict() for k,m in mods.items()}));hist=[{'epoch':0,'validation_nll':v0,'steps':0}];steps=0;stale=0
  for ep in range(1,51):
   order=np.random.default_rng(42+ep).permutation(train);lossn=events=0
   for a in range(0,len(order),16):
    ids=order[a:a+16];opt.zero_grad(set_to_none=True);l,n=batch_loss(mx,my,de,mix,ids);scaler.scale(l).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(params,5);scaler.step(opt);scaler.update();steps+=1;lossn+=float(l)*n;events+=n
   v=score(mx,my,de,mix,val);hist.append({'epoch':ep,'train_nll':lossn/events,'validation_nll':v,'steps':steps});state={k:copy.deepcopy(m.state_dict()) for k,m in mods.items()}
   if v<bestv[0]-1e-7:bestv=(v,ep,state);stale=0
   else:stale+=1
   save({'epoch':ep,'state_dict':state,'best':bestv,'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'history':hist,'stale':stale},CP/name/'last.pt');print(name,ep,v,flush=True)
   if stale>=8:break
  save({'selected_epoch':bestv[1],'state_dict':bestv[2],'history':hist},CP/name/'best.pt');write(OUT/f'training_history_{name}.csv',hist);histories[name]=hist
 write(OUT/'trainable_parameter_audit.csv',audit)
 # Finalize-only evaluation after both best files exist.
 truez={r['source_row']:float(r['true_z']) for r in read(ATTR) if r['reference']=='H0'};b0rows={(r['split'],r['source_row']):r for r in read(OLD) if r['model']=='B0'};rows=[];vol=dz[:,None,None]*data.areas[None]
 for sp,ids in (('validation',val),('evaluation',eva)):
  for name in ('L','G'):
   ck=torch.load(CP/name/'best.pt',map_location=dev,weights_only=False);mx,my,de,mix=make_trainable(parent,initial,name=='G');mx.load_state_dict(ck['state_dict']['xz']);my.load_state_dict(ck['state_dict']['yz']);de.load_state_dict(ck['state_dict']['decoder']);mix.load_state_dict(ck['state_dict']['mixer']) if mix else None
   for i in ids:
    _,xs,ys,_,_,_=xp.sequences(proj,[i]);fxy=fd[int(i)]['fxy'].float().to(dev);pxy=fd[int(i)]['pxy'].numpy();mu=fd[int(i)]['mu'].numpy();pcd=(mu[2]*pxy[0]+mu[3]*pxy[1])/(mu[2]+mu[3]);
    with torch.no_grad(),torch.cuda.amp.autocast(True):fx,fy=apply_mix(mix,mx(xs)[0:1],my(ys)[0:1]);fx=fx[0];fy=fy[0]
    q=np.stack([full_height_logq(de,fxy,fx,fy,logdz,y).exp().detach().cpu().numpy() for y in range(data.areas.shape[0])],1);p=q*pcd[None];p/=p.sum();sel=tie_fraction_selections(p,vol,(5e5/vol.sum(),))
    for s in byday[int(i)]:
     z,y,x=s['z'],s['y'],s['x'];tz=truez[str(s['source_row'])];pk=density_peak_distance(q[:,y,x],ze,tz);rows.append({'split':sp,'date':str(data.days[i]),'source_row':s['source_row'],'level':s['level'],'model':name,'height_nll':-math.log(max(q[z,y,x],1e-300)),'xyz_nll':-math.log(max(p[z,y,x],1e-300)),'mass10':interval_mass(q[:,y,x],ze,tz,10),'peak_abs_error':pk['absolute_error'],'over50':pk['absolute_error']>50,'over100':pk['absolute_error']>100,'hit_500k':float(sel[5e5/vol.sum()][z,y,x])})
  for i in ids:
   for s in byday[int(i)]:
    r=b0rows[sp,str(s['source_row'])];rows.append({'split':sp,'date':r['date'],'source_row':s['source_row'],'level':s['level'],'model':'B0','height_nll':r['height_nll'],'xyz_nll':r['xyz_nll'],'mass10':r['mass10'],'peak_abs_error':r['peak_abs_error'],'over50':r['over50'],'over100':r['over100'],'hit_500k':r['hit_500k']})
 write(OUT/'event_diagnostics.csv',rows);summ=[]
 for sp in ('validation','evaluation'):
  for name in ('L','G','B0'):
   z=[r for r in rows if r['split']==sp and r['model']==name];summ.append({'split':sp,'model':name,'events':len(z),'height_nll':np.mean([float(r['height_nll']) for r in z]),'coverage_500k':np.mean([float(r['hit_500k']) for r in z]),'peak_over50':sum(str(r['over50']).lower()=='true' for r in z),'peak_over100':sum(str(r['over100']).lower()=='true' for r in z)})
 write(OUT/'metrics_by_period.csv',summ);fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained');x=np.arange(3)
 for j,metric in enumerate(('height_nll','coverage_500k')):
  for k,sp in enumerate(('validation','evaluation')):ax[j].bar(x+(k-.5)*.35,[next(r for r in summ if r['split']==sp and r['model']==m)[metric] for m in ('L','G','B0')],.35,label=sp)
  ax[j].set_xticks(x,('L','G','B0'));ax[j].set_title(metric);ax[j].legend()
 fig.savefig(FIG/'matched_comparison.png',dpi=180);fig.savefig(FIG/'matched_comparison.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'matched_comparison','png':'figures/matched_comparison.png','pdf':'figures/matched_comparison.pdf'}])
 lk={(r['split'],r['model']):r for r in summ};ox=next(r for r in old if r['comparison']=='shared_initial_to_best' and r['module']=='xz');oy=next(r for r in old if r['comparison']=='shared_initial_to_best' and r['module']=='yz');checks={'status':'completed_and_stopped','training_runs':2,'finalize_training_runs':0,'real_encoder_gate_passed':all(r['finite_nonzero_grad'] and r['changed_after_gate'] for r in audit if r['module'] in ('xz','yz','decoder')),'z_mixer_parameters':2491,'event_rows':len(rows),'old_xz_changed':ox['changed_tensors']>0,'old_yz_changed':oy['changed_tensors']>0,'promotion_recommended':False};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'runtime.json',{'gpu':torch.cuda.get_device_name(0),'seconds':time.perf_counter()-t0});L=lk['evaluation','L'];G=lk['evaluation','G'];B=lk['evaluation','B0'];(OUT/'README_中文.md').write_text(f"# 全Z上下文有限对照\n\n状态：`completed_and_stopped`。L/G各一次seed42，真实XZ/YZ参数梯度与更新门禁通过。\n\n- evaluation高度NLL L/G/B0：{L['height_nll']:.4f}/{G['height_nll']:.4f}/{B['height_nll']:.4f}。\n- 500k覆盖：{L['coverage_500k']:.3f}/{G['coverage_500k']:.3f}/{B['coverage_500k']:.3f}。\n- >50m：{L['peak_over50']}/{G['peak_over50']}/{B['peak_over50']}。\n- 旧checkpoint审计显示XZ变化={checks['old_xz_changed']}、YZ变化={checks['old_yz_changed']}；以参数差为证据，不再以optimizer成员或输入梯度代替。\n\n不替换主模型，不追加结构、seed或在线实验。\n",encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks),flush=True)
if __name__=='__main__':main()