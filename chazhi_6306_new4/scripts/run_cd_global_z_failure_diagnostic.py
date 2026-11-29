"""0训练/0optimizer/0backward：L/G及G旁路冻结诊断。"""
from __future__ import annotations
import csv,hashlib,json,math,sys,time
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
from shared_cd_height_finetune import full_height_logq
from cd_height_global_z_context import make_trainable,apply_mix
from cd_global_z_failure_diagnostic import *
from history_preserving_xy_residual import tie_fraction_selections
OUT=ROOT/'results/cd_global_z_failure_diagnostic_v1';FIG=OUT/'figures';CACHE=OUT/'cache';BASE=ROOT/'results/cd_height_global_z_context_v1';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt';INI=ROOT/'results/shared_cd_height_finetune_v1/checkpoints/initial.pt';SRC=ROOT/'data/source/events_local.csv';FC=ROOT/'results/xyz_joint_height_residual_v1/cache'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def main():
 for p in (OUT,FIG,CACHE):p.mkdir(parents=True,exist_ok=True)
 assert torch.cuda.is_available() and '4080 SUPER' in torch.cuda.get_device_name(0);dev=torch.device('cuda');t0=time.perf_counter();before={p:sha(p) for p in (V2,INI,BASE/'checkpoints/L/best.pt',BASE/'checkpoints/G/best.pt')};data=build_data();xz,yz,ze,_,_,_,agg,_=build_projections(data);dz=np.diff(ze);cent=(ze[:-1]+ze[1:])/2;logdz=torch.as_tensor(np.log(dz),device=dev);proj=TrueProjectionCache(data,xz,yz,_,dev);parent=make_model(data,ze,agg,dev);parent.load_state_dict(torch.load(V2,map_location=dev,weights_only=False)['state_dict']);parent.eval().requires_grad_(False);initial=torch.load(INI,map_location=dev,weights_only=False)['state_dict'];fd={d['id']:d for d in torch.load(FC/'full_planes.pt',map_location='cpu',weights_only=False)['days']};samples=torch.load(FC/'event_columns.pt',map_location='cpu',weights_only=False)['samples'];samples=[s for s in samples if s['split'] in ('validation','evaluation')];byday={}
 for s in samples:byday.setdefault(int(s['id']),[]).append(s)
 src={r['source_row']:r for r in read(SRC)};assert len(src)==14156 and all(str(s['source_row']) in src for s in samples);protocol={'task':'cd_global_z_failure_diagnostic_v1','configurations':['L_full','G_full','G_no_mix'],'training_runs':0,'optimizer_steps':0,'backward_calls':0,'tie_rule':'density maximum; isclose 1e-7/1e-12; primary=min Z index','source_sha256':data.metadata['source_sha256'],'canonical_csv_rows':len(src),'modeled_domain_event_count':13332};dump(OUT/'protocol.json',protocol)
 models={}
 for name in ('L','G'):
  ck=torch.load(BASE/f'checkpoints/{name}/best.pt',map_location=dev,weights_only=False);mx,my,de,mix=make_trainable(parent,initial,name=='G');mx.load_state_dict(ck['state_dict']['xz']);my.load_state_dict(ck['state_dict']['yz']);de.load_state_dict(ck['state_dict']['decoder']);mix.load_state_dict(ck['state_dict']['mixer']) if mix else None
  for m in (mx,my,de,mix):
   if m:m.eval().requires_grad_(False)
  models[name]=(mx,my,de,mix,ck['selected_epoch'])
 rows=[];cols={};vol=dz[:,None,None]*data.areas[None];forwards=0
 with torch.inference_mode():
  for i,ss in sorted(byday.items()):
   _,xs,ys,_,_,_=xp.sequences(proj,[i]);fxy=fd[i]['fxy'].float().to(dev);pxy=fd[i]['pxy'].numpy();mu=fd[i]['mu'].numpy();pcd=(mu[2]*pxy[0]+mu[3]*pxy[1])/(mu[2]+mu[3]);pred={}
   for name,(mx,my,de,mix,ep) in models.items():
    with torch.cuda.amp.autocast(True):rawx=mx(xs)[0:1];rawy=my(ys)[0:1]
    forwards+=1
    rawx=rawx.float();rawy=rawy.float();configs=(('L_full',rawx,rawy),) if name=='L' else (('G_full',*apply_mix(mix,rawx,rawy)),('G_no_mix',rawx,rawy))
    for cfg,fx,fy in configs:
     q=np.stack([full_height_logq(de,fxy,fx[0],fy[0],logdz,y).exp().float().cpu().numpy() for y in range(data.areas.shape[0])],1);p=q*pcd[None];p/=p.sum();sel=tie_fraction_selections(p,vol,(5e5/vol.sum(),))[5e5/vol.sum()];pred[cfg]=(q,p,sel)
   for s in ss:
    sr=str(s['source_row']);r0=src[sr];tz=float(r0['z_m']);x,y,z=s['x'],s['y'],s['z']
    for cfg,(q,p,sel) in pred.items():
     qc=q[:,y,x];k,pz,nt,ix=fixed_density_peak(qc,ze);cols[f'{sr}:{cfg}']={'q':qc.astype(np.float32),'density':(qc/dz).astype(np.float32),'true_z':tz,'z_edges':ze.astype(np.float32)};rows.append({'split':s['split'],'date':str(data.days[i]),'source_row':sr,'level':s['level'],'model':cfg,'true_z':tz,'true_grid_center':cent[z],'peak_index':k,'peak_z':pz,'signed_error':pz-tz,'abs_error':abs(pz-tz),'over50':abs(pz-tz)>50,'over100':abs(pz-tz)>100,'tie_count':nt,'nonidentifiable':nt>1,'tie_set_min_error':min(abs(cent[ix]-tz)),'mass10':interval_mass(qc,ze,tz,10),'mass20':interval_mass(qc,ze,tz,20),'height_nll':-math.log(max(qc[z],1e-300)),'entropy':-float(np.sum(qc*np.log(np.maximum(qc,1e-300)))),'peak_true_density_ratio':float((qc[k]/dz[k])/max(qc[z]/dz[z],1e-300)),'hit_500k':float(sel[z,y,x]),'xyz_nll':-math.log(max(p[z,y,x],1e-300))})
 np.savez_compressed(CACHE/'conditional_z_columns.npz',**cols);write(OUT/'event_peak_diagnostics.csv',rows)
 look={(r['source_row'],r['model']):r for r in rows};inter=[]
 for s in samples:
  sr=str(s['source_row']);l,g,n=[look[sr,m] for m in ('L_full','G_full','G_no_mix')];inter.append({'split':s['split'],'date':g['date'],'source_row':sr,'level':g['level'],'L_G_group':group(float(l['abs_error']),float(g['abs_error'])),'G_no_mix_peak_shift':float(n['peak_z'])-float(g['peak_z']),'no_mix_rescues_over50':str(g['over50']).lower()=='true' and str(n['over50']).lower()=='false','no_mix_adds_over50':str(g['over50']).lower()=='false' and str(n['over50']).lower()=='true','no_mix_nll_delta':float(n['height_nll'])-float(g['height_nll']),'no_mix_hit_rescue':float(n['hit_500k'])>float(g['hit_500k']),'no_mix_hit_damage':float(n['hit_500k'])<float(g['hit_500k'])})
 write(OUT/'intervention_summary.csv',inter);summ=[]
 for sp in ('validation','evaluation'):
  for m in ('L_full','G_full','G_no_mix'):
   z=[r for r in rows if r['split']==sp and r['model']==m];summ.append({'split':sp,'model':m,'events':len(z),'height_nll':np.mean([r['height_nll'] for r in z]),'coverage_500k':np.mean([r['hit_500k'] for r in z]),'over50':sum(r['over50'] for r in z),'over100':sum(r['over100'] for r in z),'median_peak_z':np.median([r['peak_z'] for r in z]),'peak_iqr':np.percentile([r['peak_z'] for r in z],75)-np.percentile([r['peak_z'] for r in z],25)})
 write(OUT/'group_summary.csv',summ);conc=[]
 for m in ('L_full','G_full','G_no_mix'):
  z=[r for r in rows if r['model']==m];u,c=np.unique([r['peak_index'] for r in z],return_counts=True);j=np.argmax(c);conc.append({'model':m,'top_peak_index':int(u[j]),'top_peak_z':cent[u[j]],'count':int(c[j]),'share':float(c[j]/len(z))})
 write(OUT/'peak_concentration.csv',conc);fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
 for m,c in zip(('L_full','G_full','G_no_mix'),('C0','C1','C2')):
  z=[r for r in rows if r['split']=='evaluation' and r['model']==m];ax[0].scatter([r['true_z'] for r in z],[r['peak_z'] for r in z],s=8,alpha=.6,label=m,color=c);ax[1].hist([r['peak_z'] for r in z],bins=20,histtype='step',label=m,color=c)
 lo,hi=ze[0],ze[-1];ax[0].plot([lo,hi],[lo,hi],'k--');ax[0].set(xlabel='continuous true Z',ylabel='fixed-rule peak Z');ax[1].set(xlabel='predicted peak Z',ylabel='events');ax[0].legend();ax[1].legend();fig.savefig(FIG/'peak_scatter_concentration.png',dpi=180);fig.savefig(FIG/'peak_scatter_concentration.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'peak_scatter_concentration','png':'figures/peak_scatter_concentration.png','pdf':'figures/peak_scatter_concentration.pdf'}])
 after={p:sha(p) for p in before};checks={'status':'completed_and_stopped','training_runs':0,'optimizer_steps':0,'backward_calls':0,'event_rows':len(rows),'events':len(samples),'forward_model_days':forwards,'G_no_mix_reuses_G_encoding':True,'original_weights_unchanged':before==after,'continuous_z_differs_from_center':sum(abs(float(r['true_z'])-float(r['true_grid_center']))>1e-9 for r in rows),'promotion_recommended':False};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'model_source_cache_manifest.json',{'hashes':{str(p):h for p,h in before.items()},'L_epoch':models['L'][4],'G_epoch':models['G'][4],'GPU':torch.cuda.get_device_name(0)});dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t0,'gpu':torch.cuda.get_device_name(0),'peak_MiB':torch.cuda.max_memory_allocated()/2**20});ev={(r['model']):r for r in summ if r['split']=='evaluation'};new=sum(r['L_G_group']=='G新增严重错高' for r in inter if r['split']=='evaluation');resc=sum(r['no_mix_rescues_over50'] for r in inter if r['split']=='evaluation');(OUT/'README_中文.md').write_text(f"# G高度退化冻结归因\n\n状态：`completed_and_stopped`；训练/optimizer/backward均为0。\n\n- evaluation >50m L/G/no-mix：{ev['L_full']['over50']}/{ev['G_full']['over50']}/{ev['G_no_mix']['over50']}。\n- G相对L新增严重错高：{new}；旁路mixer救回：{resc}。\n- NLL L/G/no-mix：{ev['L_full']['height_nll']:.4f}/{ev['G_full']['height_nll']:.4f}/{ev['G_no_mix']['height_nll']:.4f}。\n- 500k覆盖：{ev['L_full']['coverage_500k']:.3f}/{ev['G_full']['coverage_500k']:.3f}/{ev['G_no_mix']['coverage_500k']:.3f}。\n\nG_no_mix只是训练后关闭干预，存在分布偏移，不是独立训练对照或部署候选。完成后未启动新实验。\n",encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks),flush=True)
if __name__=='__main__':main()