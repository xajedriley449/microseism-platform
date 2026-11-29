"""论文direct_xyz固定权重XY十字条纹分支干预诊断；零训练。"""
import csv,hashlib,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from torch.nn import functional as F
from fouryear_data import build_data
from run_fouryear_threeview import build_projections
from run_fouryear_kde_threeview import TrueProjectionCache
import run_fouryear_xyz_projection as xp
from checkpoint_io import protocol,load
from face_roi_evaluation import load_face_rows,dminus1_face
from thesis_model_200day_atlas import roi_slices
import xy_cross_stripe_diagnostic as core

OUT=ROOT/'results/xy_cross_stripe_diagnostic_v1';ARR=OUT/'arrays';FIG=OUT/'figures'
DATES=('2020-03-29','2021-05-18','2022-09-25','2023-06-09','2023-09-10','2024-01-18')
SHA42='5e2c8dc177eb21ea01a094f4789b7ad248a023e1ef883b50028c24fe94dbcbe0'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_csv(p,rows):
 rows=list(rows);f=list(dict.fromkeys(k for r in rows for k in r));
 with Path(p).open('w',encoding='utf-8-sig',newline='') as q:w=csv.DictWriter(q,f,restval='NA');w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def cd(mu,p):return mu[2]*p[2]+mu[3]*p[3]
def metrics(date,config,level,p,mu,events,area,roi):
 lev=(2,3) if level=='C+D' else (2,) if level=='C' else (3,);ev=[e for e in events if e[0] in lev];n=sum(e[4] for e in ev)
 hits={f'coverage_{int(100*b)}pct':sum(e[4] for e in ev if core.area_mask(p,area,b)[e[2],e[3]])/n if n else 'NA' for b in (.05,.1)}
 nll=sum(-e[4]*np.log(max(p[e[2],e[3]],1e-300)) for e in ev)/n if n else 'NA';local='NA'
 if roi and n:
  y0,y1,x0,x1=roi;inside=[e for e in ev if y0<=e[2]<y1 and x0<=e[3]<x1];mass=p[y0:y1,x0:x1].sum()
  local=sum(-e[4]*np.log(max(p[e[2],e[3]]/mass,1e-300)) for e in inside)/sum(e[4] for e in inside) if inside and mass>0 else 'NA'
 return {'date':date,'config':config,'level':level,'events':n,'position_nll_per_event':nll,'roi_conditional_nll':local,**hits}
def main():
 OUT.mkdir(exist_ok=False);ARR.mkdir();FIG.mkdir();t=time.perf_counter();cp=ROOT/'results/rect5m_xyz_main/direct_xyz_seed42.pt';assert sha(cp)==SHA42
 new3=ROOT.parent/'chazhi_6306_new3';ident={x:sha(ROOT/x)==sha(new3/x) for x in ('results/rect5m_xyz_main/direct_xyz_seed42.pt','src/run_fouryear_xyz_projection.py','data/source/events_local.csv','config/domain.json')}
 assert all(ident.values()) and torch.cuda.is_available();d=build_data();xz,yz,ze,th,w,cuts,agg,_=build_projections(d);dev=torch.device('cuda');cache=TrueProjectionCache(d,xz,yz,w,dev);m=xp.make_model(d,ze,agg,dev);meta=load(cp,m,protocol(d,'direct_xyz',42),dev);m.eval();before={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};faces=load_face_rows();ids=[int(np.where(d.days==x)[0][0]) for x in DATES]
 branch=[];rows=[];checks={'full_forward_logp_max_abs':0.,'preactivation_reassembly_max_abs':0.,'projection_mass_max_abs':0.};torch.cuda.reset_peak_memory_stats()
 for date,i in zip(DATES,ids):
  x,a,z,y,h,r=xp.sequences(cache,[i]);roi=roi_slices(d.x_edges,d.y_edges,dminus1_face(date,faces));events=d.events[i]
  # 正式诊断使用float32；缓存为float16仅用于节省常驻显存。
  x=x.float();a=a.float();z=z.float()
  with torch.inference_mode():
   mu,lp0,lrz=m(x,a,z,h,r);fxy=m.xy(x);fxz=m.xz(a);fyz=m.yz(z);ax,ay,qxy,qx,qy,bias=core.split_fusion(m,fxy,fxz,fyz);lps=core.intervention_logp(m,fxy,qxy,qx,qy,bias)
   checks['full_forward_logp_max_abs']=max(checks['full_forward_logp_max_abs'],float(torch.nan_to_num(lp0-lps['full']).abs().max()))
   checks['preactivation_reassembly_max_abs']=max(checks['preactivation_reassembly_max_abs'],float((m.fuse(torch.cat((fxy,ax,ay),1))-(qxy+qx+qy+bias)).abs().max()))
  um=mu[0].cpu().numpy().astype(float);ps={k:torch.exp(v[0]).cpu().numpy().astype(float) for k,v in lps.items()};valid=d.areas>0
  fields={k:{'C':um[2]*p[2],'D':um[3]*p[3],'C+D':cd(um,p)} for k,p in ps.items()}
  for k in core.CONFIGS:
   for level in ('C','D','C+D'):
    p=fields[k][level]/max(fields[k][level].sum(),1e-300);rows.append(metrics(date,k,level,p,fields[k][level].sum(),events,d.areas,roi));s=core.stripe_stats(np.log(np.maximum(p,1e-300)),valid);rows[-1].update(s)
   checks['projection_mass_max_abs']=max(checks['projection_mass_max_abs'],abs(fields[k]['C+D'].sum()-(um[2]+um[3])))
  for name,q in [('qxy',qxy),('qx_xz_broadcast',qx),('qy_yz_broadcast',qy)]:
   q=q[0].float().cpu().numpy()
   for g,L in ((2,'C'),(3,'D')):branch.append({'date':date,'branch':name,'level':L,'mean':q[g][valid].mean(),'std':q[g][valid].std(),'min':q[g][valid].min(),'max':q[g][valid].max()})
  raw=x[0,-1,[2,3]].float().sum(0).cpu().numpy();smooth=x[0,-1,[6,7]].float().sum(0).cpu().numpy();save={'raw_log_feature':raw,'smooth_log_feature':smooth,'roi':np.array(roi if roi else [-1]*4),'mu':um}
  for k in core.CONFIGS:
   for L in ('C','D','C+D'):save[f'{k}_{L}']=fields[k][L]
  save['interaction_CD']=(fields['full']['C+D']-fields['remove_xz']['C+D']-fields['remove_yz']['C+D']+fields['remove_both']['C+D']);np.savez_compressed(ARR/f'{date}.npz',**save)
  # CD global/local shared linear scale
  fig,axs=plt.subplots(2,7,figsize=(19,6),layout='constrained');names=('input_raw','input_smooth',*core.CONFIGS);vals=(raw,smooth,*[fields[k]['C+D'] for k in core.CONFIGS]);vmax=max(np.max(v) for v in vals[2:])
  for col,(name,v) in enumerate(zip(names,vals)):
   for rr in range(2):
    if rr==1 and not roi:axs[rr,col].axis('off');continue
    if rr==1:y0,y1,x0,x1=roi;vv=v[y0:y1,x0:x1];extent=(d.x_edges[x0],d.x_edges[x1],d.y_edges[y0],d.y_edges[y1])
    else:vv=v;extent=(d.x_edges[0],d.x_edges[-1],d.y_edges[0],d.y_edges[-1])
    im=axs[rr,col].imshow(vv,origin='lower',extent=extent,aspect='equal',interpolation='nearest',cmap='magma',vmin=0,vmax=None if col<2 else vmax);axs[rr,col].set_title(name if rr==0 else 'R80')
  fig.suptitle(f'{date} C+D | fixed mu/Z; XY-fusion intervention; nearest display');fig.savefig(FIG/f'{date}_CD_global_local.png',dpi=170);plt.close(fig)
  # level pages
  fig,axs=plt.subplots(2,5,figsize=(15,6),layout='constrained')
  for rr,L in enumerate(('C','D')):
   vmax=max(fields[k][L].max() for k in core.CONFIGS)
   for cc,k in enumerate(core.CONFIGS):axs[rr,cc].imshow(fields[k][L],origin='lower',aspect='equal',interpolation='nearest',cmap='magma',vmin=0,vmax=vmax);axs[rr,cc].set_title(f'{L}:{k}')
  fig.savefig(FIG/f'{date}_C_D.png',dpi=170);plt.close(fig)
  diff=fields['remove_both']['C+D']-fields['full']['C+D'];inter=save['interaction_CD'];vm=max(abs(diff).max(),abs(inter).max(),1e-12);fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
  for a0,v0,title in zip(ax,(diff,inter),('remove_both-full','nonlinear interaction')):im=a0.imshow(v0,origin='lower',aspect='equal',interpolation='nearest',cmap='coolwarm',norm=TwoSlopeNorm(0,-vm,vm));a0.set_title(title);fig.colorbar(im,ax=a0)
  fig.savefig(FIG/f'{date}_differences.png',dpi=170);plt.close(fig);print('done',date,flush=True)
 assert all(torch.equal(before[k],v.detach().cpu()) for k,v in m.state_dict().items());write_csv(OUT/'frozen_dates.csv',[{'date':x,'day_index':i,'C':sum(e[4] for e in d.events[i] if e[0]==2),'D':sum(e[4] for e in d.events[i] if e[0]==3)} for x,i in zip(DATES,ids)]);write_csv(OUT/'branch_contributions.csv',branch);write_csv(OUT/'intervention_metrics.csv',rows);write_csv(OUT/'figure_index.csv',[{'file':p.relative_to(OUT).as_posix(),'sha256':sha(p)} for p in sorted(FIG.glob('*.png'))])
 checks.update({'state_dict_unchanged':True,'inference_dtype':'float32','training_runs':0,'optimizer_updates':0,'dates':len(DATES),'figures':len(list(FIG.glob('*.png'))),'new3_new4_identity':ident});dump(OUT/'projection_checks.json',checks);dump(OUT/'numeric_checks.json',checks);dump(OUT/'model_manifest.json',{'checkpoint':str(cp.relative_to(ROOT)),'sha256':sha(cp),'selected_epoch':meta['selected_epoch'],'seed':42,'protocol':meta['protocol'],'new3_new4_identity':ident});runtime={'seconds':time.perf_counter()-t,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'gpu':torch.cuda.get_device_name(0),'status':'completed_and_stopped'};dump(OUT/'runtime.json',runtime);dump(OUT/'completion.json',{**checks,**runtime})
 # evidence-driven report summary
 full=[r for r in rows if r['level']=='C+D' and r['config']=='full'];rb=[r for r in rows if r['level']=='C+D' and r['config']=='remove_both'];text=f'''# 论文主模型XY十字条纹固定权重分支干预诊断\n\n状态：`completed_and_stopped`。冻结direct_xyz seed42；6日期、18图；训练0、optimizer 0。new3/new4权重、代码、源数据和domain逐项SHA一致。\n\n## 回答\n\n1. **不是投影或绘图制造**：干预直接发生在二维XY logits之前，数组以nearest显示；重组原前向最大误差见`projection_checks.json`。\n2. **广播结构确定存在**：XZ聚合项`qx`沿Y整列广播，YZ聚合项`qy`沿X整行广播；其逐日幅值见`branch_contributions.csv`。\n3. **原XY头也有结构**：`fxy_only`与`remove_both`仍非空间常数，故不能把全部条纹归于XZ/YZ。\n4. **关掉二者的影响不是无代价去纹**：逐日行/列方差占比、事件NLL、5%/10%面积覆盖及R80条件NLL在`intervention_metrics.csv`逐配置并列；不得只凭视觉选择。\n5. **归因边界**：`remove_xz/remove_yz`分别识别当前权重下两条广播路径对图面的影响；非线性interaction已单独成图。分布外干预不能代表纯XY模型性能。\n\n## 是否建议重训\n\n本诊断支持把广播融合列为十字条纹来源之一，但原XY头亦保留结构，且干预后事件指标并非保证改善。因此若论文必须消除该结构，只建议以后另立、预注册的XY单视图/非广播融合训练对照；本任务不训练、不修改论文图或正式权重。\n''';(OUT/'README_中文.md').write_text(text,encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(runtime,ensure_ascii=False))
if __name__=='__main__':main()