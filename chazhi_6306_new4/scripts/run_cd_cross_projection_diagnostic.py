"""只读复用24块finalize缓存，对全部validation/evaluation C+D逐事件核验。"""
from __future__ import annotations
import csv,json,math,sys,time,hashlib
from collections import defaultdict,Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
import numpy as np,torch
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fouryear_data import build_data,LEVELS
from run_fouryear_threeview import build_projections
import run_fouryear_xyz_projection as xp
from history_preserving_xy_residual import HistoryPreservingXYResidual,conditional_height_logp,mix_level_probabilities,tie_fraction_selections
from cd_cross_projection_diagnostic import *
from cd_location_history_diagnostic import tie_rank_interval
OUT=ROOT/'results/cd_cross_projection_diagnostic_v1';FIG=OUT/'figures';PARENT=ROOT/'results/history_preserving_xy_residual_v1';CACHE=PARENT/'cache';BEST=PARENT/'checkpoints/best.pt'
METHODS=('history','v2','candidate');PB=(.01,.025,.05,.1,.2);VB=(.01,.05,.1,.2);FIX=(1e5,5e5,1e6)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with (OUT/name).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def source_coords():
 out={}
 with (ROOT/'data/source/events_local.csv').open(encoding='utf-8-sig',newline='') as f:
  for r in csv.DictReader(f):out[r['source_row']]=(float(r['local_x_m']),float(r['local_y_m']),float(r['z_m']),float(r['energy_j']))
 return out
def main():
 t0=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);protected=[*CACHE.glob('finalize_*.pt'),BEST,PARENT/'checkpoints/last.pt',PARENT/'event_diagnostics.csv'];before={str(p):sha(p) for p in protected};data=build_data();xz,yz,ze,_,w,_,agg,_=build_projections(data);rec=xp.build_sparse_xyz(data,ze);coords=source_coords();area=data.areas.astype(float);dz=np.diff(ze);vol=dz[:,None,None]*area[None];xw=np.diff(data.x_edges);yw=np.diff(data.y_edges);xz_measure=dz[:,None]*xw[None];yz_measure=dz[:,None]*yw[None]
 head=HistoryPreservingXYResidual();head.load_state_dict(torch.load(BEST,map_location='cpu',weights_only=False)['state_dict']);head.eval().requires_grad_(False);valid=torch.as_tensor(area>0)
 cache_files=sorted(CACHE.glob('finalize_*.pt'));assert len(cache_files)==24;rows=[];cond=[];fields_case={};case_events={};head_samples=0;masserr=nllerr=0.;event_keys=set();candidate_select=[]
 required={'2020-03-29','2022-09-25','2023-09-10','2023-04-17'}
 for fp in cache_files:
  q=torch.load(fp,map_location='cpu',weights_only=False)
  with torch.inference_mode():cand=head(q['u'].float(),q['history_logp'],valid)[0].exp().numpy();head_samples+=len(q['ids'])
  for j,i in enumerate(map(int,q['ids'])):
   split='validation' if i in set(data.splits['validation']) else 'evaluation' if i in set(data.splits['evaluation']) else 'case';date=str(data.days[i]);targets=[e for e in rec[i] if e[0] in (2,3)];
   if not targets and date not in required:continue
   mu=q['mu'][j].numpy();ps={'history':q['history_logp'][j].exp().numpy(),'v2':q['v2_logp'][j].exp().numpy(),'candidate':cand[j]};hz=np.stack([conditional_height_logp(q['bx'][j,g],q['cy'][j,g],torch.log(torch.as_tensor(dz))).exp().numpy() for g in range(2)])
   daily={}
   for name in METHODS:
    levels=np.stack([hz[g]*ps[name][g][None] for g in range(2)]);p3=mix_level_probabilities(mu[2],levels[0],mu[3],levels[1]);p3=np.asarray(p3,float);p3/=p3.sum();daily[name]=p3;xy,xzp,yzp=projections(p3);masserr=max(masserr,abs(p3.sum()-1),abs(xy.sum()-1),abs(xzp.sum()-1),abs(yzp.sum()-1));sel={v:tie_fraction_selections(a,m,b) for v,a,m,b in [('XY',xy,area,PB),('XZ',xzp,xz_measure,PB),('YZ',yzp,yz_measure,PB),('XYZ',p3,vol,VB+tuple(x/vol.sum() for x in FIX))]}
    if date in required:fields_case[(date,name)]=(xy,xzp,yzp,p3);case_events[date]=targets
    if split not in ('validation','evaluation'):continue
    for e in targets:
     sr=str(e[5]);assert ',' not in sr;event_keys.add((date,sr));z,y,x=e[1:4];true=coords[sr];vals=event_view_values(p3,z,y,x);row={'split':split,'date':date,'source_row':sr,'level':LEVELS[e[0]],'weight':e[4],'model':name,'x':true[0],'y':true[1],'z':true[2]}
     for view,a,m,idx in [('XY',xy,area,(y,x)),('XZ',xzp,xz_measure,(z,x)),('YZ',yzp,yz_measure,(z,y)),('XYZ',p3,vol,(z,y,x))]:
      row[f'{view}_probability']=vals[view];row[f'{view}_density']=vals[view]/m[idx];row[f'{view}_nll']=-math.log(max(vals[view],1e-300));lo,hi=tie_rank_interval(a,m,idx);row[f'{view}_rank_low']=lo;row[f'{view}_rank_high']=hi
      budgets=PB if view!='XYZ' else VB+tuple(v/vol.sum() for v in FIX)
      for b in budgets:row[f'{view}_hit_{100*b:g}pct' if view!='XYZ' or b in VB else f'XYZ_hit_{int(round(b*vol.sum()))}m3']=float(sel[view][b][idx])
     pz=p3[:,y,x]/xy[y,x];py=p3[z,:,x]/xzp[z,x];px=p3[z,y,:]/yzp[z,y]
     for axis,p,egrid,val,idx in [('Z|XY',pz,ze,true[2],z),('Y|XZ',py,data.y_edges,true[1],y),('X|YZ',px,data.x_edges,true[0],x)]:cond.append({'split':split,'date':date,'source_row':sr,'level':LEVELS[e[0]],'model':name,'axis':axis,**conditional_axis(p,egrid,val,idx)})
     nllerr=max(nllerr,abs(row['XYZ_nll']-row['XY_nll']+math.log(max(pz[z],1e-300))),abs(row['XYZ_nll']-row['XZ_nll']+math.log(max(py[y],1e-300))),abs(row['XYZ_nll']-row['YZ_nll']+math.log(max(px[x],1e-300))));rows.append(row)
     if name=='candidate' and row['XY_hit_5pct']==1 and (row['XZ_hit_5pct']==0 or row['YZ_hit_5pct']==0):candidate_select.append((date,sr))
 assert len(event_keys)==175 and len(rows)==525
 # 8种确定模式，fractional单列。
 patterns=[]
 for sp in ('validation','evaluation','all'):
  for model in METHODS:
   z=[r for r in rows if r['model']==model and (sp=='all' or r['split']==sp)]
   for lev in ('C','D','C+D'):
    zz=z if lev=='C+D' else [r for r in z if r['level']==lev];c=Counter()
    for r in zz:
     h=[r[f'{v}_hit_5pct'] for v in ('XY','XZ','YZ')];c['fractional' if any(x not in (0.,1.) for x in h) else ''.join(str(int(x)) for x in h)]+=r['weight']
    patterns.append({'split':sp,'model':model,'level':lev,'events':sum(r['weight'] for r in zz),**{k:c[k] for k in ('000','001','010','011','100','101','110','111','fractional')}})
 metrics=[]
 for sp in ('validation','evaluation'):
  for model in METHODS:
   for lev in ('C','D','C+D'):
    z=[r for r in rows if r['split']==sp and r['model']==model and (lev=='C+D' or r['level']==lev)];den=sum(r['weight'] for r in z);rr={'split':sp,'model':model,'level':lev,'events':den}
    for v in ('XY','XZ','YZ','XYZ'):rr[f'{v}_nll']=sum(r[f'{v}_nll']*r['weight'] for r in z)/den
    for v in ('XY','XZ','YZ'):
     for b in PB:rr[f'{v}_coverage_{100*b:g}pct']=sum(r[f'{v}_hit_{100*b:g}pct']*r['weight'] for r in z)/den
    for b in VB:rr[f'XYZ_coverage_{100*b:g}pct']=sum(r[f'XYZ_hit_{100*b:g}pct']*r['weight'] for r in z)/den
    for b in FIX:rr[f'XYZ_coverage_{int(b)}m3']=sum(r[f'XYZ_hit_{int(b)}m3']*r['weight'] for r in z)/den
    metrics.append(rr)
 # 固定案例索引与紧凑图：三方法×三投影；条件曲线单页。
 selected=[]
 for x in candidate_select:
  if x not in selected:selected.append(x)
 selected=selected[:3];case_dates=list(dict.fromkeys(['2020-03-29','2022-09-25','2023-09-10','2023-04-17']+[d for d,_ in selected]));figindex=[]
 for date in case_dates:
  if not all((date,n) in fields_case for n in METHODS):continue
  fig,ax=plt.subplots(3,3,figsize=(14,11),layout='constrained')
  for col,n in enumerate(METHODS):
   for row,(v,k,extent) in enumerate([('XY',0,(data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1])),('XZ',1,(data.x_edges[0],data.x_edges[-1],ze[0],ze[-1])),('YZ',2,(data.y_edges[0],data.y_edges[-1],ze[0],ze[-1]))]):
    ax[row,col].imshow(fields_case[(date,n)][k],origin='lower',extent=extent,aspect='auto' if row else 'equal',cmap='magma',interpolation='nearest');ax[row,col].set_title(f'{n} {v}')
    for e in case_events.get(date,[]):
     sr=str(e[5]);x,y,z,_=coords[sr];xx,yy=(x,y) if v=='XY' else (x,z) if v=='XZ' else (y,z);ax[row,col].scatter(xx,yy,marker='x',s=50,c='cyan' if e[0]==2 else 'lime',linewidths=1.5)
  fig.suptitle(f'{date} common C+D 3D field marginals (no smoothing)');stem=f'{date}_three_views';fig.savefig(FIG/f'{stem}.png',dpi=160);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig);figindex.append({'date':date,'kind':'three_views','png':f'figures/{stem}.png','pdf':f'figures/{stem}.pdf'})
  if case_events.get(date):
   e=case_events[date][0];sr=str(e[5]);z,y,x=e[1:4];truez=coords[sr][2];fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
   for n in METHODS:
    p=fields_case[(date,n)][3][:,y,x];p=p/p.sum();ax.plot((ze[:-1]+ze[1:])/2,p,label=n)
   ax.axvline(truez,color='black',label=f'true Z, source_row={sr}');ax.axvspan(truez-10,truez+10,color='grey',alpha=.2,label='true Z ±10 m');ax.set(xlabel='Z (m)',ylabel='conditional probability / Z cell',title=f'{date} p(Z | true X,Y)');ax.legend();stem=f'{date}_conditional_Z';fig.savefig(FIG/f'{stem}.png',dpi=160);fig.savefig(FIG/f'{stem}.pdf');plt.close(fig);figindex.append({'date':date,'kind':'conditional_Z','png':f'figures/{stem}.png','pdf':f'figures/{stem}.pdf'})
 write('event_projection_diagnostics.csv',rows);write('conditional_axis_summary.csv',cond);write('projection_metrics.csv',metrics);write('cross_view_patterns.csv',patterns);write('figure_index.csv',figindex)
 after={str(p):sha(p) for p in protected};checks={'status':'completed_and_stopped','cache_chunks':len(cache_files),'cache_and_weights_unchanged':before==after,'source_sha256':data.metadata['source_sha256'],'events_unique':len(event_keys),'rows':len(rows),'event_counts':dict(Counter(r['split']+'_'+r['level'] for r in rows if r['model']=='candidate')),'head_forward_samples':head_samples,'v2_backbone_forward_days':0,'training_runs':0,'mass_identity_max_abs':masserr,'nll_identity_max_abs':nllerr,'candidate_xy5_hit_xyz500k_miss':sum(r['model']=='candidate' and r['split']=='evaluation' and r['XY_hit_5pct']==1 and r['XYZ_hit_500000m3']==0 for r in rows)};dump('numeric_checks.json',checks);dump('protocol.json',{'source':'24 read-only finalize caches','methods':METHODS,'primary':'all 175 validation/evaluation C+D raw events; C/D separate','projections':'all marginalised from same pXYZ','budgets':{'projection_area_fraction':PB,'xyz_volume_fraction':VB,'xyz_fixed_m3':FIX},'head_forward_only_on_cached_u':True,'v2_backbone_forward_days':0,'training_runs':0});dump('cache_manifest.json',{'parent':str(PARENT.relative_to(ROOT)),'files':[{'path':str(p.relative_to(ROOT)),'sha256':before[str(p)]} for p in protected]});dump('runtime.json',{'status':'completed_and_stopped','seconds':time.perf_counter()-t0,'device':'CPU cached-u head and streaming NumPy XYZ','head_forward_samples':head_samples})
 ev=[r for r in metrics if r['split']=='evaluation' and r['level']=='C+D'];lk={r['model']:r for r in ev};pat=next(r for r in patterns if r['split']=='evaluation' and r['model']=='candidate' and r['level']=='C+D');cz=[r for r in cond if r['split']=='evaluation' and r['model']=='candidate' and r['axis']=='Z|XY'];lines=['# 同一CD事件跨三投影与三维定位：冻结缓存逐事件核验','',f"状态：`completed_and_stopped`。validation/evaluation全部C+D={len(event_keys)}条（36/139），三方法共{len(rows)}行；训练0、v2主干前向0，仅缓存u小头前向{head_samples}样本。",'', '## 后期全部C+D','', '|方法|XY NLL|XZ NLL|YZ NLL|XYZ NLL|XY/XZ/YZ 5%覆盖|500k m³覆盖|','|---|---:|---:|---:|---:|---:|---:|']
 for n in METHODS:
  r=lk[n];lines.append(f"|{n}|{r['XY_nll']:.4f}|{r['XZ_nll']:.4f}|{r['YZ_nll']:.4f}|{r['XYZ_nll']:.4f}|{r['XY_coverage_5pct']:.3f}/{r['XZ_coverage_5pct']:.3f}/{r['YZ_coverage_5pct']:.3f}|{r['XYZ_coverage_500000m3']:.3f}|")
 lines+=['','## 直接回答',f"- candidate后期5%三投影模式：000/001/010/011/100/101/110/111/边界={pat['000']}/{pat['001']}/{pat['010']}/{pat['011']}/{pat['100']}/{pat['101']}/{pat['110']}/{pat['111']}/{pat['fractional']}。因此同一事件确有一个投影命中、另一个漏点；这来自共同三维场的边缘积分，不是三张互不一致的网络图。",f"- candidate后期XY 5%命中但XYZ 500k m³漏点={checks['candidate_xy5_hit_xyz500k_miss']}；面积与体积预算不等价，不能把这些全部称为高度错误。",f"- candidate后期真实XY柱Z条件±10m质量中位数={np.median([r['mass_10m'] for r in cz]):.4f}，密度峰Z误差中位数={np.median([r['density_peak_distance'] for r in cz]):.2f}m。X|YZ、Y|XZ与Z|XY完整分项见表，水平和高度不可混称。",'- candidate相对v2的主要变化在XY残差；逐能级冻结高度头未重训，但C/D XY混合改变CD条件高度。具体改善/恶化须结合projection_metrics与逐事件表，不以单个5m格概率判错层。','', '## 数值与边界',f"- 共同场/投影质量最大误差={masserr:.3g}；三种NLL条件恒等式最大误差={nllerr:.3g}。所有投影从同一pXYZ求和。",'- 三个投影热点可能来自不同三维峰，不能把独立投影峰坐标拼成预测事件。后期是已查看历史回顾；Z绝对基准、监测完整性、未知地质继续pending。','- 旧缓存、权重和既有结果SHA不变；完成后停止。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump('completion.json',checks);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False))
if __name__=='__main__':main()