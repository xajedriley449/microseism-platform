"""PA-P匹配冻结评价；不训练。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,torch
from xy_clean_legacy_protocol import *
from xy_segment_distance_ablation import finite_segment_distance,endpoint_group
from xy_grid_ab_reference import fixed_area_selection,rectangle_distance
from run_xy_distance_aux_supervision import OUT,CK,PARENT,TITLE,TASK,PLAN,dump,write
SEEDS=(42,43,44);EXACT=4246.5/32528;B=(.01,.025,.05,.10,.20,EXACT);FIXED=('2022-09-25','2023-04-17','2023-06-09','2023-09-10');FIG=OUT/'figures';CACHE=OUT/'prediction_cache';EDGES=np.array([0,20,50,100,200,np.inf]);LAB=['[0,20)','[20,50)','[50,100)','[100,200)','[200,inf)']
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 t=time.perf_counter();complete=json.loads((OUT/'training_complete.json').read_text());assert complete['new_formal_training_runs']==3 and all(r['training_complete'] for r in complete['runs']);FIG.mkdir(exist_ok=True);CACHE.mkdir(exist_ok=True)
 deps=[PARENT/'prediction_cache/fields.npz',PARENT/'event_diagnostics.csv',PARENT/'completion.json',ROOT/'data/source/events_local.csv',ROOT/'config/domain.json',ROOT/'data/reference/mining_positions_calibrated.csv'];before={str(p.relative_to(ROOT)):sha(p) for p in deps}
 data=load_history_data();frames,_,_=history_frames(data);ps,_,_=build_mining_conditions(data);old=np.load(PARENT/'prediction_cache/fields.npz');ids=list(map(int,old['ids']));pos={i:j for j,i in enumerate(ids)};x=torch.as_tensor(frames,device='cuda');c=torch.as_tensor(ps,device='cuda');la=torch.zeros(data.areas.shape,device='cuda');fields={}
 for s in SEEDS:
  q=torch.load(CK/f'PA_seed{s}_best.pt',map_location='cpu',weights_only=False);m=XYModel(True);m.load_state_dict(q['state_dict']);m.cuda().eval();a=[]
  with torch.inference_mode():
   for k in range(0,len(ids),16):
    ii=torch.as_tensor(ids[k:k+16],device='cuda');off=torch.arange(-9,0,device='cuda')
    with torch.autocast('cuda',dtype=torch.float16):a.append(m(x[ii[:,None]+off],la,c[ii]).exp().cpu().numpy().astype(np.float32))
  fields[f'PA{s}']=np.concatenate(a)
 np.savez_compressed(CACHE/'fields.npz',ids=np.array(ids),**fields)
 face={r['source_day']:r for r in rows(ROOT/'data/reference/mining_positions_calibrated.csv')};ev=[];curve=[];margin=[]
 for sp in ('validation','evaluation'):
  for i in valid_days(data,sp):
   j=pos[i];fr=face.get(str(data.days[i]));ok=bool(fr and fr['chainage_status']=='reported_valid' and fr.get('interpolated','0') not in ('1','true'));u=float(fr['face_u_m']) if fr else 0;lo=float(fr['v_min_m']) if fr else 0;hi=float(fr['v_max_m']) if fr else 0
   yc=(data.y_edges[:-1]+data.y_edges[1:])/2;xc=(data.x_edges[:-1]+data.x_edges[1:])/2;Y,X=np.meshgrid(yc,xc,indexing='ij');dist=finite_segment_distance(X,Y,u,lo,hi) if ok else np.full_like(X,np.nan);band=np.searchsorted(EDGES,dist,side='right')-1 if ok else None
   obs=np.zeros(5,int)
   for e in data.events[i]:
    if e[0]>=2 and ok:obs[np.searchsorted(EDGES,finite_segment_distance(e[4],e[5],u,lo,hi),side='right')-1]+=1
   for s in SEEDS:
    for meth,p in [('P',old[f'P{s}'][j]),('PA',fields[f'PA{s}'][j])]:
     for frac in np.linspace(.0025,1,100):
      mask=fixed_area_selection(p,float(frac))[0];hits=sum(mask[e[1],e[2]] for e in data.events[i] if e[0]>=2);curve.append({'split':sp,'date':data.days[i],'method':meth,'seed':s,'fraction':frac,'cells':int(mask.sum()),'area_m2':int(mask.sum()*25),'hits':int(hits),'events':int(data.counts[i,2:4].sum())})
     if ok:
      mass=np.array([p[band==k].sum() for k in range(5)])
      for k in range(5):margin.append({'split':sp,'date':data.days[i],'method':meth,'seed':s,'band':LAB[k],'predicted_mass':mass[k],'observed_count':obs[k],'event_weight':obs.sum()})
     for e in data.events[i]:
      if e[0]<2:continue
      g=endpoint_group(e[4],e[5],u,lo,hi,ok);base={'split':sp,'date':data.days[i],'month':str(data.days[i])[:7],'source_row':e[3],'level':'ABCD'[e[0]],'method':meth,'seed':s,'group':g,'nll':-np.log(max(float(p[e[1],e[2]]),1e-300))}
      for b in B:
       mask=fixed_area_selection(p,b)[0];ev.append({**base,'budget':b,'cells':int(mask.sum()),'area_m2':int(mask.sum()*25),'hit':int(mask[e[1],e[2]]),'distance_m':rectangle_distance(e[4],e[5],mask,data.x_edges,data.y_edges)})
 write(OUT/'event_diagnostics.csv',ev);write(OUT/'coverage_curve_daily.csv',curve);write(OUT/'relative_distance_margins.csv',margin)
 metrics=[]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   for meth in ('P','PA'):
    for b in B:
     q=[r for r in ev if r['split']==sp and r['seed']==s and r['method']==meth and r['budget']==b];h=np.array([r['hit'] for r in q]);d=np.array([r['distance_m'] for r in q]);metrics.append({'split':sp,'method':meth,'seed':s,'group':'all','budget':b,'area_m2':q[0]['area_m2'],'events':len(q),'nll':np.mean([r['nll'] for r in q]),'coverage':h.mean(),'hits':h.sum(),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90)})
    for group in ('endpoint_inside','endpoint_outside','geometry_invalid'):
     q=[r for r in ev if r['split']==sp and r['seed']==s and r['method']==meth and r['budget']==.05 and r['group']==group]
     if q:
      h=np.array([r['hit'] for r in q]);d=np.array([r['distance_m'] for r in q]);metrics.append({'split':sp,'method':meth,'seed':s,'group':group,'budget':.05,'area_m2':q[0]['area_m2'],'events':len(q),'nll':np.mean([r['nll'] for r in q]),'coverage':h.mean(),'hits':h.sum(),'distance_mean_m':d.mean(),'distance_median_m':np.median(d),'distance_p90_m':np.percentile(d,90)})
 write(OUT/'metrics.csv',metrics)
 summary=[]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   for key in ('nll','coverage','distance_mean_m','distance_p90_m'):
    a=next(r for r in metrics if r['split']==sp and r['seed']==s and r['method']=='P' and r['group']=='all' and r['budget']==.05);b=next(r for r in metrics if r['split']==sp and r['seed']==s and r['method']=='PA' and r['group']=='all' and r['budget']==.05);summary.append({'split':sp,'seed':s,'metric':key,'P':a[key],'PA':b[key],'PA_minus_P':float(b[key])-float(a[key])})
 write(OUT/'paired_summary.csv',summary)
 # 固定5%逐seed配对救回/损失、月份贡献与共同月份bootstrap（1000次，seed42抽样）。
 rescue=[];months=[];interval=[]
 split_months={'validation':[f'2022-{m:02d}' for m in range(1,13)],'evaluation':[f'{y}-{m:02d}' for y,m in [(2023,m) for m in range(1,13)]+[(2024,1)]]}
 for sp in ('validation','evaluation'):
  draws=np.random.default_rng(42).integers(0,len(split_months[sp]),size=(1000,len(split_months[sp])))
  for s in SEEDS:
   pp=[r for r in ev if r['split']==sp and r['seed']==s and r['method']=='P' and r['budget']==.05];aa=[r for r in ev if r['split']==sp and r['seed']==s and r['method']=='PA' and r['budget']==.05];pk={(r['source_row'],r['date']):r for r in pp};ak={(r['source_row'],r['date']):r for r in aa};assert pk.keys()==ak.keys()
   for k in pk:
    p,a=pk[k],ak[k];rescue.append({'split':sp,'seed':s,'date':p['date'],'month':p['month'],'source_row':p['source_row'],'P_hit':p['hit'],'PA_hit':a['hit'],'rescue':int(not p['hit'] and a['hit']),'loss':int(p['hit'] and not a['hit'])})
   for mo in split_months[sp]:
    q=[k for k in pk if pk[k]['month']==mo];months.append({'split':sp,'seed':s,'month':mo,'events':len(q),'nll_delta':sum(ak[k]['nll']-pk[k]['nll'] for k in q),'hit_delta':sum(ak[k]['hit']-pk[k]['hit'] for k in q),'distance_delta':sum(ak[k]['distance_m']-pk[k]['distance_m'] for k in q)})
   vals={z:[] for z in ('nll','coverage','distance_mean_m','distance_p90_m')}
   for dr in draws:
    keys=[k for j in dr for k in pk if pk[k]['month']==split_months[sp][j]]
    if not keys:continue
    vals['nll'].append(np.mean([ak[k]['nll']-pk[k]['nll'] for k in keys]));vals['coverage'].append(np.mean([ak[k]['hit']-pk[k]['hit'] for k in keys]));vals['distance_mean_m'].append(np.mean([ak[k]['distance_m']-pk[k]['distance_m'] for k in keys]));vals['distance_p90_m'].append(np.percentile([ak[k]['distance_m'] for k in keys],90)-np.percentile([pk[k]['distance_m'] for k in keys],90))
   for z,v in vals.items():interval.append({'split':sp,'seed':s,'metric':z,'PA_minus_P':np.mean(v),'lower_2_5':np.percentile(v,2.5),'upper_97_5':np.percentile(v,97.5),'replicates':len(v),'draw_seed':42})
 write(OUT/'paired_rescue_loss.csv',rescue);write(OUT/'month_contributions.csv',months);write(OUT/'paired_intervals.csv',interval)
 ms=[]
 for sp in ('validation','evaluation'):
  for s in SEEDS:
   for meth in ('P','PA'):
    for lab in LAB:
     q=[r for r in margin if r['split']==sp and r['seed']==s and r['method']==meth and r['band']==lab];w=np.array([r['event_weight'] for r in q]);p=np.array([r['predicted_mass'] for r in q]);o=np.array([r['observed_count'] for r in q]);ms.append({'split':sp,'seed':s,'method':meth,'band':lab,'predicted':np.average(p,weights=w),'observed':o.sum()/w.sum(),'bias':np.average(p,weights=w)-o.sum()/w.sum()})
 write(OUT/'relative_distance_summary.csv',ms)
 # 静态图：两期曲线、指标、距离偏差、训练曲线。
 idx=[]
 def save(fig,n,d):
  for e in ('png','pdf'):fig.savefig(FIG/f'{n}.{e}',dpi=170,bbox_inches='tight')
  plt.close(fig);idx.append({'figure':n,'description':d})
 fig,ax=plt.subplots(1,2,figsize=(11,4))
 for k,sp in enumerate(('validation','evaluation')):
  for meth in ('P','PA'):
   vv=[]
   for f in sorted({r['fraction'] for r in curve if r['fraction']<=.20}):
    ss=[sum(r['hits'] for r in curve if r['split']==sp and r['method']==meth and r['seed']==s and r['fraction']==f)/sum(r['events'] for r in curve if r['split']==sp and r['method']==meth and r['seed']==s and r['fraction']==f) for s in SEEDS];vv.append((f,np.mean(ss),min(ss),max(ss)))
   ax[k].plot([z[0]*100 for z in vv],[z[1] for z in vv],label=meth);ax[k].fill_between([z[0]*100 for z in vv],[z[2] for z in vv],[z[3] for z in vv],alpha=.15)
  ax[k].set_title(sp);ax[k].set_xlabel('area %');ax[k].set_ylabel('coverage');ax[k].legend()
 save(fig,'coverage_curves_two_periods','两期0-20%面积覆盖，三seed均值/范围')
 fig,ax=plt.subplots(1,2,figsize=(11,4))
 for k,sp in enumerate(('validation','evaluation')):
  for meth in ('P','PA'):
   vv=[]
   for f in sorted({r['fraction'] for r in curve}):
    ss=[sum(r['hits'] for r in curve if r['split']==sp and r['method']==meth and r['seed']==s and r['fraction']==f)/sum(r['events'] for r in curve if r['split']==sp and r['method']==meth and r['seed']==s and r['fraction']==f) for s in SEEDS];vv.append((f,np.mean(ss),min(ss),max(ss)))
   ax[k].plot([z[0]*100 for z in vv],[z[1] for z in vv],label=meth);ax[k].fill_between([z[0]*100 for z in vv],[z[2] for z in vv],[z[3] for z in vv],alpha=.15)
  ax[k].set_title(sp);ax[k].set_xlabel('area %');ax[k].set_ylabel('coverage');ax[k].legend()
 save(fig,'coverage_curves_full','两期0-100%面积覆盖附图')
 fig,ax=plt.subplots(1,2,figsize=(10,4));keys=('nll','coverage')
 for k,key in enumerate(keys):
  q=[r for r in summary if r['split']=='evaluation' and r['metric']==key];ax[k].bar(np.arange(3)-.18,[r['P'] for r in q],.36,label='P');ax[k].bar(np.arange(3)+.18,[r['PA'] for r in q],.36,label='PA');ax[k].set_xticks(range(3),SEEDS);ax[k].set_title(key);ax[k].legend()
 save(fig,'evaluation_primary_metrics','evaluation 5% NLL与覆盖')
 fig,ax=plt.subplots(1,2,figsize=(12,4),sharey=True)
 for k,sp in enumerate(('validation','evaluation')):
  for meth in ('P','PA'):
   q=[r for r in ms if r['split']==sp and r['seed']==42 and r['method']==meth];ax[k].plot(LAB,[r['predicted'] for r in q],marker='o',label=meth)
  q=[r for r in ms if r['split']==sp and r['seed']==42 and r['method']=='P'];ax[k].plot(LAB,[r['observed'] for r in q],'k--',label='observed');ax[k].tick_params(axis='x',rotation=25);ax[k].set_title(sp)
 ax[1].legend();save(fig,'relative_distance_bias','seed42相对距离边缘偏差')
 fig,ax=plt.subplots(figsize=(7,4))
 for s in SEEDS:
  q=rows(OUT/f'PA_seed{s}_training_history.csv');ax.plot([int(r['epoch']) for r in q],[float(r['validation_xy']) for r in q],label=f'PA{s}')
 ax.legend();ax.set_xlabel('epoch');ax.set_ylabel('validation XY NLL');save(fig,'training_curves','PA三seed训练曲线')
 for ds in FIXED:
  i=int(np.where(data.days==ds)[0][0]);j=pos[i];fr=face.get(ds);fig,ax=plt.subplots(1,2,figsize=(10,4));arr=(old['P42'][j],fields['PA42'][j]);v=max(x.max() for x in arr)
  for k,(name,p) in enumerate(zip(('P42','PA42'),arr)):
   ax[k].imshow(p,origin='lower',extent=[data.x_edges[0],data.x_edges[-1],data.y_edges[0],data.y_edges[-1]],vmin=0,vmax=v,interpolation='nearest');mask=fixed_area_selection(p,.05)[0];ax[k].contour((data.x_edges[:-1]+data.x_edges[1:])/2,(data.y_edges[:-1]+data.y_edges[1:])/2,mask,levels=[.5],colors='r',linewidths=.6);ee=[e for e in data.events[i] if e[0]>=2];ax[k].scatter([e[4] for e in ee],[e[5] for e in ee],c='cyan',marker='x');
   if fr:ax[k].plot([float(fr['face_u_m'])]*2,[float(fr['v_min_m']),float(fr['v_max_m'])],'w-',lw=1)
   ax[k].set_title(name+' '+ds)
  save(fig,'spatial_'+ds,'预固定日seed42 P/PA、5%选区、原始CD点与代理线段')
 write(OUT/'figure_index.csv',idx)
 # 改善判定：三seedevaluation的50-100欠配与>200高配绝对偏差。
 improve=[]
 for s in SEEDS:
  for lab in ('[50,100)','[200,inf)'):
   p=next(r for r in ms if r['split']=='evaluation' and r['seed']==s and r['method']=='P' and r['band']==lab);q=next(r for r in ms if r['split']=='evaluation' and r['seed']==s and r['method']=='PA' and r['band']==lab);improve.append({'seed':s,'band':lab,'P_abs_bias':abs(p['bias']),'PA_abs_bias':abs(q['bias']),'improved':int(abs(q['bias'])<abs(p['bias']))})
 write(OUT/'distance_bias_improvement.csv',improve);after={str(p.relative_to(ROOT)):sha(p) for p in deps};unchanged=before==after
 lines=['# '+TITLE,'','原P的20通道、7697参数、逐seed初态、训练排列与验证XY NLL选模保持不变；唯一训练变量为增加固定权重0.5的五距离带辅助损失。旧P只读复用，未重训。','','## 训练','']+[f"- PA{r['seed']}: best epoch {r['selected_epoch']}, last {r['last_epoch']}, {r['optimizer_steps']} steps" for r in complete['runs']]+['','## 结果读取','','主结论以 `paired_summary.csv` 的逐seed两期原始XY NLL、覆盖与选区距离为准；距离带偏差仅为辅助诊断，不等同于XY预测改善。','辅助精确面积固定4246格=106,150m²；主5%为1626格=40,650m²。','','## 结论边界','','两期面积—覆盖、NLL、选区距离、端点内/外/无效分项见CSV与静态图。日位置仍是未测量验证、发布时间未知的CAD校准代理；evaluation已反复开发。无论是否改善，本分支到此停止，不调0.5、不换分箱、不组合PS。']
 (OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8');numeric={'status':'passed','new_training_runs':3,'old_P_training_runs':0,'events':175,'probability_mass_max_error':max(abs(v.sum()-1) for a in fields.values() for v in a),'event_rows':len(ev),'curve_rows':len(curve),'old_dependencies_unchanged':unchanged,'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf')))};dump(OUT/'numeric_checks.json',numeric);dump(OUT/'runtime_summary.json',{'finalize_seconds':time.perf_counter()-t,'gpu':torch.cuda.get_device_name(0),'new_training_runs':3});dump(OUT/'completion.json',{'status':'completed_and_stopped','task_id':TASK,'title':TITLE,'plan_hash':PLAN,'result_directory':'results/'+TASK,'new_training_runs':3,'old_P_training_runs':0,'runs':complete['runs'],'old_dependencies_unchanged':unchanged,'distance_bias_improved_checks':sum(r['improved'] for r in improve),'distance_bias_checks':len(improve)})
 files=sorted(p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in files)+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','improved':sum(r['improved'] for r in improve),'checks':len(improve)}))
if __name__=='__main__':main()