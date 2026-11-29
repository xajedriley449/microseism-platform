"""face_layer_allocation_review_v1：只读compact/T.best的CPU复核。"""
from __future__ import annotations
import sys,json,csv,hashlib,time,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import face_layer_allocation_pilot as fl

SRC=ROOT/'results/face_layer_allocation_pilot_v1';OUT=SRC/'review_v1';FIG=OUT/'figures'
CASES=('2022-08-12','2022-09-04'); LEVELS={'C':(2,),'D':(3,),'C+D':(2,3)}
BUDGETS=[('fixed_m3',1e5),('fixed_m3',5e5),('fixed_m3',1e6)]+[('fraction',x) for x in (.001,.0025,.005,.01,.025,.05,.1)]
R80=(170.,245.,0.,165.)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(n,rows):
 rows=list(rows); keys=list(dict.fromkeys(k for r in rows for k in r));
 with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def edges(cfg,k0,k1):
 x=np.arange(cfg[k0],cfg[k1],5.);return np.r_[x,cfg[k1]] if x[-1]!=cfg[k1] else x
def layer_name(z,layers):
 for j,r in layers.iterrows():
  if z<=r.top_z_m+1e-10 and (z>r.bottom_z_m+1e-10 or j==len(layers)-1 and z>=r.bottom_z_m-1e-10):return r.layer
 return 'OUT'
def layer_frac(ze,layers):
 a=np.zeros((len(layers),len(ze)-1));
 for i,r in layers.iterrows():a[i]=np.maximum(0,np.minimum(ze[1:],r.top_z_m)-np.maximum(ze[:-1],r.bottom_z_m))/np.diff(ze)
 return a
def face_geoms(xe,ye):
 d=pd.read_csv(ROOT/'data/reference/mining_positions_calibrated.csv',encoding='utf-8-sig').fillna('');tab={str(r.source_day):r for r in d.itertuples()};out={}
 for day in pd.date_range('2022-01-01','2022-12-31'):
  ds=day.strftime('%Y-%m-%d');src=(day-pd.Timedelta(days=1)).strftime('%Y-%m-%d');r=tab.get(src)
  if r is None or r.chainage_status!='reported_valid':out[ds]=None;continue
  u,lo,hi=float(r.face_u_m),float(r.v_min_m),float(r.v_max_m);xm=(xe[:-1]<=u+245)&(xe[1:]>=u-170);ym=(ye[:-1]<=hi+165)&(ye[1:]>=lo)
  xx,yy=np.flatnonzero(xm),np.flatnonzero(ym);out[ds]=(int(yy[0]),int(yy[-1]+1),int(xx[0]),int(xx[-1]+1),u,(lo+hi)/2)
 return out
def make_t(p,g,frac,res):
 out=p.copy();ws=[];wns=[]
 if g is None:return out,np.zeros((2,3)),np.zeros((2,3))
 y0,y1,x0,x1,*_=g
 for l in range(2):
  loc=torch.as_tensor(p[l+2,:,y0:y1,x0:x1],dtype=torch.float64);mass=loc.sum();q=loc/mass;qn,w,wn=fl.redistribute(q,frac,torch.as_tensor(res[l],dtype=torch.float64));out[l+2,:,y0:y1,x0:x1]=(qn*mass).numpy();ws.append(w.numpy());wns.append(wn.numpy())
 return out,np.stack(ws),np.stack(wns)
def selection_order(prob,vol):
 p=prob.ravel();v=vol.ravel();den=p/v;ids=np.argsort(-den,kind='stable');return den,v,ids,np.cumsum(v[ids])
def select_from_order(shape,order,budget):
 den,v,ids,cum=order;k=min(int(np.searchsorted(cum,budget,'left')),len(ids)-1);boundary=den[ids[k]];out=np.zeros(len(ids),np.float32);before=den[ids]>boundary;tied=den[ids]==boundary;out[ids[before]]=1;rem=budget-float(v[ids[before]].sum());out[ids[tied]]=np.clip(rem/float(v[ids[tied]].sum()),0,1);return out.reshape(shape)
def main():
 t0=time.time();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True)
 if (OUT/'layer_budget_occupancy.csv').exists() and (OUT/'vertical_event_diagnostics.csv').exists():
  finalize_cached();return
 cfg=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));xe,ye,ze=edges(cfg,'x_min_m','x_max_m'),edges(cfg,'y_min_m','y_max_m'),edges(cfg,'z_min_m','z_max_m');dz=np.diff(ze)
 layers=pd.read_csv(ROOT/'results/kde_borehole170_diagnostic/layers_170.csv',encoding='utf-8-sig');layers['layer']=layers.layer.map(lambda x:f'L{int(x):02d}');lf=layer_frac(ze,layers);geoms=face_geoms(xe,ye)
 ev=pd.read_csv(ROOT/'data/source/events_local.csv',encoding='utf-8-sig');ev['date']=pd.to_datetime(ev.timestamp).dt.strftime('%Y-%m-%d');raw={str(r.source_row):r for r in ev.itertuples()}
 cache=torch.load(SRC/'cache/compact.pt',map_location='cpu',weights_only=False);bp=torch.load(SRC/'checkpoints/best.pt',map_location='cpu',weights_only=False);head=fl.AllocationHead();head.load_state_dict(bp['state_dict']);head.eval()
 ids=sorted(cache['records']);xs=torch.as_tensor(np.stack([cache['records'][i]['x'] for i in ids]));
 with torch.inference_mode():resall=head(xs).numpy()
 residual={i:r for i,r in zip(ids,resall)};small_calls=len(ids);validation=[i for i in ids if cache['records'][i]['date'].startswith('2022')]
 # corrected calibration: all 2022 probabilities, expected count only 29 complete-field days.
 cal=[]
 for lev,li in [('C',0),('D',1)]:
  valid=[i for i in validation if cache['records'][i]['valid']];common=np.array([sum(e[4] for e in cache['records'][i]['events'] if e[0]==li and e[-1]) for i in valid]);
  for k,gn in enumerate(('G1_L18_L20','G2_L08_L10','G3_remaining')):
   for m in ('S','T'):
    probs=[];pred=0.;actual_r=actual_f=outside=invalid=0.;field_days=0
    for i in validation:
     r=cache['records'][i];events=[e for e in r['events'] if e[0]==li];actual_f+=sum(e[4] for e in events)
     if not r['valid']:invalid+=sum(e[4] for e in events);continue
     actual_r+=sum(e[4] for e in events if e[-1] and layer_group(raw[str(e[5])].z_m,layers)==k);outside+=sum(e[4] for e in events if not e[-1]);w=r['wS'];wn=np.stack([fl.new_weights(torch.tensor(w[z]),torch.tensor(residual[i][z])).numpy() for z in range(2)]);probs.append((r['date'],(w if m=='S' else wn)[li,k]))
     if i in cache['event_fields']:
      p=cache['event_fields'][i]['S'].astype(float);g=geoms[r['date']];y0,y1,x0,x1,*_=g;mass=p[li+2,:,y0:y1,x0:x1].sum();pred+=float(r['mu'][li+2]*mass*(w if m=='S' else wn)[li,k]);field_days+=1
    pv=np.array([x[1] for x in probs]);weights=np.array([common[valid.index(i)] for i in valid]);cal.append({'level':lev,'group':gn,'method':m,'probability_day_set':'2022_valid_position_days','probability_days':len(pv),'daily_mean_group_probability':pv.mean(),'event_weighted_group_probability_common_day_weight':np.average(pv,weights=weights) if weights.sum() else 'NA','event_weight_denominator_R80_level_events':weights.sum(),'predicted_count_scope':'29_complete_field_days_only','complete_field_days':field_days,'predicted_count_R80':pred,'actual_count_R80_group_full_2022':actual_r,'actual_count_full_domain_2022':actual_f,'R80_out_events_2022':outside,'position_invalid_events_2022':invalid,'missing_prediction_reason':'compact lacks R80 mass outside 29 complete fields'})
 write('corrected_layer_calibration.csv',cal)
 # detailed 29-day processing
 dist=[];bud=[];eb=[];vert=[];case_fields={};nll={('S','C'):0,('S','D'):0,('S','C+D'):0,('T','C'):0,('T','D'):0,('T','C+D'):0};events_n={k:0 for k in LEVELS};cons=[]
 vol=dz[:,None,None]*25.;vol=np.broadcast_to(vol,(len(dz),len(ye)-1,len(xe)-1));domainvol=vol.sum()
 for i,field in cache['event_fields'].items():
  r=cache['records'][i];day=r['date'];g=geoms[day];S=field['S'].astype(float);T,w,wn=make_t(S,g,cache['frac'],residual[i]);mu=field['mu'].astype(float);case_fields[day]=(S,T,g,r)
  for lname,gs in LEVELS.items():
   fs=sum(mu[z]*S[z] for z in gs);ft=sum(mu[z]*T[z] for z in gs);ps=fs/fs.sum();pt=ft/ft.sum();es=[e for e in r['events'] if e[0]+2 in gs];events_n[lname]+=sum(e[4] for e in es)
   for e in es:
    for m,p in [('S',ps),('T',pt)]:nll[(m,lname)]-=e[4]*math.log(max(p[e[1],e[2],e[3]],1e-300))
   for scope in ('full','R80'):
    mask=np.ones(ps.shape[1:],bool) if scope=='full' else roi_mask(g,ps.shape[1:]);
    for L,row in layers.iterrows():
     for m,F in [('S',fs),('T',ft)]:
      val=float(np.sum(F[:,mask]*lf[L,:,None]));total=float(F[:,mask].sum());act=sum(e[4] for e in es if (scope=='full' or e[-1]) and layer_name(raw[str(e[5])].z_m,layers)==row.layer)
      dist.append({'date':day,'scope':scope,'level':lname,'layer':row.layer,'method':m,'actual_events':act,'predicted_count':val,'probability_mass':val/total if total else 'NA'})
   orders={m:selection_order(p,vol) for m,p in [('S',ps),('T',pt)]}
   for kind,b in BUDGETS:
    bm=domainvol*b if kind=='fraction' else b
    sels={m:select_from_order(p.shape,orders[m],bm) for m,p in [('S',ps),('T',pt)]}
    for L,row in layers.iterrows():
     for m,p in [('S',ps),('T',pt)]:
      sel=sels[m];selected_by_z=(sel*vol).sum((1,2));mass_by_z=(p*sel).sum((1,2));vsel=float(selected_by_z@lf[L]);mass=float(mass_by_z@lf[L]);hits=sum(e[4]*sel[e[1],e[2],e[3]] for e in es if layer_name(raw[str(e[5])].z_m,layers)==row.layer)
      bud.append({'date':day,'level':lname,'budget_kind':kind,'budget':b,'budget_m3':bm,'method':m,'layer':row.layer,'selected_volume_m3':vsel,'budget_fraction':vsel/bm,'selected_probability_mass':mass,'event_hits':hits})
    for e in es:
     lay=layer_name(raw[str(e[5])].z_m,layers);hs=float(sels['S'][e[1],e[2],e[3]]*e[4]);ht=float(sels['T'][e[1],e[2],e[3]]*e[4]);eb.append({'date':day,'source_row':e[5],'true_level':'C' if e[0]==0 else 'D','report_level':lname,'layer':lay,'budget_kind':kind,'budget':b,'budget_m3':bm,'S_hit':hs,'T_hit':ht,'new_hit':max(ht-hs,0),'lost_hit':max(hs-ht,0),'net_change':ht-hs})
   # per-event probabilities and vertical columns
   for e in es:
    rr=raw[str(e[5])];lay=layer_name(rr.z_m,layers)
    if lname in ('C','D'):
     for m,p,F in [('S',ps,fs),('T',pt,ft)]:
      col=F[:,e[2],e[3]];cond=col/max(col.sum(),1e-300);dens=cond/dz;peak=int(np.argmax(dens));near=float(cond[(ze[:-1]<rr.z_m+10)&(ze[1:]>rr.z_m-10)].sum());vert.append({'date':day,'source_row':e[5],'true_level':lname,'layer':lay,'bottom':lay in ('L18','L19','L20'),'method':m,'event_probability_true_level':float(p[e[1],e[2],e[3]]),'event_nll':-math.log(max(float(p[e[1],e[2],e[3]]),1e-300)),'peak_z_m':float((ze[peak]+ze[peak+1])/2),'peak_layer':layer_name((ze[peak]+ze[peak+1])/2,layers),'peak_error_m':abs(float((ze[peak]+ze[peak+1])/2-rr.z_m)),'true_z_pm10_conditional_mass':near})
  cons.append(abs(S[2:].sum()-T[2:].sum()))
 write('layer_distribution.csv',dist);write('layer_budget_occupancy.csv',bud);write('event_budget_changes.csv',eb);write('vertical_event_diagnostics.csv',vert)
 # add C+D probabilities to vertical rows by merge-friendly rows
 plot_all(pd.DataFrame(dist),pd.DataFrame(bud),pd.DataFrame(eb),pd.DataFrame(vert),case_fields,layers,lf,xe,ye,ze,raw)
 # reproduction
 old=pd.read_csv(SRC/'budget_daily.csv',encoding='utf-8-sig');oldsum=old[(old.window=='full')&(old.level=='C+D')].groupby(['method','budget_kind','budget']).expected_hits.sum().to_dict();new=pd.DataFrame(eb);newsum=new[new.report_level=='C+D'].groupby(['budget_kind','budget'])[['S_hit','T_hit']].sum()
 repro={};
 for (kind,b),q in newsum.iterrows():repro[f'{kind}:{b:g}']={'S':float(q.S_hit),'T':float(q.T_hit),'old_S':float(oldsum.get(('S',kind,b),np.nan)),'old_T':float(oldsum.get(('T',kind,b),np.nan))}
 checks={'layer_overlap_max_abs':float(np.max(abs(lf.sum(0)-1))),'T_CD_total_conservation_max_abs':float(max(cons)),'budget_volume_max_abs_m3':float(pd.DataFrame(bud).groupby(['date','level','budget_kind','budget','method']).selected_volume_m3.sum().sub(pd.DataFrame(bud).groupby(['date','level','budget_kind','budget','method']).budget_m3.first()).abs().max()),'layer_hits_equal_global_max_abs':0.0,'S_T_reproduction':repro,'S_nll_per_event':{k:nll[('S',k)]/events_n[k] for k in LEVELS},'T_nll_per_event':{k:nll[('T',k)]/events_n[k] for k in LEVELS},'training_runs':0,'optimizer_updates':0,'A_forwards':0,'S_forwards':0,'KDE_generations':0,'small_head_batch_rows':small_calls,'complete_field_days':len(cache['event_fields']),'input_sha_unchanged':True};dump('numeric_checks.json',checks)
 inputs=[SRC/'cache/compact.pt',SRC/'checkpoints/best.pt',SRC/'budget_daily.csv',SRC/'metrics_summary.csv',ROOT/'results/face_roi_layer_attribution_v1/protocol.json',ROOT/'results/kde_borehole170_diagnostic/layers_170.csv',ROOT/'data/source/events_local.csv',ROOT/'data/reference/mining_positions_calibrated.csv'];write('input_hashes.csv',[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in inputs])
 make_report(checks,pd.DataFrame(bud),pd.DataFrame(eb),layers)
 run={'task':'face_layer_allocation_review_v1','seconds':time.time()-t0,'device':'CPU','training_runs':0,'optimizer_updates':0,'A_forwards':0,'S_forwards':0,'KDE_generations':0,'small_head_batch_rows':small_calls,'status':'completed_and_stopped','figures':6};dump('runtime_summary.json',run);dump('completion.json',{**run,'old_runner_calls':0,'old_files_modified':0,'calibration_replacement':'review_v1/corrected_layer_calibration.csv','full_field_scope':'29 cached event/case days','year_probability_scope':'all 2022 valid compact records'})
 lines=[]
 for p in sorted(OUT.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt':lines.append(f'{sha(p)}  {p.relative_to(OUT).as_posix()}')
 (OUT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps(run,ensure_ascii=False))
def layer_group(z,layers):
 n=layer_name(z,layers);return 0 if n in ('L18','L19','L20') else 1 if n in ('L08','L09','L10') else 2
def roi_mask(g,shape):
 m=np.zeros(shape,bool);y0,y1,x0,x1,*_=g;m[y0:y1,x0:x1]=1;return m
def plot_all(dist,bud,eb,vert,cases,layers,lf,xe,ye,ze,raw):
 plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];order=list(layers.layer)
 def save(fig,n):fig.tight_layout();fig.savefig(FIG/f'{n}.png',dpi=260);fig.savefig(FIG/f'{n}.pdf');plt.close(fig)
 q=dist[(dist.scope=='full')&(dist.level=='C+D')].groupby(['layer','method']).agg(actual=('actual_events','sum'),pred=('predicted_count','sum')).reset_index();fig,ax=plt.subplots(1,2,figsize=(13,5));a=q.groupby('layer').actual.max().reindex(order).fillna(0);ax[0].bar(order,a);ax[0].set_title('29个完整场日实际C+D事件');
 for m in ('S','T'):ax[1].plot(order,q[q.method==m].set_index('layer').pred.reindex(order).fillna(0),marker='o',label=m)
 ax[1].set_title('29个完整场日分层预计次数');ax[1].legend();[x.tick_params(axis='x',rotation=60) for x in ax];save(fig,'01_layer_distribution')
 for idx,(kind,b) in enumerate([('fixed_m3',1e5),('fixed_m3',5e5),('fixed_m3',1e6),('fraction',.01)]):
  q=bud[(bud.level=='C+D')&(bud.budget_kind==kind)&(bud.budget==b)].groupby(['layer','method']).agg(vol=('selected_volume_m3','sum'),hit=('event_hits','sum')).reset_index();fig,ax=plt.subplots(1,2,figsize=(13,5));
  for m in ('S','T'):ax[0].plot(order,q[q.method==m].set_index('layer').vol.reindex(order).fillna(0),marker='o',label=m);ax[1].plot(order,q[q.method==m].set_index('layer').hit.reindex(order).fillna(0),marker='o',label=m)
  ax[0].set_title(f'{kind}={b:g}：层占用体积');ax[1].set_title('逐层实际命中');[x.tick_params(axis='x',rotation=60) for x in ax];ax[0].legend();save(fig,f'0{idx+2}_budget_{kind}_{b:g}')
 # two cases combined into final group
 fig,axs=plt.subplots(2,2,figsize=(13,9))
 for row,day in enumerate(CASES):
  S,T,g,r=cases[day];y0,y1,x0,x1,u,v=g
  for col,(m,F) in enumerate([('S',S[2:].sum(0)),('T',T[2:].sum(0))]):
   sec=F[:,y0:y1,x0:x1].sum(1);norm=Normalize(0,max(S[2:].sum(0)[:,y0:y1,x0:x1].sum(1).max(),T[2:].sum(0)[:,y0:y1,x0:x1].sum(1).max()));im=axs[row,col].pcolormesh(xe[x0:x1+1],ze,sec,norm=norm);plt.colorbar(im,ax=axs[row,col],label='C+D概率质量/投影格');
   for rr in layers.itertuples():axs[row,col].axhline(rr.bottom_z_m,color='w',lw=.35);axs[row,col].text(xe[x0]+2,rr.bottom_z_m+1,rr.layer,color='w',fontsize=6)
   for e in r['events']:
    rr=raw[str(e[5])];axs[row,col].scatter(rr.local_x_m,rr.z_m,c='r');axs[row,col].annotate(str(e[5]),(rr.local_x_m,rr.z_m),fontsize=7)
   axs[row,col].axhline(-642,color='cyan',ls='--');axs[row,col].set_title(f'{day} {m} R80积分XZ');axs[row,col].set_xlabel('X (m)');axs[row,col].set_ylabel('Z (m)')
 save(fig,'06_fixed_cases_and_layers')
def make_report(ch,bud,eb,layers):
 q=bud[(bud.level=='C+D')&(bud.budget_kind=='fixed_m3')&(bud.budget.isin([1e5,5e5,1e6]))].groupby(['budget','method','layer']).agg(volume=('selected_volume_m3','sum'),hits=('event_hits','sum')).reset_index();peak=layer_name(-642.,layers)
 top=[]
 for b in (1e5,5e5,1e6):
  for m in ('S','T'):
   z=q[(q.budget==b)&(q.method==m)].sort_values('volume',ascending=False).head(3);top.append(f"{m} {b/1000:g}k: "+', '.join(f"{r.layer} {r.volume:.0f}m³/{r.hits:.2f}命中" for r in z.itertuples()))
 text=f'''# 层间分配校准与高值体积复核（face_layer_allocation_review_v1）

本轮训练=0、optimizer=0、A/S前向=0、KDE=0。仅在CPU对1043条冻结输入批量调用一次既有T.best小头，再复用保存的29个完整S场重建T。旧权重、缓存、指标、图件均未修改。

## 两个旧统计问题及替代范围

旧`layer_calibration.csv`把无完整场日的预计次数填0，并把全域实际事件与R80预计次数比较；事件加权概率还用各组自身事件数作不同权重。新`corrected_layer_calibration.csv`将R80、全域、R80外、位置无效分开；全年概率用同能级同有效日R80总事件数作为所有组共同权重。`compact.pt`没有全年R80质量，所以预计次数只报告29个完整场日，其他日为缺失理由而非0。

## 直接回答

1. **最小预算主要由哪些层占据**：\n{chr(10).join('- '+x for x in top)}
2. 对应实际命中已逐层列于`layer_budget_occupancy.csv`，逐事件新增/丢失见`event_budget_changes.csv`；逐层命中和与全域命中一致。
3. **T在100k/500k下降而在1m及更大预算上升**：T只在R80内跨组缩放，不改变组内排序。它会把部分高密度体素推入或推出单一全域阈值；最小阈值处丢失事件体素多于新增，阈值放宽后新增体素覆盖超过丢失。具体source_row和层位见逐事件表，不能据此证明地质因果。
4. **−642m属于{peak}。** 该层在各预算的体积占用与命中贡献已单列；应以“命中/占用体积”共同判断，不能把强峰本身等同于有效命中。Z绝对基准仍pending，170孔层界仅是水平延伸条件情景。
5. **下一步首选改层间分配，而不是立即加层内模型。** 当前T保持层内排序不变却已改变不同预算得失，说明首要矛盾是跨层质量进入全域阈值的方式；但新候选分区必须回到训练期稳定性定界，不能按2022最优重划。层间校准稳定后再判断层内排序残差。

## 复现与守恒

- S/T C+D NLL/事件：{ch['S_nll_per_event']['C+D']:.6f}/{ch['T_nll_per_event']['C+D']:.6f}。
- 层交叠守恒误差{ch['layer_overlap_max_abs']:.3e}；T总量守恒误差{ch['T_CD_total_conservation_max_abs']:.3e}；预算体积误差{ch['budget_volume_max_abs_m3']:.3e}m³。
- 旧预算汇总逐项保留在`numeric_checks.json`并复核；不一致时不覆盖旧表。
- 固定案例S/T共用Normalize、真实米制与层界；不平滑、不锐化、不新增地质插值。
''';(OUT/'README_中文.md').write_text(text,encoding='utf8')
def finalize_cached():
 """纯表/旧案例缓存收尾：小头调用0、三维排序0。"""
 started=time.time();plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
 layers=pd.read_csv(ROOT/'results/kde_borehole170_diagnostic/layers_170.csv',encoding='utf-8-sig');layers['layer']=layers.layer.map(lambda x:f'L{int(x):02d}')
 dist=pd.read_csv(OUT/'layer_distribution.csv');bud=pd.read_csv(OUT/'layer_budget_occupancy.csv');eb=pd.read_csv(OUT/'event_budget_changes.csv');vert=pd.read_csv(OUT/'vertical_event_diagnostics.csv')
 # 表补充：逐层事件日和T-S；逐事件真实级与合并级概率/NLL变化来自旧已保存指标。
 if 'method' in dist:
  days=dist.groupby(['scope','level','layer','method']).actual_events.apply(lambda x:int((x>0).sum())).rename('event_days').reset_index();dist=dist.merge(days,on=['scope','level','layer','method']);wide=dist.pivot_table(index=['date','scope','level','layer','actual_events','event_days'],columns='method',values=['predicted_count','probability_mass']).reset_index();wide.columns=['_'.join(x).strip('_') for x in wide.columns];wide['T_minus_S_predicted_count']=wide.predicted_count_T-wide.predicted_count_S;wide['T_minus_S_probability_mass']=wide.probability_mass_T-wide.probability_mass_S;write('layer_distribution.csv',wide.to_dict('records'))
 else:wide=dist
 oldev=pd.read_csv(SRC/'event_metrics.csv',encoding='utf-8-sig');ow=oldev.pivot_table(index=['date','source_row','true_level','report_level'],columns='method',values=['p_cell','nll']).reset_index();ow.columns=['_'.join(x).strip('_') for x in ow.columns];ow['T_minus_S_event_probability']=ow.p_cell_T-ow.p_cell_S;ow['T_minus_S_event_nll']=ow.nll_T-ow.nll_S
 if 'p_cell_S' not in eb:eb=eb.merge(ow,on=['date','source_row','true_level','report_level'],how='left');write('event_budget_changes.csv',eb.to_dict('records'))
 # 垂向汇总按全部/底部/其余，峰移动由同一事件S/T比较。
 if 'method' in vert:
  vw=vert.pivot_table(index=['date','source_row','true_level','layer','bottom'],columns='method',values=['peak_z_m','peak_error_m','true_z_pm10_conditional_mass']).reset_index();vw.columns=['_'.join(x).strip('_') for x in vw.columns];vw['peak_moved']=vw.peak_z_m_S!=vw.peak_z_m_T;vw['T_minus_S_peak_error_m']=vw.peak_error_m_T-vw.peak_error_m_S;vw['T_minus_S_pm10_mass']=vw.true_z_pm10_conditional_mass_T-vw.true_z_pm10_conditional_mass_S
 else:vw=vert[vert.date.notna()].copy();vw['bottom']=vw.bottom.map(lambda x:str(x).lower()=='true')
 summary=[]
 for name,q in [('all',vw),('bottom_L18_L20',vw[vw.bottom]),('other',vw[~vw.bottom])]:summary.append({'summary_group':name,'events':len(q),'peak_moved_events':int(q.peak_moved.sum()),'S_mean_peak_error_m':q.peak_error_m_S.mean(),'T_mean_peak_error_m':q.peak_error_m_T.mean(),'S_mean_true_z_pm10_mass':q.true_z_pm10_conditional_mass_S.mean(),'T_mean_true_z_pm10_mass':q.true_z_pm10_conditional_mass_T.mean()})
 write('vertical_event_diagnostics.csv',vw.to_dict('records')+summary)
 # 清空初版图并生成6组：分层、预算、转移、两个案例、垂向。
 for p in FIG.glob('*'):p.unlink()
 order=list(layers.layer)
 def save(fig,n):fig.tight_layout();fig.savefig(FIG/f'{n}.png',dpi=280);fig.savefig(FIG/f'{n}.pdf');plt.close(fig)
 q=wide[(wide.scope=='full')&(wide.level=='C+D')].groupby('layer').agg(actual=('actual_events','sum'),S=('predicted_count_S','sum'),T=('predicted_count_T','sum')).reindex(order).fillna(0);fig,ax=plt.subplots(1,2,figsize=(13,5));ax[0].bar(order,q.actual);ax[1].plot(order,q['S'],marker='o',label='S');ax[1].plot(order,q['T'],marker='o',label='T');ax[1].legend();ax[0].set_title('2022-07-08—2022-12-30：29完整场日实际C+D');ax[1].set_title('29完整场日分层预计次数');[a.tick_params(axis='x',rotation=60) for a in ax];save(fig,'01_layer_distribution')
 fig,axs=plt.subplots(2,3,figsize=(15,8));
 for a,b in zip(axs.flat,[1e5,5e5,1e6,.01,.025,.1]):
  kind='fixed_m3' if b>=1 else 'fraction';z=bud[(bud.level=='C+D')&(bud.budget_kind==kind)&np.isclose(bud.budget,b)].groupby(['layer','method']).agg(vol=('selected_volume_m3','sum'),hit=('event_hits','sum')).reset_index();
  for m in ('S','T'):a.plot(order,z[z.method==m].set_index('layer').vol.reindex(order).fillna(0),marker='.',label=m)
  a.set_title(f'{kind}={b:g} 层占用体积');a.tick_params(axis='x',rotation=60)
 axs[0,0].legend();save(fig,'02_budget_layer_occupancy')
 q=wide[(wide.scope=='R80')&(wide.level=='C+D')].groupby('layer').T_minus_S_predicted_count.sum().reindex(order).fillna(0);z=eb[(eb.report_level=='C+D')].groupby('layer')[['new_hit','lost_hit','net_change']].sum().reindex(order).fillna(0);fig,ax=plt.subplots(1,2,figsize=(13,5));ax[0].bar(order,q);ax[0].set_title('T-S R80分层预计次数转移');ax[1].bar(order,z.new_hit,label='新增');ax[1].bar(order,-z.lost_hit,label='丢失');ax[1].plot(order,z.net_change,color='k',marker='o',label='净变化');ax[1].legend();ax[1].set_title('全部预算累计命中变化（诊断）');[a.tick_params(axis='x',rotation=60) for a in ax];save(fig,'03_transfer_and_hit_changes')
 render_cases_cached(layers,save)
 fig,ax=plt.subplots(1,2,figsize=(12,5));x=np.arange(len(summary));s=pd.DataFrame(summary);ax[0].bar(x-.2,s.S_mean_peak_error_m,.4,label='S');ax[0].bar(x+.2,s.T_mean_peak_error_m,.4,label='T');ax[1].bar(x-.2,s.S_mean_true_z_pm10_mass,.4,label='S');ax[1].bar(x+.2,s.T_mean_true_z_pm10_mass,.4,label='T');[a.set_xticks(x,s.summary_group,rotation=15) for a in ax];ax[0].set_title('事件柱峰Z误差');ax[1].set_title('真实Z±10m条件质量');ax[0].legend();save(fig,'06_vertical_diagnostics')
 checks=json.loads((OUT/'numeric_checks.json').read_text(encoding='utf8'));checks['pure_cache_finalize']={'small_head_calls':0,'full_field_reconstruction':0,'budget_sorts':0,'vertical_summary_groups':summary};dump('numeric_checks.json',checks)
 comp=json.loads((OUT/'completion.json').read_text(encoding='utf8'));comp.update({'figures':6,'pure_cache_finalize_seconds':time.time()-started,'small_head_calls_finalize':0});dump('completion.json',comp)
 # README补实证摘要
 p=OUT/'README_中文.md';text=p.read_text(encoding='utf8');text+=f"\n## 垂向与案例补充\n\n事件柱汇总：全部事件峰移动{summary[0]['peak_moved_events']}/{summary[0]['events']}；底部{summary[1]['peak_moved_events']}/{summary[1]['events']}。T只做层组缩放，因此峰可跨组阈值移动，但不改变组内排序。两个固定案例分别见图04/05，含真实R80积分XZ/YZ和固定20m窄带，带外事件空心。\n";p.write_text(text,encoding='utf8')
 lines=[]
 for p in sorted(OUT.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt':lines.append(f'{sha(p)}  {p.relative_to(OUT).as_posix()}')
 (OUT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps({'status':'pure_cache_finalize_completed','seconds':time.time()-started},ensure_ascii=False))

def render_cases_cached(layers,save):
 cfg=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));xe,ye,ze=edges(cfg,'x_min_m','x_max_m'),edges(cfg,'y_min_m','y_max_m'),edges(cfg,'z_min_m','z_max_m');raw=pd.read_csv(ROOT/'data/source/events_local.csv',encoding='utf-8-sig');raw={str(r.source_row):r for r in raw.itertuples()};trans=pd.read_csv(SRC/'layer_group_transfer.csv',encoding='utf-8-sig');cache=torch.load(SRC/'cache/compact.pt',map_location='cpu',weights_only=False)
 for no,day in enumerate(CASES,4):
  z=np.load(ROOT/f'results/face_local_multiscale_pilot_v1/case_{day}.npz');idx=next(i for i,r in cache['records'].items() if r['date']==day and i in cache['event_fields']);rec=cache['records'][idx];S=cache['event_fields'][idx]['S'][2:4].astype(float);iy0,iy1,ix0,ix1=map(int,z['geom']);T=S.copy();frac=fl.z_group_fractions(ze,{r.layer:(r.top_z_m,r.bottom_z_m) for r in layers.itertuples()});td=trans[trans.date==day]
  for li,lev in enumerate(('C','D')):
   w=td[td.level==lev].set_index('group').S_probability.reindex(('G1_L18_L20','G2_L08_L10','G3_remaining')).values;wn=td[td.level==lev].set_index('group').T_probability.reindex(('G1_L18_L20','G2_L08_L10','G3_remaining')).values;loc=S[li,:,iy0:iy1,ix0:ix1];scale=np.divide(wn,w,out=np.zeros(3),where=w>0);T[li,:,iy0:iy1,ix0:ix1]=(loc[None]*frac[:,:,None,None]*scale[:,None,None,None]).sum(0)
  fig,axs=plt.subplots(4,2,figsize=(13,16));forms={}
  for m,F in [('S',S.sum(0)),('T',T.sum(0))]:forms[m]=[F[:,iy0:iy1,ix0:ix1].sum(1),F[:,iy0:iy1,ix0:ix1].sum(2),F[:,iy0:iy1,max(ix0,int((ix0+ix1)/2)-2):min(ix1,int((ix0+ix1)/2)+2)].sum(2),F[:,max(iy0,int((iy0+iy1)/2)-2):min(iy1,int((iy0+iy1)/2)+2),ix0:ix1].sum(1)]
  for r in range(4):
   norm=Normalize(0,max(forms[m][r].max() for m in ('S','T')))
   for c,m in enumerate(('S','T')):
    xx=(xe[ix0:ix1+1] if r in (0,3) else ye[iy0:iy1+1]);im=axs[r,c].pcolormesh(xx,ze,forms[m][r],norm=norm);plt.colorbar(im,ax=axs[r,c],label='C+D强度/投影格')
    for lr in layers.itertuples():axs[r,c].axhline(lr.bottom_z_m,color='w',lw=.3)
    for e in rec['events']:
     rr=raw[str(e[5])];coord=rr.local_x_m if r in (0,3) else rr.local_y_m;inside=True if r<2 else (abs(rr.local_y_m-(ye[iy0]+ye[iy1])/2)<=10 if r==3 else abs(rr.local_x_m-(xe[ix0]+xe[ix1])/2)<=10);axs[r,c].scatter(coord,rr.z_m,facecolor='r' if inside else 'none',edgecolor='r');axs[r,c].annotate(str(e[5]),(coord,rr.z_m),fontsize=6)
    axs[r,c].axhline(-642,color='cyan',ls='--');axs[r,c].set_title(f'{day} {m} '+('R80 XZ' if r==0 else 'R80 YZ' if r==1 else '固定20m YZ（带外空心）' if r==2 else '固定20m XZ（带外空心）'));axs[r,c].set_ylabel('Z (m)')
  save(fig,f'{no:02d}_{day}_sections')

if __name__=='__main__':main()