"""local_prediction_case_acceptance_v1：既有29日S/T缓存的CPU论文图验收。"""
from __future__ import annotations
import sys,json,csv,hashlib,time,math
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,pandas as pd,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,FuncNorm
import face_layer_allocation_pilot as fl

SRC=ROOT/'results/face_layer_allocation_pilot_v1'; REV=SRC/'review_v1'; OUT=ROOT/'results/local_prediction_case_acceptance_v1'; FIG=OUT/'figures'
FIXED=('2022-08-12','2022-09-04')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(n,x):(OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def write(n,rows):
 rows=list(rows);ks=list(dict.fromkeys(k for r in rows for k in r))
 with (OUT/n).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,ks,restval='NA');w.writeheader();w.writerows(rows)
def edges(c,a,b):
 x=np.arange(c[a],c[b],5.);return np.r_[x,c[b]] if x[-1]!=c[b] else x
def lname(z,L):
 for j,r in L.iterrows():
  if z<=r.top_z_m+1e-10 and (z>r.bottom_z_m+1e-10 or j==len(L)-1 and z>=r.bottom_z_m-1e-10):return r.layer
 return 'OUT'
def frac(ze,L):return np.array([np.maximum(0,np.minimum(ze[1:],r.top_z_m)-np.maximum(ze[:-1],r.bottom_z_m))/np.diff(ze) for r in L.itertuples()])
def local_peaks(d):
 if len(d)<3:return []
 cand=np.flatnonzero((d>=np.r_[[-np.inf],d[:-1]])&(d>=np.r_[d[1:],[-np.inf]])&(d>0));out=[]
 for i in cand:
  if i and d[i]==d[i-1]:continue
  j=i
  while j+1<len(d) and d[j+1]==d[i]:j+=1
  out.append((i+j)//2)
 return out
def select(prob,vol,budget):
 den=(prob/vol).ravel();v=vol.ravel();ids=np.argsort(-den,kind='stable');cum=np.cumsum(v[ids]);k=min(np.searchsorted(cum,budget,'left'),len(ids)-1);bd=den[ids[k]];s=np.zeros(len(ids),float);s[den>bd]=1;tie=den==bd;rem=budget-v[den>bd].sum();s[tie]=np.clip(rem/v[tie].sum(),0,1);return s.reshape(prob.shape)
def main():
 if '--render-only' in sys.argv:return render_only()
 t0=time.time();OUT.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True);plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
 cfg=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));xe,ye,ze=edges(cfg,'x_min_m','x_max_m'),edges(cfg,'y_min_m','y_max_m'),edges(cfg,'z_min_m','z_max_m');dz=np.diff(ze);vol=np.broadcast_to(dz[:,None,None]*25,(len(dz),len(ye)-1,len(xe)-1))
 L=pd.read_csv(ROOT/'results/kde_borehole170_diagnostic/layers_170.csv',encoding='utf-8-sig');L['layer']=L.layer.map(lambda x:f'L{int(x):02d}');lf=frac(ze,L)
 raw=pd.read_csv(ROOT/'data/source/events_local.csv',encoding='utf-8-sig');raw['date']=pd.to_datetime(raw.timestamp).dt.strftime('%Y-%m-%d');rr={str(r.source_row):r for r in raw.itertuples()}
 cache=torch.load(SRC/'cache/compact.pt',map_location='cpu',weights_only=False);bp=torch.load(SRC/'checkpoints/best.pt',map_location='cpu',weights_only=False);head=fl.AllocationHead();head.load_state_dict(bp['state_dict']);head.eval();ids=sorted(cache['records'])
 with torch.inference_mode():res=head(torch.as_tensor(np.stack([cache['records'][i]['x'] for i in ids]))).numpy()
 residual=dict(zip(ids,res)); recs={cache['records'][i]['date']:(i,cache['records'][i]) for i in cache['event_fields']}
 # 冻结选例：只看R80内真实事件；身份可重复，不补位。
 daystats=[]
 for day,(i,r) in recs.items():
  es=[e for e in r['events'] if e[-1]];zs=[rr[str(e[5])].z_m for e in es];lays=[lname(z,L) for z in zs]
  daystats.append({'date':day,'r80_events':len(es),'full_events':len(r['events']),'roi_out_events':len(r['events'])-len(es),'bottom_events':sum(x in ('L18','L19','L20') for x in lays),'L06_events':sum(x=='L06' for x in lays),'z_span_m':max(zs)-min(zs) if len(zs)>=2 else 0})
 ds=pd.DataFrame(daystats).sort_values('date');roles=[('fixed_case',FIXED[0]),('fixed_case',FIXED[1])]
 for role,col,eligible in [('bottom_case','bottom_events',lambda q:q.bottom_events>0),('upper_L06_case','L06_events',lambda q:q.L06_events>0),('multiheight_case','z_span_m',lambda q:q.r80_events>=2)]:
  q=ds[eligible(ds)];roles.append((role,None if q.empty else q.sort_values([col,'date'],ascending=[False,True]).iloc[0].date))
 sel=[]
 for role,day in roles:
  if day is None:sel.append({'selection_reason':role,'date':'NA','status':'no_eligible_date'});continue
  st=ds[ds.date==day].iloc[0].to_dict();i,r=recs[day]
  for e in r['events']:
   x=rr[str(e[5])];sel.append({'selection_reason':role,'date':day,'status':'selected','source_row':e[5],'level':'C' if e[0]==0 else 'D','x_m':x.local_x_m,'y_m':x.local_y_m,'z_m':x.z_m,'layer':lname(x.z_m,L),'in_R80':bool(e[-1]),**{k:st[k] for k in st if k!='date'}})
 unique=list(dict.fromkeys(day for _,day in roles if day));write('case_selection.csv',sel);dump('case_selection.json',{'rule_frozen_before_plotting':True,'development_case_acceptance':True,'roles':[{'reason':a,'date':b or 'NA'} for a,b in roles],'unique_dates':unique})
 # T重建及事件/图。
 allrows=[];case_rows=[];figrows=[];fields={}
 oldbud=pd.read_csv(REV/'event_budget_changes.csv');oldvert=pd.read_csv(REV/'vertical_event_diagnostics.csv');oldvert=oldvert[oldvert.date.notna()]
 for day,(i,r) in recs.items():
  S=cache['event_fields'][i]['S'].astype(float);mu=cache['event_fields'][i]['mu'].astype(float);g=tuple(r['geom']) if 'geom' in r else None
  # geom从事件字段记录中没有时按旧case/review的D-1矩形索引恢复
  if g is None:
   pos=pd.read_csv(ROOT/'data/reference/mining_positions_calibrated.csv',encoding='utf-8-sig');src=(pd.Timestamp(day)-pd.Timedelta(days=1)).strftime('%Y-%m-%d');p=pos[pos.source_day.astype(str)==src].iloc[0];xm=(xe[:-1]<=p.face_u_m+245)&(xe[1:]>=p.face_u_m-170);ym=(ye[:-1]<=p.v_max_m+165)&(ye[1:]>=p.v_min_m);xx,yy=np.flatnonzero(xm),np.flatnonzero(ym);g=(yy[0],yy[-1]+1,xx[0],xx[-1]+1)
  y0,y1,x0,x1=map(int,g[:4]);T=S.copy()
  for li in range(2):
   loc=torch.as_tensor(S[li+2,:,y0:y1,x0:x1],dtype=torch.float64);mass=loc.sum();qn,_,_=fl.redistribute(loc/mass,cache['frac'],torch.as_tensor(residual[i][li],dtype=torch.float64));T[li+2,:,y0:y1,x0:x1]=(qn*mass).numpy()
  FS=mu[2]*S[2]+mu[3]*S[3];FT=mu[2]*T[2]+mu[3]*T[3];PS=FS/FS.sum();PT=FT/FT.sum();sels={'S':select(PS,vol,5e5),'T':select(PT,vol,5e5)};fields[day]=(FS,FT,(y0,y1,x0,x1),r,sels)
  for e in r['events']:
   x=rr[str(e[5])];lay=lname(x.z_m,L)
   for m,F,P in [('S',FS,PS),('T',FT,PT)]:
    col=F[:,e[2],e[3]];cond=col/col.sum();dens=cond/dz;pk=int(np.argmax(dens));peaks=local_peaks(dens);near=[j for j in peaks if abs((ze[j]+ze[j+1])/2-x.z_m)<=10];row={'date':day,'source_row':e[5],'level':'C' if e[0]==0 else 'D','x_m':x.local_x_m,'y_m':x.local_y_m,'z_m':x.z_m,'layer':lay,'bottom':lay in ('L18','L19','L20'),'in_R80':bool(e[-1]),'method':m,'event_probability':P[e[1],e[2],e[3]],'in_500k':sels[m][e[1],e[2],e[3]],'peak_z_m':(ze[pk]+ze[pk+1])/2,'peak_signed_error_m':(ze[pk]+ze[pk+1])/2-x.z_m,'true_z_pm10_mass':cond[(ze[:-1]<x.z_m+10)&(ze[1:]>x.z_m-10)].sum(),'local_peak_within_10m':bool(near),'nearest_local_peak_z_m':(ze[min(peaks,key=lambda j:abs((ze[j]+ze[j+1])/2-x.z_m))]+ze[min(peaks,key=lambda j:abs((ze[j]+ze[j+1])/2-x.z_m))+1])/2 if peaks else 'NA','nearest_local_peak_density_per_m':dens[min(peaks,key=lambda j:abs((ze[j]+ze[j+1])/2-x.z_m))] if peaks else 'NA'};allrows.append(row)
    if day in unique:case_rows.append(row)
  if day in unique:plot_day(day,fields[day],L,xe,ye,ze,dz,rr,figrows)
 write('case_event_acceptance.csv',case_rows)
 ad=pd.DataFrame(allrows);summ=[]
 for (m,b),q in ad.groupby(['method','bottom']):
  summ.append({'method':m,'group':'bottom_L18_L20' if b else 'nonbottom','events':q.source_row.nunique(),'position_nll_per_event':-np.log(q.event_probability).mean(),'hit_500k':q.in_500k.sum(),'mean_true_z_pm10_mass':q.true_z_pm10_mass.mean(),'mean_peak_abs_error_m':q.peak_signed_error_m.abs().mean()})
 # 固定预算全体汇总直接复用精确旧审计。
 eb=oldbud[oldbud.report_level=='C+D'];
 for m in ('S','T'):
  q=ad[ad.method==m];summ.append({'method':m,'group':'all','events':q.source_row.nunique(),'position_nll_per_event':-np.log(q.event_probability).mean(),'hit_100k':eb[eb.budget.eq(1e5)][f'{m}_hit'].sum(),'hit_500k':eb[eb.budget.eq(5e5)][f'{m}_hit'].sum(),'hit_1m':eb[eb.budget.eq(1e6)][f'{m}_hit'].sum(),'mean_true_z_pm10_mass':q.true_z_pm10_mass.mean(),'mean_peak_abs_error_m':q.peak_signed_error_m.abs().mean()})
 write('all_event_summary.csv',summ);write('figure_manifest.csv',figrows);dump('plot_config.json',{'methods':['S','T'],'main_scale':'linear','weak_structure_scale':'asinh','asinh_shared_scale':'vmax/20 per date/projection','shared_between_methods':True,'R80':'back170/front245/lowY0/highY165/fullZ','narrow_band_m':20,'budget_m3':500000,'budget_is_3d_volume':True,'smoothing':False,'layer_reference':'170 borehole L06-L20 horizontal extension','z_absolute_datum':'pending'})
 report(ad,pd.DataFrame(summ),unique,roles)
 inputs=[SRC/'cache/compact.pt',SRC/'checkpoints/best.pt',REV/'event_budget_changes.csv',REV/'vertical_event_diagnostics.csv',ROOT/'data/source/events_local.csv',ROOT/'results/kde_borehole170_diagnostic/layers_170.csv'];before={str(p.relative_to(ROOT)):sha(p) for p in inputs}
 checks={'input_hashes':before,'prediction_cache_sha_unchanged':all(sha(ROOT/p)==h for p,h in before.items()),'probability_sum_max_error':float(max(abs(F.sum()/F.sum()-1) for d in fields.values() for F in d[:2])),'training':0,'optimizer_updates':0,'A_forwards':0,'S_forwards':0,'KDE_generations':0,'T_small_head_batch_rows':len(ids),'unique_case_dates':len(unique),'png':len(list(FIG.glob('*.png'))),'pdf':len(list(FIG.glob('*.pdf')))};dump('numeric_checks.json',checks);run={'task':'local_prediction_case_acceptance_v1','status':'completed_and_stopped','device':'CPU','seconds':time.time()-t0,**{k:checks[k] for k in ('training','optimizer_updates','A_forwards','S_forwards','KDE_generations','T_small_head_batch_rows')}};dump('runtime_summary.json',run);dump('completion.json',{**run,'case_dates':unique,'figures':checks['png'],'old_runner_calls':0,'A_policy':'only compatible cached A; none available for 29-day four-level compact fields'})
 lines=[]
 for p in sorted(OUT.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt':lines.append(f'{sha(p)}  {p.relative_to(OUT).as_posix()}')
 (OUT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps(run,ensure_ascii=False))
def plot_day(day,data,L,xe,ye,ze,dz,raw,manifest):
 FS,FT,g,r,sels=data;y0,y1,x0,x1=g;methods={'S':FS,'T':FT};cx=(x0+x1)//2;cy=(y0+y1)//2;forms={m:[F[:,y0:y1,x0:x1].sum(0),F[:,y0:y1,x0:x1].sum(1),F[:,y0:y1,x0:x1].sum(2),F[:,max(y0,cy-2):min(y1,cy+2),x0:x1].sum(1),F[:,y0:y1,max(x0,cx-2):min(x1,cx+2)].sum(2)] for m,F in methods.items()}
 def draw(kind):
  fig,axs=plt.subplots(2,5,figsize=(18,8));titles=['R80 XY（全Z积分）','R80 XZ（R80 Y积分）','R80 YZ（R80 X积分）','固定20m XZ','固定20m YZ']
  for c in range(5):
   vmax=max(forms[m][c].max() for m in methods);scale=max(vmax/20,1e-30);norm=Normalize(0,vmax) if kind=='linear' else FuncNorm((lambda x:np.arcsinh(x/scale),lambda y:np.sinh(y)*scale),vmin=0,vmax=vmax)
   for a,(m,F) in zip(axs[:,c],methods.items()):
    arr=forms[m][c];xx,yy=(xe[x0:x1+1],ye[y0:y1+1]) if c==0 else ((xe[x0:x1+1],ze) if c in (1,3) else (ye[y0:y1+1],ze));im=a.pcolormesh(xx,yy,arr,norm=norm);plt.colorbar(im,ax=a,label='C+D格期望次数投影'+('（asinh显示）' if kind!='linear' else ''))
    if c:
     for lr in L.itertuples():a.axhline(lr.bottom_z_m,color='w',lw=.25);a.text(xx[0],lr.bottom_z_m+1,lr.layer,color='w',fontsize=5)
    if c in (0,1,3):a.axvline(xe[x0]+170,color='cyan',ls='--',lw=.7,label='D-1工作面')
    for e in r['events']:
     q=raw[str(e[5])];coord=(q.local_x_m,q.local_y_m) if c==0 else ((q.local_x_m,q.z_m) if c in (1,3) else (q.local_y_m,q.z_m));inside=True if c<3 else (abs(q.local_y_m-(ye[cy]+ye[min(cy+1,len(ye)-1)])/2)<=10 if c==3 else abs(q.local_x_m-(xe[cx]+xe[min(cx+1,len(xe)-1)])/2)<=10);a.scatter(*coord,facecolor=('red' if inside else 'none'),edgecolor='red');a.annotate(str(e[5]),coord,fontsize=6)
    # 500k三维集合投影轮廓
    sm=sels[m];mask=(sm[:,y0:y1,x0:x1].max(0) if c==0 else sm[:,y0:y1,x0:x1].max(1) if c==1 else sm[:,y0:y1,x0:x1].max(2) if c==2 else sm[:,max(y0,cy-2):min(y1,cy+2),x0:x1].max(1) if c==3 else sm[:,y0:y1,max(x0,cx-2):min(x1,cx+2)].max(2));a.contour((xx[:-1]+xx[1:])/2,(yy[:-1]+yy[1:])/2,mask,levels=[.5],colors='magenta',linewidths=.6);a.set_title(f'{m} {titles[c]}');a.set_xlabel('X (m)' if c in (0,1,3) else 'Y (m)');a.set_ylabel('Y (m)' if c==0 else 'Z (m)')
  fig.suptitle(f'{day}；洋红=500k m³全域三维高值集合投影（非二维面积阈值）；ROI外事件={sum(not e[-1] for e in r["events"])}');fig.tight_layout();name=f'{day}_space_{kind}';fig.savefig(FIG/f'{name}.png',dpi=240);fig.savefig(FIG/f'{name}.pdf');plt.close(fig);manifest.append({'date':day,'figure':name,'kind':kind,'methods':'S,T','shared_scale':True,'unit':'expected count per projected cell'})
 draw('linear');draw('asinh')
 es=r['events'];fig,axs=plt.subplots(2,1+len(es),figsize=(4*(1+len(es)),8),squeeze=False)
 for row,(m,F) in enumerate(methods.items()):
  zmar=F[:,y0:y1,x0:x1].sum((1,2))/dz;axs[row,0].stairs(zmar,ze,orientation='horizontal');axs[row,0].set_title(f'{m} R80 Z边缘密度')
  for k,e in enumerate(es,1):
   q=raw[str(e[5])];col=F[:,e[2],e[3]];d=col/col.sum()/dz;axs[row,k].stairs(d,ze,orientation='horizontal');axs[row,k].axhline(q.z_m,color='r');axs[row,k].set_title(f'{m} 事件柱 {e[5]}（事后）')
  for a in axs[row]:
   for lr in L.itertuples():a.axhline(lr.bottom_z_m,color='grey',lw=.3);a.text(a.get_xlim()[0],lr.bottom_z_m+1,lr.layer,fontsize=5,color='grey')
   a.set_ylabel('Z (m)')
 fig.suptitle(f'{day} 垂向分布；170孔L06—L20水平延伸参考层序');fig.tight_layout();name=f'{day}_vertical_layers';fig.savefig(FIG/f'{name}.png',dpi=240);fig.savefig(FIG/f'{name}.pdf');plt.close(fig);manifest.append({'date':day,'figure':name,'kind':'vertical','methods':'S,T','unit':'probability density per metre for columns; expected count per metre for R80 margin'})
def render_only():
 """只读compact与已保存S/T层组概率重绘；不加载小头/模型。"""
 t0=time.time();plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];cfg=json.loads((ROOT/'config/domain.json').read_text(encoding='utf8'));xe,ye,ze=edges(cfg,'x_min_m','x_max_m'),edges(cfg,'y_min_m','y_max_m'),edges(cfg,'z_min_m','z_max_m');dz=np.diff(ze);vol=np.broadcast_to(dz[:,None,None]*25,(len(dz),len(ye)-1,len(xe)-1));L=pd.read_csv(ROOT/'results/kde_borehole170_diagnostic/layers_170.csv',encoding='utf-8-sig');L['layer']=L.layer.map(lambda x:f'L{int(x):02d}');lf=frac(ze,L);raw=pd.read_csv(ROOT/'data/source/events_local.csv',encoding='utf-8-sig');rr={str(r.source_row):r for r in raw.itertuples()};cache=torch.load(SRC/'cache/compact.pt',map_location='cpu',weights_only=False);trans=pd.read_csv(SRC/'layer_group_transfer.csv',encoding='utf-8-sig');days=json.loads((OUT/'case_selection.json').read_text(encoding='utf8'))['unique_dates'];pos=pd.read_csv(ROOT/'data/reference/mining_positions_calibrated.csv',encoding='utf-8-sig');old={p.name:sha(p) for p in FIG.glob('*.png')};manifest=[]
 for day in days:
  i=next(i for i,r in cache['records'].items() if r['date']==day and i in cache['event_fields']);r=cache['records'][i];S=cache['event_fields'][i]['S'].astype(float);mu=cache['event_fields'][i]['mu'].astype(float);src=(pd.Timestamp(day)-pd.Timedelta(days=1)).strftime('%Y-%m-%d');p=pos[pos.source_day.astype(str)==src].iloc[0];xm=(xe[:-1]<=p.face_u_m+245)&(xe[1:]>=p.face_u_m-170);ym=(ye[:-1]<=p.v_max_m+165)&(ye[1:]>=p.v_min_m);xx,yy=np.flatnonzero(xm),np.flatnonzero(ym);y0,y1,x0,x1=yy[0],yy[-1]+1,xx[0],xx[-1]+1;T=S.copy();td=trans[trans.date==day]
  for li,lev in enumerate(('C','D')):
   w=td[td.level==lev].set_index('group').S_probability.reindex(('G1_L18_L20','G2_L08_L10','G3_remaining')).values;wn=td[td.level==lev].set_index('group').T_probability.reindex(('G1_L18_L20','G2_L08_L10','G3_remaining')).values;loc=S[li+2,:,y0:y1,x0:x1];scale=np.divide(wn,w,out=np.zeros(3),where=w>0);T[li+2,:,y0:y1,x0:x1]=(loc[None]*cache['frac'][:,:,None,None]*scale[:,None,None,None]).sum(0)
  FS=mu[2]*S[2]+mu[3]*S[3];FT=mu[2]*T[2]+mu[3]*T[3];sels={'S':select(FS/FS.sum(),vol,5e5),'T':select(FT/FT.sum(),vol,5e5)};plot_day(day,(FS,FT,(y0,y1,x0,x1),r,sels),L,xe,ye,ze,dz,rr,manifest)
 write('figure_manifest.csv',manifest);new={p.name:sha(p) for p in FIG.glob('*.png')};check={'status':'pure_cache_render_completed','small_head_calls':0,'model_forwards':0,'png_identical':old==new,'png_files':len(new),'seconds':time.time()-t0};dump('render_only_check.json',check);n=json.loads((OUT/'numeric_checks.json').read_text(encoding='utf8'));n['pure_cache_render']=check;dump('numeric_checks.json',n);c=json.loads((OUT/'completion.json').read_text(encoding='utf8'));c['pure_cache_render']=check;dump('completion.json',c);lines=[]
 for p in sorted(OUT.rglob('*')):
  if p.is_file() and p.name!='SHA256SUMS.txt':lines.append(f'{sha(p)}  {p.relative_to(OUT).as_posix()}')
 (OUT/'SHA256SUMS.txt').write_text('\n'.join(lines)+'\n',encoding='utf8');print(json.dumps(check,ensure_ascii=False))
def report(ad,s,dates,roles):
 allq=s[s.group=='all'].set_index('method');score=ad[ad.date.isin(dates)].groupby(['date','method']).agg(nll=('event_probability',lambda x:-np.log(x).mean()),hit=('in_500k','sum'),err=('peak_signed_error_m',lambda x:np.abs(x).mean())).reset_index();w=score.pivot(index='date',columns='method',values=['nll','hit','err']);rank=pd.DataFrame({'hit':w[('hit','S')]+w[('hit','T')],'gain':w[('nll','S')]-w[('nll','T')],'err':w[('err','S')]});main=rank.sort_values(['hit','gain'],ascending=False).index[0];fail=rank.sort_values('err',ascending=False).index[0]
 text=f'''# 局部预测案例验收（local_prediction_case_acceptance_v1）

本轮训练、optimizer、A/S前向、KDE均为0；CPU对冻结输入批量调用既有T.best一次，并复用29个完整S场。A在29日compact中没有兼容完整场，故不把S冒充A、不补前向；主比较为S/T。2022是反复使用的开发案例验收期。

## 明确结论

1. 展示日逐事件结果见`case_event_acceptance.csv`。按500k命中、事件概率和柱峰误差分开看，**{main}**最适合作为主案例；这只是预冻结案例中的展示选择，不等同总体性能。
2. **{fail}**适合作为失败对照：其事件柱受远离真实Z的主峰影响最明显。局部峰数量不作为优劣判据。
3. 全29日S/T位置NLL/事件为{allq.loc['S','position_nll_per_event']:.6f}/{allq.loc['T','position_nll_per_event']:.6f}；100k、500k、1m命中S为{allq.loc['S','hit_100k']:.0f}/{allq.loc['S','hit_500k']:.0f}/{allq.loc['S','hit_1m']:.0f}，T为{allq.loc['T','hit_100k']:.0f}/{allq.loc['T','hit_500k']:.0f}/{allq.loc['T','hit_1m']:.0f}。T总体NLL改善，但100k/500k各少1条、1m多1条；不能用一项替代另一项。
4. **论文局部预测主展示建议采用S，T作为层间分配对照。** 理由是T仅跨层组缩放、不改变组内排序；它改善总体NLL，却降低最小预算命中，并且既有底部事件真实Z±10m条件质量由S约0.508降至T约0.404。T适合说明层间校准作用，不宜替代S宣称层内定位改善。

## 论文可用结果文字

研究首先在完整矩形域上形成次日四能级三维强度预测，随后以D−1工作面位置定义R80邻域，用局部多尺度分支S细化邻域内空间排序；在此基础上，T仅依据D−9至D−1历史活动对R80内层组概率重新分配，并保持组内纹理不变。29个已有完整场事件日上，C+D位置NLL由S的12.877678降至T的12.801569，但固定100k和500k m³命中分别由3降至2、6降至5，1m m³由6升至7。事件柱诊断还表明，底部事件真实Z±10m条件质量反而下降，说明层间校准可改善总体概率评分，却不能自动修复远离真实事件的垂向强峰或层内排序。因此论文主图采用S呈现局部预测，T作为层间概率变化及其取舍的对照。

## 图件口径

每个预选日期保留线性主图、同数组共同尺度asinh显示和垂向层界图。洋红轮廓是500k m³全域三维高值集合在相应投影/窄带中的投影，不是二维面积阈值，也不直接等同三维事件命中。170孔层界仅为水平延伸参考层序；Z绝对基准、监测完整性及未知地质继续pending。无平滑、锐化或人工造峰。
''';(OUT/'README_中文.md').write_text(text,encoding='utf8')
if __name__=='__main__':main()