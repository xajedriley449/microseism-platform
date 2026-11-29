"""零训练固定M=.5B0+.5S及目标日采动接口审计。"""
import csv,json,hashlib,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,torch
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from cd_xy_fixed_mixture import *
from cd_xy_translation_check import fixed_budget
from cd_xy_direct_ranker import Ranker,rectangle_distance
from run_cd_xy_direct_ranker import setup
from run_cd_xy_translation_check import b0_fields,sha,read,write,dump
OUT=ROOT/'results/cd_xy_fixed_mixture_v1';FIG=OUT/'figures';OLD=ROOT/'results/cd_xy_direct_ranker_v1';TR=ROOT/'results/cd_xy_translation_check_v1';REF=ROOT/'data/reference';BUD=(.01,.025,.05,.1,.2)
def bootstrap(rows,key,seed=42):
 rng=np.random.default_rng(seed);months=sorted({r['month'] for r in rows});z=[];zero=0
 for _ in range(1000):
  draw=rng.choice(months,len(months),replace=True);a=[float(r[key]) for m in draw for r in rows if r['month']==m]
  if not a:zero+=1;continue
  z.append(float(np.mean(a)))
 return (*np.quantile(z,[.025,.5,.975]),zero)
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);prot=[ROOT/'data/source/events_local.csv',REF/'production_daily.csv',REF/'mining_positions_calibrated.csv',OLD/'checkpoints/best.pt',OLD/'checkpoints/last.pt'];before={str(p):sha(p) for p in prot};dump(OUT/'protocol.json',{'training':0,'mixture':'M=0.5*B0+0.5*S probability arithmetic mean then normalize','budgets':BUD,'target_mining_scenario':'actual_as_plan retrospective; D-day microseismic forbidden','bootstrap':{'n':1000,'seed':42}});t=time.perf_counter();data,features,*_=setup();b0,bfw=b0_fields();m=Ranker().cuda();m.load_state_dict(torch.load(OLD/'checkpoints/best.pt',map_location='cuda',weights_only=False)['state_dict']);m.eval();rows=[];fields_by_date={};sfw=0
 with torch.inference_mode():
  for sp in ('validation','evaluation'):
   for i in data.splits[sp]:
    if data.counts[i,2:4].sum()==0:continue
    s=m(torch.as_tensor(features[int(i)].reshape(-1,21),device='cuda'),torch.as_tensor(data.areas.ravel(),device='cuda')).exp().cpu().numpy().reshape(data.areas.shape);sfw+=1;fields={'B0':b0[int(i)],'S':s};fields['M']=equal_mix(fields['B0'],s);fields_by_date[str(data.days[i])]=fields
    sels={n:{b:fixed_budget(p,b)[0] for b in BUD} for n,p in fields.items()}
    for ev in data.events[i]:
     g,z,y,x,n,sr,cx,cy,cz,e,eid=ev
     if g<2:continue
     base={'split':sp,'date':data.days[i],'month':str(data.days[i])[:7],'source_row':sr,'level':'ABCD'[g]}
     for name,p in fields.items():
      r={**base,'method':name,'probability':p[y,x],'xy_nll':-np.log(max(p[y,x],1e-300))}
      for b in BUD:
       tag=str(b).replace('.','p');r['hit_'+tag]=int(sels[name][b][y,x]);r['distance_'+tag]=rectangle_distance(cx,cy,sels[name][b],data.x_edges,data.y_edges)
      rows.append(r)
     rb={x['method']:x for x in rows[-3:]};rb['M']['B0_S_pattern_5pct']=hit_pattern(rb['B0']['hit_0p05'],rb['S']['hit_0p05']);rb['M']['M_rescue_vs_B0']=int(rb['M']['hit_0p05'] and not rb['B0']['hit_0p05']);rb['M']['M_loss_vs_B0']=int(rb['B0']['hit_0p05'] and not rb['M']['hit_0p05'])
 write(OUT/'event_diagnostics.csv',rows);metrics=[];paired=[]
 for sp in ('validation','evaluation'):
  for lev in ('all','C','D'):
   zz=[r for r in rows if r['split']==sp and (lev=='all' or r['level']==lev)]
   for name in ('B0','S','M'):
    a=[r for r in zz if r['method']==name];d=np.array([r['distance_0p05'] for r in a]);metrics.append({'split':sp,'level':lev,'method':name,'events':len(a),'xy_nll':np.mean([r['xy_nll'] for r in a]),'coverage_5pct':np.mean([r['hit_0p05'] for r in a]),'distance_mean_m':d.mean(),'distance_p90_m':np.percentile(d,90)})
   if lev=='all':
    by={(r['source_row'],r['method']):r for r in zz}
    for ref in ('B0','S'):
     p=[]
     for sr in sorted({r['source_row'] for r in zz}):p.append({'month':by[(sr,'M')]['month'],'dnll':by[(sr,'M')]['xy_nll']-by[(sr,ref)]['xy_nll'],'dhit':by[(sr,'M')]['hit_0p05']-by[(sr,ref)]['hit_0p05'],'ddist':by[(sr,'M')]['distance_0p05']-by[(sr,ref)]['distance_0p05']})
     for k in ('dnll','dhit','ddist'):
      lo,md,hi,zero=bootstrap(p,k);paired.append({'split':sp,'comparison':'M-'+ref,'metric':k,'mean':np.mean([x[k] for x in p]),'ci_low':lo,'bootstrap_median':md,'ci_high':hi,'zero_event_resamples':zero})
 write(OUT/'metrics_by_period.csv',metrics);write(OUT/'paired_intervals.csv',paired)
 prod={r['source_day']:r for r in read(REF/'production_daily.csv')};face={r['source_day']:r for r in read(REF/'mining_positions_calibrated.csv')};audit=[]
 for sp in ('validation','evaluation'):
  days=[str(data.days[i]) for i in data.splits[sp] if data.counts[i,2:4].sum()]
  for field in ('advance_m','cumulative_m','production_opinion'):
   valid={'advance_m':'advance_valid','cumulative_m':'chainage_valid','production_opinion':'opinion_valid'}[field];audit.append({'split':sp,'field':field,'source':'production_daily.csv <- raw workbook 63上06 columns D/E/Z','role':'actual_as_plan retrospective','days':len(days),'valid_days':sum(prod.get(d,{}).get(valid)=='1' for d in days),'missing_days':sum(prod.get(d,{}).get(valid)!='1' for d in days),'time_semantics':'daily record; intra-day timestamp unknown; not proven start/end','available_at':'not recorded','future_interpolation':'none in production_daily; calibrated face has 8 interpolated days across full series','microseismic_used':'no'})
  audit.append({'split':sp,'field':'face_u_m','source':'cumulative_m + fixed CAD offset','role':'derived actual proxy, not true plan','days':len(days),'valid_days':sum(face.get(d,{}).get('chainage_status')=='reported_valid' for d in days),'missing_days':sum(face.get(d,{}).get('chainage_status')!='reported_valid' for d in days),'time_semantics':'当日累计位置；日内时刻未知，不能称日初或日末','available_at':'blank/unverified','future_interpolation':'calibration reports 8 interpolated days; per-row status retained','microseismic_used':'no'})
 write(OUT/'planned_mining_field_audit.csv',audit);q={(r['split'],r['level'],r['method']):r for r in metrics};success=all(float(q[(sp,'all','M')]['xy_nll'])<float(q[(sp,'all','B0')]['xy_nll']) and float(q[(sp,'all','M')]['coverage_5pct'])>float(q[(sp,'all','B0')]['coverage_5pct']) and float(q[(sp,'all','M')]['distance_p90_m'])<=float(q[(sp,'all','B0')]['distance_p90_m']) for sp in ('validation','evaluation'))
 # plots
 fig,ax=plt.subplots(1,3,figsize=(12,4),layout='constrained');pat=[r.get('B0_S_pattern_5pct') for r in rows if r['method']=='M'];names=['both','B0_only','S_only','neither'];ax[0].bar(names,[pat.count(x) for x in names]);
 for name in ('B0','S','M'):
  a=[r for r in rows if r['method']==name];ax[1].plot([100*b for b in BUD],[np.mean([r['hit_'+str(b).replace('.','p')] for r in a]) for b in BUD],marker='o',label=name);ax[2].hist([r['distance_0p05'] for r in a],bins=20,histtype='step',label=name)
 ax[1].legend();ax[2].legend();ax[1].set_xlabel('area %');ax[1].set_ylabel('coverage');ax[2].set_xlabel('5% distance m');fig.savefig(FIG/'complementarity.png',dpi=180);fig.savefig(FIG/'complementarity.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'complementarity','png':'figures/complementarity.png','pdf':'figures/complementarity.pdf'}]);after={str(p):sha(p) for p in prot};check={'status':'completed_and_stopped','training_runs':0,'optimizer_steps':0,'backward_calls':0,'S_forwards':sfw,'B0_forwards':bfw,'events':175,'event_rows':len(rows),'protected_unchanged':before==after,'mixture_success_both_periods':success};dump(OUT/'numeric_checks.json',check);dump(OUT/'completion.json',check);dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t});dump(OUT/'source_manifest.json',before);(OUT/'README_中文.md').write_text('# XY固定等权混合与目标日采动接口核验\n\n零训练。M为B0与S概率算术等权平均。双期严格成功：'+str(success)+'。目标日实际进尺/累计位置/生产意见允许作为`actual_as_plan`回顾代理，但发布时间和日内时刻未知，不得宣称提前可用；不能把累计位置默认解释为日初或日末。D日微震、微震反推生产状态及未来微震禁止输入。S本身含D-2几何及D-8..D-2生产史，并非无采动模型；上轮仅否定固定滞后平移。后续最小对照可保持结构/训练完全一致，仅把D-2信息替换为D日actual_as_plan字段及缺失掩码，本轮不执行。\n',encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(check))
if __name__=='__main__':main()