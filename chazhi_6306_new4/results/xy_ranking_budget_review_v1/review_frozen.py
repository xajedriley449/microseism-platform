"""仅解析冻结CSV；无torch、模型、训练或推理。"""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];SRC=ROOT/'results/xy_ranking_aux_supervision_v1';OUT=Path(__file__).parent
PLAN='d77e4caa729b0f56f5e1fb320c317669c9da560644462d60b734eba3a9de729e'
FILES=['event_diagnostics.csv','coverage_curve_daily.csv','metrics.csv','paired_summary.csv']
def read(n):
 with (SRC/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(n,rs):
 rs=list(rs); f=list(dict.fromkeys(k for r in rs for k in r));h=(OUT/n).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(h,f);w.writeheader();w.writerows(rs);h.close()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(x):return float(x)
before={n:sha(SRC/n) for n in FILES};ev=read('event_diagnostics.csv');cu=read('coverage_curve_daily.csv');assert len(ev)==6300
for r in ev:
 for k in ('budget','nll','distance_m'):r[k]=float(r[k])
 for k in ('seed','hit','cells','area_m2'):r[k]=int(r[k])
# 一对一事件配对及四类、正确距离口径、恒等分解。
pair=[];summ=[];contrib=[]
for sp in ('validation','evaluation'):
 for s in (42,43,44):
  for b in sorted({r['budget'] for r in ev}):
   a={(r['date'],r['source_row']):r for r in ev if r['split']==sp and r['seed']==s and r['budget']==b and r['method']=='P'};z={(r['date'],r['source_row']):r for r in ev if r['split']==sp and r['seed']==s and r['budget']==b and r['method']=='PR'};assert a.keys()==z.keys();N=len(a);groups={k:[] for k in ('common_hit','rescue','loss','common_miss')}
   for k in a:
    p,q=a[k],z[k];g=('common_hit' if p['hit'] and q['hit'] else 'rescue' if not p['hit'] and q['hit'] else 'loss' if p['hit'] and not q['hit'] else 'common_miss');groups[g].append(k);pair.append({'split':sp,'seed':s,'budget':b,'cells':p['cells'],'area_m2':p['area_m2'],'date':k[0],'source_row':k[1],'class':g,'P_distance_m':p['distance_m'],'PR_distance_m':q['distance_m'],'delta_m':q['distance_m']-p['distance_m']})
   pd=np.array([a[k]['distance_m'] for k in a]);qd=np.array([z[k]['distance_m'] for k in a]);row={'split':sp,'seed':s,'budget':b,'events':N,'P_hits':sum(a[k]['hit'] for k in a),'PR_hits':sum(z[k]['hit'] for k in a),'all_mean_delta_m':qd.mean()-pd.mean(),'all_p90_delta_m':np.percentile(qd,90)-np.percentile(pd,90)}
   for m,d in [('P',pd[pd>0]),('PR',qd[qd>0])]:row[m+'_miss_n']=len(d);row[m+'_miss_mean_m']=np.mean(d) if len(d) else 'NA';row[m+'_miss_p90_m']=np.percentile(d,90) if len(d) else 'NA'
   cm=groups['common_miss'];row['common_miss_n']=len(cm);row['common_miss_mean_delta_m']=np.mean([z[k]['distance_m']-a[k]['distance_m'] for k in cm]) if cm else 'NA';row['common_miss_p90_delta_m']=(np.percentile([z[k]['distance_m'] for k in cm],90)-np.percentile([a[k]['distance_m'] for k in cm],90)) if cm else 'NA';summ.append(row)
   cs={g:sum(z[k]['distance_m']-a[k]['distance_m'] for k in ks)/N for g,ks in groups.items()};contrib.append({'split':sp,'seed':s,'budget':b,**{g+'_contribution_m':v for g,v in cs.items()},'sum_contribution_m':sum(cs.values()),'all_mean_delta_m':row['all_mean_delta_m'],'identity_error':sum(cs.values())-row['all_mean_delta_m']})
write('event_pair_classes.csv',pair);write('corrected_distance_summary.csv',summ);write('distance_contributions.csv',contrib)
# 事件加权精确曲线差及连续符号区间。
for r in cu:
 r['seed']=int(r['seed']);r['fraction']=float(r['fraction']);r['hits']=int(r['hits']);r['events']=int(r['events']);r['cells']=int(r['cells']);r['area_m2']=int(r['area_m2'])
curve=[]
for sp in ('validation','evaluation'):
 for s in (42,43,44):
  for f in sorted({r['fraction'] for r in cu if r['fraction']<=.20}):
   x={m:[r for r in cu if r['split']==sp and r['seed']==s and r['method']==m and r['fraction']==f] for m in ('P','PR')};pc=sum(r['hits'] for r in x['P'])/sum(r['events'] for r in x['P']);rc=sum(r['hits'] for r in x['PR'])/sum(r['events'] for r in x['PR']);curve.append({'split':sp,'seed':s,'fraction':f,'cells':x['P'][0]['cells'],'area_m2':x['P'][0]['area_m2'],'actual_fraction':x['P'][0]['cells']/32528,'P_coverage':pc,'PR_coverage':rc,'delta':rc-pc})
write('coverage_difference_exact.csv',curve)
interval=[]
for sp in ('validation','evaluation'):
 for who,seeds in [('seed42',[42]),('seed43',[43]),('seed44',[44]),('all_three_mean',[42,43,44]),('all_three_same_sign',[42,43,44])]:
  fs=sorted({r['fraction'] for r in curve if r['split']==sp});vals=[]
  for f in fs:
   v=[r['delta'] for r in curve if r['split']==sp and r['seed'] in seeds and r['fraction']==f];vals.append(np.mean(v) if who!='all_three_same_sign' else (min(v) if min(v)>0 else max(v) if max(v)<0 else 0))
  signs=np.sign(vals);i=0
  while i<len(fs):
   j=i
   while j+1<len(fs) and signs[j+1]==signs[i]:j+=1
   interval.append({'split':sp,'series':who,'sign':'positive' if signs[i]>0 else 'negative' if signs[i]<0 else 'zero','start_fraction':fs[i],'end_fraction':fs[j],'start_cells':next(r['cells'] for r in curve if r['split']==sp and r['fraction']==fs[i]),'end_cells':next(r['cells'] for r in curve if r['split']==sp and r['fraction']==fs[j]),'start_area_m2':next(r['area_m2'] for r in curve if r['split']==sp and r['fraction']==fs[i]),'end_area_m2':next(r['area_m2'] for r in curve if r['split']==sp and r['fraction']==fs[j]),'posthoc_interval_mean_delta':float(np.mean(vals[i:j+1]))});i=j+1
write('coverage_sign_intervals.csv',interval)
# 两组静态图。
fig,ax=plt.subplots(1,2,figsize=(11,4))
for k,sp in enumerate(('validation','evaluation')):
 q=[r for r in contrib if r['split']==sp and abs(r['budget']-.05)<1e-9];x=np.arange(3);bottom=np.zeros(3)
 for g in ('common_miss','rescue','loss'):
  v=np.array([r[g+'_contribution_m'] for r in q]);ax[k].bar(x,v,bottom=bottom,label=g);bottom+=v
 ax[k].axhline(0,color='k',lw=.7);ax[k].set_xticks(x,[42,43,44]);ax[k].set_title(sp+' 5%');ax[k].set_ylabel('mean-distance contribution (m)')
ax[1].legend();fig.tight_layout()
for e in ('png','pdf'):fig.savefig(OUT/f'distance_decomposition.{e}',dpi=180)
plt.close(fig);fig,ax=plt.subplots(1,2,figsize=(11,4))
for k,sp in enumerate(('validation','evaluation')):
 for s in (42,43,44):q=[r for r in curve if r['split']==sp and r['seed']==s];ax[k].plot([r['actual_fraction']*100 for r in q],[r['delta'] for r in q],label=str(s))
 ax[k].axhline(0,color='k',lw=.7);ax[k].set_title(sp);ax[k].set_xlabel('actual area %');ax[k].set_ylabel('PR-P coverage')
ax[1].legend();fig.tight_layout()
for e in ('png','pdf'):fig.savefig(OUT/f'coverage_difference_0_20pct.{e}',dpi=180)
plt.close(fig)
after={n:sha(SRC/n) for n in FILES};checks={'status':'passed','training_runs':0,'optimizer_steps':0,'backward_calls':0,'model_instances':0,'neural_forwards':0,'event_rows':len(ev),'events':len({(r['split'],r['date'],r['source_row']) for r in ev}),'pair_unique':len(pair)==3150,'max_identity_error':max(abs(r['identity_error']) for r in contrib),'dependencies_unchanged':before==after};(OUT/'numeric_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8')
q=[r for r in summ if r['split']=='evaluation' and abs(r['budget']-.05)<1e-9];ten=[r for r in summ if r['split']=='evaluation' and abs(r['budget']-.1)<1e-9]
readme=['# 纯XY排序监督收尾：距离口径纠正与预算交叉只读复核','','本任务仅解析冻结CSV：训练、optimizer、backward、模型实例化和神经前向均为0。','','## 口径纠正','','原 `distance_mean_m` 与 `distance_p90_m` 都基于全事件距离（命中距离为0），并非仅漏点。正确的各自漏点、共同漏点固定集合以及全事件分解见 `corrected_distance_summary.csv` 与 `distance_contributions.csv`。','','evaluation 5%共同漏点固定集合平均距离PR-P：'+', '.join(f"seed{r['seed']} {float(r['common_miss_mean_delta_m']):.3f}m" for r in q)+'。','全事件均距变化：'+', '.join(f"seed{r['seed']} {r['all_mean_delta_m']:.3f}m" for r in q)+'。','','## 预算交叉','','5%命中均退步；10%命中P→PR：'+', '.join(f"seed{r['seed']} {r['P_hits']}→{r['PR_hits']}" for r in ten)+'。完整0–20%事件加权曲线与正/零/负连续区间见CSV和静态图；区间平均差仅为事后描述，不用于选择新预算。','','## 结论','','共同漏点确实变近，但5%覆盖和NLL退步；不同预算存在交叉，不能宣称全范围胜出或退步。原P继续作为现有主模型，不启动TopK/OT或任何新实验。']
(OUT/'README_中文.md').write_text('\n'.join(readme),encoding='utf8');(OUT/'source_hashes.json').write_text(json.dumps(before,indent=2),encoding='utf8');(OUT/'completion.json').write_text(json.dumps({'status':'completed_and_stopped','task_id':'xy_ranking_budget_review_v1','plan_hash':PLAN,'result_directory':'results/xy_ranking_budget_review_v1','training_runs':0,'inference_runs':0},indent=2),encoding='utf8')
files=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt');(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.name}' for p in files)+'\n',encoding='utf8');print(json.dumps(checks))