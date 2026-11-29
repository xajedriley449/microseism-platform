"""复用B0既有指标，0前向/0训练完成175事件支持与历史分解。"""
from __future__ import annotations
import csv,hashlib,json,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from b0_cd_failure_decomposition import *
OUT=ROOT/'results/b0_cd_failure_decomposition_v1';FIG=OUT/'figures';SRC=ROOT/'data/source/events_local.csv';PROJ=ROOT/'results/cd_cross_projection_diagnostic_v1/event_projection_diagnostics.csv';HEIGHT=ROOT/'results/cd_height_failure_attribution_v1/event_height_attribution.csv';HIST=ROOT/'results/history_preserving_xy_residual_v1/event_diagnostics.csv';XY=ROOT/'results/history_preserving_xy_residual_v1/checkpoints/best.pt';V2=ROOT/'results/xy_cross_stripe_fix_v2/checkpoints/best.pt'
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def main():
 OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);t0=time.perf_counter();protected={str(p):sha(p) for p in (SRC,PROJ,HEIGHT,HIST,XY,V2)};src=read(SRC);source={r['source_row']:r for r in src};events=[]
 for r in src:
  if r['in_study_domain']=='True':events.append((np.datetime64(r['timestamp'][:10]),float(r['local_x_m']),float(r['local_y_m']),float(r['z_m']),chr(65+int(r['energy_band'])-1)))
 p={(r['split'],r['source_row']):r for r in read(PROJ) if r['model']=='candidate'};h={(r['split'],r['source_row']):r for r in read(HEIGHT) if r['reference']=='H0'};b={(r['split'],r['source_rows']):r for r in read(HIST) if r['model']=='candidate' and r['evaluation_level']=='C+D'};rows=[]
 assert len(p)==len(h)==len(b)==175
 for key,pr in p.items():
  sp,sr=key;hr=h[key];br=b[key];s=source[sr];day=np.datetime64(pr['date']);target=np.array([float(s['local_x_m']),float(s['local_y_m']),float(s['z_m'])]);hs=history_stats(events,target,day);xy5=float(pr['XY_hit_5pct'])>0;xy10=float(pr['XY_hit_10pct'])>0;m10=float(hr['mass_10m']);hit=float(br['xyz_hit_500000m3']);hit1=float(br['xyz_hit_1000000m3']);group=support_group(xy5,m10);geom='真实格命中' if hit>0 else ('预定1m预算命中' if hit1>0 else '500k与1m均漏')
  rows.append({'split':sp,'date':pr['date'],'source_row':sr,'level':pr['level'],'true_x':target[0],'true_y':target[1],'true_z':target[2],'xy5_support':xy5,'xy10_support':xy10,'mass10':m10,'mass20':hr['mass_20m'],'height_nll':br['height_nll'],'xy_nll':br['xy_nll'],'xyz_nll':br['xyz_nll'],'peak_abs_error':hr['absolute_error'],'hit_100k':br['xyz_hit_100000m3'],'hit_500k':hit,'hit_1m':hit1,'support_group':group,'budget_group':geom,**hs})
 write(OUT/'event_failure_decomposition.csv',rows);summary=[]
 for sp in ('validation','evaluation'):
  for g in ('XY强+Z强','XY强+Z弱','XY弱+Z强','XY弱+Z弱'):
   z=[r for r in rows if r['split']==sp and r['support_group']==g];summary.append({'split':sp,'group':g,'events':len(z),'fail500k':sum(not r['hit_500k'] for r in z),'coverage500k':np.mean([r['hit_500k'] for r in z]) if z else 'NA','mean_mass10':np.mean([float(r['mass10']) for r in z]) if z else 'NA','mean_CD_history40':np.mean([r['CD_count40'] for r in z]) if z else 'NA'})
 write(OUT/'group_summary.csv',summary);budget=[]
 for sp in ('validation','evaluation'):
  z=[r for r in rows if r['split']==sp]
  for v in ('真实格命中','预定1m预算命中','500k与1m均漏'):budget.append({'split':sp,'budget_group':v,'events':sum(r['budget_group']==v for r in z)})
 write(OUT/'budget_geometry_summary.csv',budget);coverage=[]
 for sp in ('validation','evaluation'):
  z=[r for r in rows if r['split']==sp]
  for label,k in [('100k','hit_100k'),('500k','hit_500k'),('1m','hit_1m')]:coverage.append({'split':sp,'budget':label,'coverage':np.mean([float(r[k]) for r in z]),'events':len(z)})
 write(OUT/'budget_coverage.csv',coverage);hist=[]
 for sp in ('validation','evaluation'):
  for ok in (True,False):
   z=[r for r in rows if r['split']==sp and bool(r['hit_500k'])==ok];hist.append({'split':sp,'500k_success':ok,'events':len(z),'CD_history40_share':np.mean([r['CD_count40']>0 for r in z]) if z else 'NA','AB_history40_share':np.mean([r['AB_count40']>0 for r in z]) if z else 'NA','mean_CD_count40':np.mean([r['CD_count40'] for r in z]) if z else 'NA'})
 write(OUT/'history_support_summary.csv',hist);fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained');x=np.arange(4);gs=('XY强+Z强','XY强+Z弱','XY弱+Z强','XY弱+Z弱')
 for j,sp in enumerate(('validation','evaluation')):
  q=[next(r for r in summary if r['split']==sp and r['group']==g) for g in gs];ax[j].bar(x,[r['events'] for r in q],label='all');ax[j].bar(x,[r['fail500k'] for r in q],label='500k miss');ax[j].set_xticks(x,gs,rotation=30,ha='right');ax[j].set_title(sp);ax[j].legend()
 fig.savefig(FIG/'support_groups.png',dpi=180);fig.savefig(FIG/'support_groups.pdf');plt.close(fig);write(OUT/'figure_index.csv',[{'kind':'support_groups','png':'figures/support_groups.png','pdf':'figures/support_groups.pdf'}]);after={str(p):sha(p) for p in (SRC,PROJ,HEIGHT,HIST,XY,V2)}
 # Decision: require period-consistent majority evidence; otherwise stop with insufficient evidence.
 fail=[r for r in rows if not r['hit_500k']];counts={g:sum(r['support_group']==g for r in fail) for g in gs};top=max(counts,key=counts.get);consistent=all(max((sum(r['support_group']==g for r in rows if r['split']==sp and not r['hit_500k']),g) for g in gs)[1]==top for sp in ('validation','evaluation'));direction='证据不足，停止训练' if not consistent or counts[top]<=len(fail)/2 else {'XY弱+Z强':'优先XY历史约束/表示','XY强+Z弱':'优先高度建模/监督','XY强+Z强':'优先概率集中度与工程体积尺度'}.get(top,'证据不足，停止训练');checks={'status':'completed_and_stopped','training_runs':0,'optimizer_steps':0,'backward_calls':0,'parent_main_forwards':0,'small_head_forwards':0,'events':len(rows),'source_rows_unique':len({r['source_row'] for r in rows}),'protected_unchanged':protected==after,'single_priority':direction};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks);dump(OUT/'protocol.json',{'task':'b0_cd_failure_decomposition_v1','xy_support':'existing candidate XY top5% area hit','low_height_support':'existing H0 mass10 < 0.1','budgets_m3':[100000,500000,1000000],'training_runs':0});dump(OUT/'reuse_manifest.json',{'projection_fields':str(PROJ),'height_fields':str(HEIGHT),'B0_budget_fields':str(HIST),'recomputed_model_forwards':0});dump(OUT/'runtime.json',{'seconds':time.perf_counter()-t0});(OUT/'README_中文.md').write_text(f"# B0全部CD漏点只读分解\n\n状态：`completed_and_stopped`；训练、optimizer、backward及父主干前向均为0。\n\n- 175条事件全部纳入；失败支持组计数：{counts}。\n- 同时比较成功/失败的D-9..D-1 AB与CD 40m历史支持，详见history_support_summary.csv。\n- XY支持与条件高度支持独立交叉；XY命中但3D漏点未直接归为高度错误。\n- 唯一结论：**{direction}**。这是关联分解，不是因果证明。\n\n未生成或执行新训练任务。\n",encoding='utf8');files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False),flush=True)
if __name__=='__main__':main()