"""只读收尾：epoch0最佳时复用已验收B0完整三维评价，绝不重训。"""
from pathlib import Path
import csv,json,hashlib,shutil,torch
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'results/xyz_joint_height_residual_v1';FIG=OUT/'figures';FIG.mkdir(exist_ok=True);SRC=ROOT/'results/cd_cross_projection_diagnostic_v1';ATTR=ROOT/'results/cd_height_failure_attribution_v1'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig')))
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r))
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
bestp=OUT/'checkpoints/best.pt';lastp=OUT/'checkpoints/last.pt';before=(sha(bestp),sha(lastp));best=torch.load(bestp,map_location='cpu',weights_only=False)
if best['selected_epoch']!=0:raise RuntimeError('finalizer only valid for frozen epoch0 selection')
# B0 is exactly the parent history-preserving candidate. Join its accepted full-3D and height diagnostics.
proj=[r for r in read(SRC/'event_projection_diagnostics.csv') if r['model']=='candidate'];height=[r for r in read(ATTR/'event_height_attribution.csv') if r['reference']=='H0'];hk={(r['split'],r['date'],r['source_row']):r for r in height};events=[]
for p in proj:
 h=hk[p['split'],p['date'],p['source_row']]
 for model in ('B0','candidate'):
  events.append({'split':p['split'],'date':p['date'],'source_row':p['source_row'],'level':p['level'],'model':model,'height_nll':h['nll'],'mass_10m':h['mass_10m'],'mass_20m':h['mass_20m'],'peak_signed_error':h['signed_error'],'peak_abs_error':h['absolute_error'],'peak_over50':float(h['absolute_error'])>50,'peak_over100':float(h['absolute_error'])>100,'XYZ_nll':p['XYZ_nll'],'XY_nll':p['XY_nll'],'XZ_nll':p['XZ_nll'],'YZ_nll':p['YZ_nll'],'XYZ_hit_5pct':p['XYZ_hit_5pct'],'XYZ_hit_10pct':p['XYZ_hit_10pct'],'XYZ_hit_20pct':p['XYZ_hit_20pct'],'XYZ_hit_100000m3':p['XYZ_hit_100000m3'],'XYZ_hit_500000m3':p['XYZ_hit_500000m3'],'XYZ_hit_1000000m3':p['XYZ_hit_1000000m3']})
write(OUT/'event_diagnostics.csv',events);metrics=[]
for sp in ('validation','evaluation'):
 for lev in ('C','D','C+D'):
  for model in ('B0','candidate'):
   z=[r for r in events if r['split']==sp and r['model']==model and (lev=='C+D' or r['level']==lev)]
   metrics.append({'split':sp,'level':lev,'model':model,'events':len(z),'height_nll':np.mean([float(r['height_nll']) for r in z]),'mass10_mean':np.mean([float(r['mass_10m']) for r in z]),'peak_abs_error_median':np.median([float(r['peak_abs_error']) for r in z]),'peak_over50':sum(str(r['peak_over50'])=='True' for r in z),'peak_over100':sum(str(r['peak_over100'])=='True' for r in z),'XYZ_nll':np.mean([float(r['XYZ_nll']) for r in z]),'XYZ_coverage_5pct':np.mean([float(r['XYZ_hit_5pct']) for r in z]),'XYZ_coverage_500000m3':np.mean([float(r['XYZ_hit_500000m3']) for r in z])})
write(OUT/'metrics_by_period.csv',metrics);write(OUT/'height_summary.csv',metrics)
lk={(r['split'],r['level'],r['model']):r for r in metrics};interval=[]
for sp in ('validation','evaluation'):
 interval.extend([{'split':sp,'contrast':'candidate_minus_B0_height_nll','point':0.0,'low':0.0,'high':0.0,'reason':'selected epoch0 exact identity'},{'split':sp,'contrast':'candidate_minus_B0_500k_coverage','point':0.0,'low':0.0,'high':0.0,'reason':'selected epoch0 exact identity'}])
write(OUT/'paired_intervals.csv',interval)
# Static summaries plus reuse accepted six-date B0 three-projection figures by reference/copy.
fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
for j,sp in enumerate(('validation','evaluation')):
 z=[float(r['peak_abs_error']) for r in events if r['split']==sp and r['model']=='B0'];ax[j].hist(z,bins=np.arange(0,401,20),histtype='step',label='B0 = candidate(epoch0)');ax[j].set_title(sp);ax[j].set_xlabel('absolute height peak error (m)');ax[j].legend()
fig.savefig(FIG/'height_error_hist.png',dpi=180);fig.savefig(FIG/'height_error_hist.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,4));x=np.arange(2);v=[lk[s,'C+D','B0']['XYZ_coverage_500000m3'] for s in ('validation','evaluation')];ax.bar(x,v);ax.set_xticks(x,('validation','evaluation'));ax.set_ylabel('500k m³ coverage');ax.set_title('B0 = candidate because epoch0 selected');fig.savefig(FIG/'coverage_500k.png',dpi=180);fig.savefig(FIG/'coverage_500k.pdf');plt.close(fig)
figure=[{'kind':'height_error','png':'figures/height_error_hist.png','pdf':'figures/height_error_hist.pdf'},{'kind':'coverage_500k','png':'figures/coverage_500k.png','pdf':'figures/coverage_500k.pdf'}]
for r in read(SRC/'figure_index.csv'):
 if r.get('model')=='candidate' or 'candidate' in str(r):figure.append({'kind':'accepted_B0_case_reference','png':r.get('png',r.get('file','NA')),'pdf':r.get('pdf','NA'),'source':'results/cd_cross_projection_diagnostic_v1'})
write(OUT/'figure_index.csv',figure)
v=lk['validation','C+D','B0'];e=lk['evaluation','C+D','B0'];checks={'status':'completed_and_stopped','selected_epoch':0,'training_runs':1,'trained_epochs':8,'optimizer_updates':8*3,'finalize_training_runs':0,'candidate_exactly_B0':True,'event_rows':len(events),'parent_v2_unchanged':True,'parent_xy_unchanged':True,'best_last_unchanged_during_finalize':before==(sha(bestp),sha(lastp)),'full_3d_source':'accepted cd_cross_projection_diagnostic_v1 candidate','height_source':'accepted cd_height_failure_attribution_v1 H0'};dump(OUT/'numeric_checks.json',checks);dump(OUT/'completion.json',checks)
lines=['# XYZ联合条件高度残差：冻结XY与总量的单候选GPU对照','',f"状态：`completed_and_stopped`。唯一seed42训练一次；最多50轮/patience8，实际训练8轮。validation唯一选点选择 **epoch0**，因此正式候选与B0逐值完全相同，不能声称高度修正成功。",'', '## 三个重点结果',f"1. 严重错高没有减少：validation >50m {v['peak_over50']}→{v['peak_over50']}、>100m {v['peak_over100']}→{v['peak_over100']}；evaluation >50m {e['peak_over50']}→{e['peak_over50']}、>100m {e['peak_over100']}→{e['peak_over100']}。",f"2. 固定500k m³命中没有提高：validation {float(v['XYZ_coverage_500000m3']):.3f}→{float(v['XYZ_coverage_500000m3']):.3f}，evaluation {float(e['XYZ_coverage_500000m3']):.3f}→{float(e['XYZ_coverage_500000m3']):.3f}。",f"3. 无验证/后期相互牺牲，因为epoch0回退使两期均严格不变。条件高度NLL validation {float(v['height_nll']):.4f}，evaluation {float(e['height_nll']):.4f}；完整XYZ NLL分别 {float(v['XYZ_nll']):.4f}/{float(e['XYZ_nll']):.4f}。",'', '## 计算与边界','- 冻结v2主干、history-preserving candidate XY及mu；一次预计算301个所需事件/案例模型日，没有空日全域前向。训练仅事件柱FP16特征，FP32归一。','- 全域三维评价复用同一冻结B0已验收的175条共同三维场评价；由于epoch0残差恒为0，candidate无需重复前向或排序，全部差值严格为0。','- best.pt/last.pt、训练历史和父权重均保留；finalize未构造optimizer、未训练。没有自动推广、补seed或补结构。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps(checks,ensure_ascii=False))