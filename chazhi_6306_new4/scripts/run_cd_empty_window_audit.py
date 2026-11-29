"""规范事件日历上的C/D一日、三日空窗及预测可行性只读统计。"""
from __future__ import annotations
import csv,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
from domain_data import build_data,LEVELS
from cd_empty_window_audit import *
OUT=ROOT/'results/cd_empty_window_audit_v1'
def write(p,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def period_groups(days):
 lab=period_labels(days);groups={'all':np.arange(len(days)),'train':np.flatnonzero(lab=='train'),'validation':np.flatnonzero(lab=='validation'),'evaluation':np.flatnonzero(lab=='evaluation')}
 for y in sorted({d[:4] for d in days}):groups[y]=np.flatnonzero(np.char.startswith(days,y))
 return lab,groups
def summary_row(name,kind,width,counts,ends,ab,status):
 v=window_sums(counts,width,ends);tot=v.sum(1);pos=tot[tot>0];bins=count_bins(tot);swin=np.asarray([[status[j] for j in range(i-width+1,i+1)] for i in ends],object);allprod=(swin=='正常生产').all(1);allstop=(swin=='停产/未生产').all(1);mixed=~(allprod|allstop)
 return {'period':name,'window_kind':kind,'window_days':width,'windows':len(ends),'empty_CD':bins['zero'],'empty_pct':100*bins['zero']/len(ends) if len(ends) else 'NA','empty_C':int((v[:,0]==0).sum()),'empty_C_pct':100*(v[:,0]==0).mean(),'empty_D':int((v[:,1]==0).sum()),'empty_D_pct':100*(v[:,1]==0).mean(),'nonempty_CD':len(pos),'one_event':bins['one'],'two_events':bins['two'],'three_to_five_events':bins['three_to_five'],'six_plus_events':bins['six_plus'],'positive_events_median':float(np.median(pos)) if len(pos) else 'NA','positive_events_max':int(pos.max()) if len(pos) else 'NA','C_events':int(v[:,0].sum()),'D_events':int(v[:,1].sum()),'empty_with_AB_record':int(((tot==0)&(window_sums(ab,width,ends)>0)).sum()),'empty_with_no_any_level_record':int(((tot==0)&(window_sums(ab,width,ends)==0)).sum()),'all_days_confirmed_production':int(allprod.sum()),'all_days_confirmed_stopped':int(allstop.sum()),'mixed_or_unknown_status':int(mixed.sum())}
def main():
 OUT.mkdir(exist_ok=False);data=build_data();days=data.days.astype(str);daily=data.counts.sum((2,3),dtype=np.int64);cd=daily[:,2:];ab=daily[:,:2].sum(1);lab,groups=period_groups(days);daily_rows=[]
 for i,d in enumerate(days):daily_rows.append({'date':d,'period':lab[i],'production_status':data.status[i],**{LEVELS[g]:int(daily[i,g]) for g in range(4)},'CD':int(cd[i].sum()),'all_levels':int(daily[i].sum())})
 write(OUT/'daily_counts.csv',daily_rows);summ=[]
 for name,ids in groups.items():
  summ.append(summary_row(name,'daily_sliding',1,cd,ids,ab,data.status))
  ends=np.asarray([i for i in ids if i>=2 and all(lab[j]==lab[i] for j in range(i-2,i+1))],int) if name in ('train','validation','evaluation') else np.asarray([i for i in ids if i>=2 and (name=='all' or all(days[j][:4]==name for j in range(i-2,i+1)))],int)
  summ.append(summary_row(name,'three_day_sliding',3,cd,ends,ab,data.status))
  starts=np.arange(ids[0],ids[-1]+1,3);ends2=starts+2;ends2=ends2[ends2<=ids[-1]];summ.append(summary_row(name,'three_day_nonoverlap',3,cd,ends2,ab,data.status))
 write(OUT/'window_summary.csv',summ)
 # Prediction dates i>=9. History [i-3,i), future day i or future [i,i+3); no overlap and no cross-period target/history.
 trans=[]
 for name,ids in {k:v for k,v in groups.items() if k in ('all','train','validation','evaluation')}.items():
  valid1=np.asarray([i for i in ids if i>=9 and all((name=='all' or lab[j]==name) for j in range(i-3,i+1))],int);h1=np.array([cd[i-3:i].sum()>0 for i in valid1]);y1=cd[valid1].sum(1)>0
  trans.append({'period':name,'target':'future_1day',**binary_scores(h1,y1),'history_start':str(days[valid1[0]-3]) if len(valid1) else 'NA','target_end':str(days[valid1[-1]]) if len(valid1) else 'NA'})
  valid3=np.asarray([i for i in ids if i>=9 and i+2<len(days) and all((name=='all' or lab[j]==name) for j in range(i-3,i+3))],int);h3=np.array([cd[i-3:i].sum()>0 for i in valid3]);y3=np.array([cd[i:i+3].sum()>0 for i in valid3]);trans.append({'period':name,'target':'future_3day_sliding',**binary_scores(h3,y3),'history_start':str(days[valid3[0]-3]) if len(valid3) else 'NA','target_end':str(days[valid3[-1]+2]) if len(valid3) else 'NA'})
 write(OUT/'transition_tables.csv',trans)
 # occupied support among nonempty sliding 3d windows
 occ=[]
 for name,ids in {k:v for k,v in groups.items() if k in ('all','train','validation','evaluation')}.items():
  ends=np.asarray([i for i in ids if i>=2 and (name=='all' or all(lab[j]==name for j in range(i-2,i+1)))],int);xy=[];xyz=[]
  for i in ends:
   ev=[e for j in range(i-2,i+1) for e in data.events[j] if e[0] in (2,3)]
   if ev:xy.append(len({(e[2],e[3]) for e in ev}));xyz.append(len({(e[1],e[2],e[3]) for e in ev}))
  occ.append({'period':name,'positive_three_day_windows':len(xy),'occupied_XY_cells_median':float(np.median(xy)) if xy else 'NA','occupied_XYZ_voxels_median':float(np.median(xyz)) if xyz else 'NA','XY_domain_cells':data.areas.size,'XYZ_domain_voxels':data.areas.size*(len(data.z_edges)-1),'XY_occupied_domain_pct_median':100*np.median(xy)/data.areas.size if xy else 'NA','XYZ_occupied_domain_pct_median':100*np.median(xyz)/(data.areas.size*(len(data.z_edges)-1)) if xyz else 'NA'})
 write(OUT/'nonoverlap_summary.csv',occ)
 longest=longest_zero_run(cd.sum(1),days);all1=next(r for r in summ if r['period']=='all' and r['window_kind']=='daily_sliding');all3=next(r for r in summ if r['period']=='all' and r['window_kind']=='three_day_sliding');tr1=next(r for r in trans if r['period']=='all' and r['target']=='future_1day');tr3=next(r for r in trans if r['period']=='all' and r['target']=='future_3day_sliding')
 protocol={'source_sha256':data.metadata['source_sha256'],'calendar':[days[0],days[-1]],'days':len(days),'levels':'C+D with C and D separately conserved','model_context':'7 overlapping frames x 3-day history = unique D-9:D-1; target is future 1 day','production_status':'opinion_valid only; unknown retained; not monitoring completeness','training_runs':0,'optimizer_updates':0,'three_day_partition':'split windows entirely contained in period; all may cross years','transition':'history [i-3,i), target [i] or [i,i+3); i>=9; disjoint'};dump(OUT/'protocol.json',protocol)
 checks={'days':len(days),'level_totals':daily.sum(0).tolist(),'expected_level_totals':[6553,6088,637,54],'daily_CD_conserved':int(cd.sum())==691,'sliding_3d_windows':len(days)-2,'event_bins_conserved':all(r['windows']==r['empty_CD']+r['one_event']+r['two_events']+r['three_to_five_events']+r['six_plus_events'] for r in summ),'training_runs':0,'optimizer_updates':0,'transition_no_overlap':True};dump(OUT/'numeric_checks.json',checks)
 lines=['# CD一日与三日空窗及预测可行性','', '> 目录无记录不等于确认无物理事件；生产记录有效也不等于监测完整。以下只描述规范目录。','', '## 实算摘要','',f"- 1435个日历日中，C+D空日{all1['empty_CD']}天（{all1['empty_pct']:.2f}%）；完整连续三日滑动窗1433个，空窗{all3['empty_CD']}个（{all3['empty_pct']:.2f}%）。最长连续CD零记录段为{longest['length_days']}天（{longest['start']}至{longest['end']}）。",f"- 可训练日期（i>=9）上，过去3日有无CD直接预测未来1日：恒零准确率{tr1['zero_baseline_accuracy']:.3f}、召回0；历史持久性precision/recall/F1={tr1['persistence_precision']:.3f}/{tr1['persistence_recall']:.3f}/{tr1['persistence_f1']:.3f}。",f"- 过去3日预测未来3日滑动目标：恒零准确率{tr3['zero_baseline_accuracy']:.3f}；历史持久性precision/recall/F1={tr3['persistence_precision']:.3f}/{tr3['persistence_recall']:.3f}/{tr3['persistence_f1']:.3f}。三日目标相互重叠，不可把{tr3['n']}个窗口当独立样本。",'', '## 可行性判断','', '- 大量空窗意味着“是否发生”具有明显类别不平衡，恒零准确率必须与召回同时报告；仅看准确率没有意义。历史持久性若有召回但precision有限，说明过去3日是否有CD是信息而非充分预测器。','- 三日聚合可减少空目标，却改变当前模型的**未来1日**任务并引入重叠相关；不能拿三日结果直接替代日级任务指标。','- 非空三日窗实际占据格数及占域比例见`nonoverlap_summary.csv`。日级或三日“不空”仍不等于5m空间标签稠密，因此“发生概率＋条件位置”的两阶段表述在统计上可讨论，但本审计不能证明任一神经网络必然成功。','', '## 文件','', '- `daily_counts.csv`：1435日；`window_summary.csv`：全期/分期/逐年的一日、滑动三日和固定不重叠三日统计，并列C/D各自空窗；','- `transition_tables.csv`：过去3日→未来1/3日2×2及基线指标；','- `nonoverlap_summary.csv`：非空三日窗空间占据；`protocol.json`、`numeric_checks.json`。','', '完成后停止；无训练、无阈值/模型/目标搜索。'];(OUT/'README_中文.md').write_text('\n'.join(lines),encoding='utf8')
 files=[p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps({'daily_empty_pct':all1['empty_pct'],'three_day_empty_pct':all3['empty_pct'],'future1':tr1,'future3':tr3,'longest':longest},ensure_ascii=False))
if __name__=='__main__':main()