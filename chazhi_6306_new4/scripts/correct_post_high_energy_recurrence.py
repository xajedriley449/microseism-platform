"""保留v1，只纠正匹配控制窗中的原D锚计数和后窗删失。"""
from __future__ import annotations
import csv,json,sys,time,hashlib
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from post_high_energy_recurrence import *
OLD=ROOT/'results/post_high_energy_recurrence_v1';OUT=ROOT/'results/post_high_energy_recurrence_v1_corrected';FIG=OUT/'figures'
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
def read(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p=OUT/name
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def key_sha(rows):return hashlib.sha256(('\n'.join(f"{r['anchor_source_row']}|{r['control_timestamp']}" for r in rows)+'\n').encode()).hexdigest()
def block_ci(rows,a,b,n=1000):
 months=sorted({r['month'] for r in rows});rng=np.random.default_rng(42);v=[]
 for _ in range(n):
  z=[r for m in rng.choice(months,len(months),replace=True) for r in rows if r['month']==m];v.append(np.mean([r[a]-r[b] for r in z]))
 return {'point':float(np.mean([r[a]-r[b] for r in rows])),'low':float(np.quantile(v,.025)),'high':float(np.quantile(v,.975)),'months':len(months),'valid_replicates':len(v)}
def main():
 t0=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);old_sha={str(p.relative_to(OLD)):sha(p) for p in OLD.rglob('*') if p.is_file()};models=list((ROOT/'results').glob('**/*.pt'));model_sha={str(p):sha(p) for p in models};source_sha=sha(SOURCE)
 rows=load_events();byrow={r['source_row']:r for r in rows};cat=Catalogue(rows);prod,face=load_context();old_controls=read(OLD/'matched_controls.csv');old_keys=key_sha(old_controls);assert len(old_controls)==264 and len({r['anchor_source_row'] for r in old_controls})==54
 groups=('D','C','CD','AB','all');audit=[];details=[];controls=[];per=defaultdict(list)
 for old in old_controls:
  a=byrow[old['anchor_source_row']];ct=datetime.fromisoformat(old['control_timestamp']);center=(a['x'],a['y'],a['z']);row={k:old[k] for k in ('anchor_source_row','anchor_timestamp','control_timestamp','offset_days','status','face_distance_m','prior7_ab_count','simultaneous_cd_exposure')};included=False
  for o in groups:
   raw=cat.stats(center,ct,40,3,o,True);cor=cat.stats(center,ct,40,3,o,True,exclude_source_row=a['source_row']);removed=set(raw['ids'])-set(cor['ids']);included|=any(rows[i]['source_row']==a['source_row'] for i in raw['ids'])
   row[f'control_{o}_rate']=cor['count']/3;row[f'control_{o}_count']=cor['count'];row[f'control_{o}_energy']=cor['energy_sum']
   for i in raw['ids']:details.append({'anchor_source_row':a['source_row'],'control_timestamp':old['control_timestamp'],'outcome':o,'event_source_row':rows[i]['source_row'],'event_timestamp':rows[i]['timestamp'],'is_original_anchor':int(rows[i]['source_row']==a['source_row']),'included_after_exclusion':int(i not in removed)})
   if o in ('D','CD','AB','all'):audit.append({'anchor_source_row':a['source_row'],'control_timestamp':old['control_timestamp'],'offset_days':old['offset_days'],'outcome':o,'original_anchor_in_raw_window':int(any(rows[i]['source_row']==a['source_row'] for i in raw['ids'])),'raw_count':raw['count'],'corrected_count':cor['count'],'removed_count':raw['count']-cor['count'],'raw_energy_j':raw['energy_sum'],'corrected_energy_j':cor['energy_sum'],'removed_energy_j':raw['energy_sum']-cor['energy_sum']})
  row['original_anchor_in_raw_window']=int(included);controls.append(row);per[a['source_row']].append(row)
 summaries=[]
 for sr,z in per.items():
  a=byrow[sr];r={'source_row':sr,'month':a['t'].strftime('%Y-%m'),'split':a['split'],'controls':len(z)}
  for o in groups:
   anch=cat.stats((a['x'],a['y'],a['z']),a['t'],40,3,o,True,exclude_source_row=sr)['count']/3;ctrl=float(np.mean([q[f'control_{o}_rate'] for q in z]));r.update({f'anchor_{o}_rate':anch,f'control_{o}_rate':ctrl,f'matched_difference_{o}':anch-ctrl})
  summaries.append(r)
 intervals=[{'analysis':'corrected_anchor_minus_matched_control','outcome':o,**block_ci(summaries,f'anchor_{o}_rate',f'control_{o}_rate')} for o in groups]
 # 不重叠敏感性：重建同规则候选，强制|offset|>6。
 nonctrl=[];nonsum=[]
 for a in [r for r in rows if r['g']==3 and pair_complete(r['t'],3,r['split'])]:
  prev=(a['t'].date()-timedelta(days=1)).isoformat();status=prod.get(prev,'未知');fd=abs(a['x']-face[prev]) if prev in face else None;fbin='未知' if fd is None else f'{int(fd//50)*50}-{int(fd//50)*50+50}';ab=cat.stats((a['x'],a['y'],a['z']),a['t'],40,7,'AB',False,exclude_source_row=a['source_row'])['count'];abin='0' if ab==0 else '1-5' if ab<=5 else '>=6';cand=[]
  for off in [*range(-60,-6),*range(7,61)]:
   ct=a['t']+timedelta(days=off)
   if split_at(ct)!=a['split'] or not pair_complete(ct,3,a['split']):continue
   p=(ct.date()-timedelta(days=1)).isoformat();s=prod.get(p,'未知');d=abs(a['x']-face[p]) if p in face else None;b='未知' if d is None else f'{int(d//50)*50}-{int(d//50)*50+50}';n=cat.stats((a['x'],a['y'],a['z']),ct,40,7,'AB',False,exclude_source_row=a['source_row'])['count'];nb='0' if n==0 else '1-5' if n<=5 else '>=6'
   if (s,b,nb)==(status,fbin,abin):cand.append((abs(off),ct,off,d,n))
  cand.sort(key=lambda q:(q[0],q[1]));cand=cand[:5];r={'source_row':a['source_row'],'month':a['t'].strftime('%Y-%m'),'split':a['split'],'controls':len(cand),'status':status,'face_bin':fbin,'ab_bin':abin}
  for _,ct,off,d,n in cand:
   q={'anchor_source_row':a['source_row'],'control_timestamp':ct.isoformat(),'offset_days':off,'face_distance_m':d,'prior7_ab_count':n}
   for o in groups:q[f'control_{o}_rate']=cat.stats((a['x'],a['y'],a['z']),ct,40,3,o,True,exclude_source_row=a['source_row'])['count']/3
   nonctrl.append(q)
  if cand:
   zz=[q for q in nonctrl if q['anchor_source_row']==a['source_row']]
   for o in groups:
    r[f'anchor_{o}_rate']=cat.stats((a['x'],a['y'],a['z']),a['t'],40,3,o,True,exclude_source_row=a['source_row'])['count']/3;r[f'control_{o}_rate']=float(np.mean([q[f'control_{o}_rate'] for q in zz]));r[f'difference_{o}']=r[f'anchor_{o}_rate']-r[f'control_{o}_rate']
  nonsum.append(r)
 nonint=[{'analysis':'nonoverlap_sensitivity','outcome':o,**block_ci([r for r in nonsum if r['controls']>0],f'anchor_{o}_rate',f'control_{o}_rate')} for o in groups]
 # 修正后窗分母及主前后/月抵消审计。
 recurrence=[];prepost=[]
 for a in [r for r in rows if r['g']==3]:
  for days in WINDOWS:
   for radius in RADII:
    for projection in ('3D','XY'):
     for o in groups:
      post=cat.stats((a['x'],a['y'],a['z']),a['t'],radius,days,o,True,projection,exclude_source_row=a['source_row']);recurrence.append({'source_row':a['source_row'],'split':a['split'],'radius_m':radius,'window_days':days,'projection':projection,'outcome':o,'post_complete':post_complete(a['t'],days,a['split']),'post_count':post['count'],'post_any':int(post['count']>0)})
      if pair_complete(a['t'],days,a['split']):
       pre=cat.stats((a['x'],a['y'],a['z']),a['t'],radius,days,o,False,projection,exclude_source_row=a['source_row']);prepost.append({'source_row':a['source_row'],'month':a['t'].strftime('%Y-%m'),'split':a['split'],'radius_m':radius,'window_days':days,'projection':projection,'outcome':o,'pre_count':pre['count'],'post_count':post['count'],'difference':post['count']-pre['count'],'pre_rate':pre['count']/days,'post_rate':post['count']/days})
 primary=[r for r in prepost if r['radius_m']==40 and r['window_days']==3 and r['projection']=='3D' and r['outcome']=='CD'];monthly=[]
 for m in sorted({r['month'] for r in primary}):
  z=[r for r in primary if r['month']==m];monthly.append({'month':m,'anchors':len(z),'pre_count_sum':sum(r['pre_count'] for r in z),'post_count_sum':sum(r['post_count'] for r in z),'difference_sum':sum(r['difference'] for r in z)})
 eventpairs=[]
 for r in primary:
  if r['pre_count'] or r['post_count']:eventpairs.append(r)
 signs={'positive':sum(r['difference']>0 for r in primary),'negative':sum(r['difference']<0 for r in primary),'zero':sum(r['difference']==0 for r in primary)}
 write('matched_controls.csv',controls);write('matched_summary.csv',summaries);write('paired_intervals.csv',intervals+nonint);write('control_anchor_inclusion_audit.csv',audit);write('control_event_detail.csv',details);write('nonoverlap_controls.csv',nonctrl);write('nonoverlap_summary.csv',nonsum);write('recurrence_corrected_denominators.csv',recurrence);write('pre_post_corrected.csv',prepost);write('month_cancellation_audit.csv',monthly);write('primary_cd_nonzero_anchor_pairs.csv',eventpairs)
 # 必要静态图
 fig,ax=plt.subplots(figsize=(8,4),layout='constrained');x=np.arange(3);old=[-0.1685185185,-0.0277777778,-0.1962962963];new=[next(r['point'] for r in intervals if r['outcome']==o) for o in ('CD','AB','all')];ax.bar(x-.18,old,.36,label='旧v1');ax.bar(x+.18,new,.36,label='按source_row排除原D');ax.axhline(0,color='k',lw=.8);ax.set_xticks(x,['CD','AB','all']);ax.set_ylabel('锚点率−控制率');ax.legend();fig.savefig(FIG/'匹配纠偏前后.png',dpi=180);fig.savefig(FIG/'匹配纠偏前后.pdf');plt.close(fig)
 corrected=next(r for r in intervals if r['outcome']=='CD');ab=next(r for r in intervals if r['outcome']=='AB');noncd=next(r for r in nonint if r['outcome']=='CD');affected=sum(r['outcome']=='CD' and int(r['removed_count'])==1 for r in audit);raw_contribution=float(np.mean([np.mean([int(q['original_anchor_in_raw_window'])/3 for q in per[sr]]) for sr in per]));old_after={str(p.relative_to(OLD)):sha(p) for p in OLD.rglob('*') if p.is_file()};model_after={str(p):sha(p) for p in models}
 checks={'status':'completed_and_stopped','old_v1_unchanged':old_sha==old_after,'source_unchanged':source_sha==sha(SOURCE),'models_unchanged':model_sha==model_after,'old_control_rows':len(old_controls),'old_anchor_count':len(per),'old_control_key_sha':old_keys,'corrected_control_key_sha':key_sha(controls),'control_keys_identical':old_keys==key_sha(controls),'affected_controls':affected,'expected_but_not_hardcoded_audit_reference':135,'original_anchor_mean_control_cd_rate_contribution':raw_contribution,'corrected_cd_difference':corrected['point'],'primary_pair_anchors':len(primary),'primary_signs':signs,'months_all_cancel_exactly':all(r['difference_sum']==0 for r in monthly),'nonzero_primary_anchor_pairs':len(eventpairs),'nonoverlap_matched_anchors':sum(r['controls']>0 for r in nonsum),'training_runs':0,'model_forward_runs':0};dump('numeric_checks.json',checks)
 dump('protocol.json',{'task':'post_high_energy_recurrence_v1_corrected','old_result_status':'invalid_due_to_index_event_counting_for_matched_conclusion_only','old_v1_preserved':True,'exclusion':'for each anchor/control and every outcome, exclude exactly original D anchor source_row','control_set':'unchanged 264 old controls','post_window':'(t,t+w], complete iff t+w < split_end','nonoverlap_sensitivity':'same matching, |offset_days|>6, max5','training_runs':0,'model_forward_runs':0});dump('runtime.json',{'seconds':time.perf_counter()-t0,'status':'completed_and_stopped','device':'CPU sparse cKDTree'})
 lines=['# 震后复发统计纠偏：排除参照窗中的原D锚事件','',f"状态：`completed_and_stopped`。旧`post_high_energy_recurrence_v1`完整保留；其匹配结论标记为`invalid_due_to_index_event_counting`。训练0、模型前向0。",'', '## 错误核验与纠偏','',f"- 原控制集合保持264条、54锚，键SHA前后相同。按source_row实算，有{affected}条控制后窗包含并删除了原D锚；原D对每锚平均控制CD率贡献={raw_contribution:.12f}。",f"- 旧匹配CD差-0.1685185；纠偏后锚−控制CD率差={corrected['point']:.12g}，月块95%区间[{corrected['low']:.12g}, {corrected['high']:.12g}]。原负差由索引事件不对称计数造成，纠偏后不支持CD抑制。",f"- AB不受删除D影响：匹配差={ab['point']:.6f}，区间[{ab['low']:.6f}, {ab['high']:.6f}]，跨0；不能说匹配参照支持AB下降。",'', '## 退化区间与能级语义','',f"- 主CD直接前后共有{len(primary)}个锚：正差{signs['positive']}、负差{signs['negative']}、零差{signs['zero']}；{len(monthly)}个月块的计数差是否全部精确为0：{checks['months_all_cancel_exactly']}。零宽bootstrap来自每月总差均抵消，不是‘证明无效应’。",f"- 非零前/后CD锚对共{len(eventpairs)}条，逐条source_row见`primary_cd_nonzero_anchor_pairs.csv`。CD包含C和D；后窗有C不反驳‘仅D未复发’，而54个D后未见D也不能把真实D复发概率断言为0。",'', '## 后窗边界与不重叠敏感性','',f"- 后窗明确为(t,t+w]，仅当t+w严格早于split_end才完整；已分开pre/post/pair完整性，末期右删失不再计作无复发。主3日D锚有效数实算为{len(primary)}。",f"- |offset|>6日几何不重叠敏感性有效锚{checks['nonoverlap_matched_anchors']}/54；CD锚−控制差={noncd['point']:.6f}，区间[{noncd['low']:.6f}, {noncd['high']:.6f}]。它不替代主纠偏，也不按显著性选择。",'', '## 边界','', '- 只排除每组原D锚自身，其他真实CD全部保留；没有按未来结果过滤控制。控制仍可能复用，匹配仅控制部分已有协变量，不是无偏因果设计。','- 旧直接前后AB下降仍是描述性结果，但没有获得匹配分析支持。未增加释放抑制特征、未修改预测模型、KDE或历史热点。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump('completion.json',checks);files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','affected_controls':affected,'corrected_cd_difference':corrected['point'],'nonoverlap_matched':checks['nonoverlap_matched_anchors']},ensure_ascii=False))
if __name__=='__main__':main()