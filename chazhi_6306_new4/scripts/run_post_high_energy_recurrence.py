"""固定尺度只读检验；不导入或调用任何模型。"""
from __future__ import annotations
import csv,json,sys,time,hashlib
from datetime import datetime,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from post_high_energy_recurrence import *
OUT=ROOT/'results/post_high_energy_recurrence_v1';FIG=OUT/'figures'
plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
def write(name,rows):
 rows=list(rows);keys=list(dict.fromkeys(k for r in rows for k in r));p=OUT/name
 with p.open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,keys,restval='NA');w.writeheader();w.writerows(rows)
def dump(name,x):(OUT/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def main():
 t0=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);FIG.mkdir(exist_ok=True);source_before=sha(SOURCE);model_files=list((ROOT/'results').glob('**/*.pt'));model_before={str(p.relative_to(ROOT)):sha(p) for p in model_files};rows=load_events();cat=Catalogue(rows);prod,face=load_context();g=np.array([r['g'] for r in rows]);assert tuple(np.bincount(g,minlength=4))==(6553,6088,637,54) and len(rows)==13332
 anchors_by={'D':[r for r in rows if r['g']==3],'C':[r for r in rows if r['g']==2],'CD':[r for r in rows if r['g']>=2]};anchor_rows=[];prepost=[];rec=[];support=[]
 for aname,anchors in anchors_by.items():
  for a in anchors:
   center=(a['x'],a['y'],a['z']);same=int(sum(r['sec']==a['sec'] for r in rows)-1);base={'anchor_group':aname,'source_row':a['source_row'],'timestamp':a['timestamp'],'split':a['split'],'level':LEVELS[a['g']],'x':a['x'],'y':a['y'],'z':a['z'],'energy_j':a['energy'],'same_timestamp_other_events':same}
   if aname=='D':
    future=np.flatnonzero(cat.sec>a['sec']);cd=future[g[future]>=2];dd=future[g[future]==3]
    for label,ids in (('CD',cd),('D',dd)):
     if len(ids):
      d3=np.linalg.norm(cat.xyz[ids]-np.array(center),axis=1);d2=np.linalg.norm(cat.xy[ids]-np.array(center[:2]),axis=1);k=int(np.lexsort((d3,cat.sec[ids]))[0]);base.update({f'next_{label}_dt_days':(cat.sec[ids[k]]-a['sec'])/86400,f'next_{label}_distance_3d_m':d3[k],f'next_{label}_distance_xy_m':d2[k]})
    for group in ('D','C','CD','AB','all'):
     for side,post in (('pre',False),('post',True)):
      q=cat.stats(center,a['t'],40,3,group,post);base[f'{side}_{group}_count']=q['count'];base[f'{side}_{group}_energy_sum']=q['energy_sum'];base[f'{side}_{group}_energy_max']=q['energy_max']
    anchor_rows.append(base)
   for radius in RADII:
    for days in WINDOWS:
     full=complete(a['t'],days,a['split']);postok=complete(a['t'],days,a['split'],False)
     for projection in ('3D','XY'):
      for outcome in ('D','C','CD','AB','all'):
       before=cat.stats(center,a['t'],radius,days,outcome,False,projection);after=cat.stats(center,a['t'],radius,days,outcome,True,projection)
       rec.append({**base,'radius_m':radius,'window_days':days,'projection':projection,'outcome':outcome,'complete_post':postok,'complete_pair':full,'post_count':after['count'],'post_any':int(after['count']>0),'post_energy_sum':after['energy_sum'],'post_energy_max':after['energy_max']})
       if full:
        glo_pre=cat.stats(center,a['t'],1e9,days,outcome,False,projection);glo_post=cat.stats(center,a['t'],1e9,days,outcome,True,projection)
        prepost.append({**base,'radius_m':radius,'window_days':days,'projection':projection,'outcome':outcome,'pre_count':before['count'],'post_count':after['count'],'pre_rate':before['count']/days,'post_rate':after['count']/days,'rate_difference':(after['count']-before['count'])/days,'global_pre_count':glo_pre['count'],'global_post_count':glo_post['count'],'pre_local_share':before['count']/glo_pre['count'] if glo_pre['count'] else 'NA','post_local_share':after['count']/glo_post['count'] if glo_post['count'] else 'NA','pre_energy_sum':before['energy_sum'],'post_energy_sum':after['energy_sum'],'energy_sum_difference':after['energy_sum']-before['energy_sum'],'pre_energy_max':before['energy_max'],'post_energy_max':after['energy_max']})
  support.append({'anchor_group':aname,'anchors':len(anchors),'train':sum(a['split']=='train' for a in anchors),'validation':sum(a['split']=='validation' for a in anchors),'evaluation':sum(a['split']=='evaluation' for a in anchors)})
 # 互斥环带（3D）
 rings=[]
 for a in anchors_by['D']:
  for days in (1.,3.,7.):
   if not complete(a['t'],days,a['split']):continue
   ids=np.asarray(cat.tree3.query_ball_point((a['x'],a['y'],a['z']),80),int);dt=cat.sec[ids]-a['sec'];ids=ids[interval_mask(dt,days,True)]
   dist=np.linalg.norm(cat.xyz[ids]-np.array((a['x'],a['y'],a['z'])),axis=1)
   for lo,hi in ((0,20),(20,40),(40,80)):
    for outcome in ('CD','AB','all'):
     m=(dist>lo)&(dist<=hi)&mask_group(g[ids],outcome);rings.append({'source_row':a['source_row'],'split':a['split'],'window_days':days,'ring_m':f'({lo},{hi}]','outcome':outcome,'count':int(m.sum()),'rate':float(m.sum()/days)})
 # 主尺度固定匹配
 matched=[];match_anchor=[]
 for a in anchors_by['D']:
  if not complete(a['t'],3,a['split']):continue
  prev=(a['t'].date()-timedelta(days=1)).isoformat();status=prod.get(prev,'未知');fd=abs(a['x']-face[prev]) if prev in face else None;fbin='未知' if fd is None else f'{int(fd//50)*50}-{int(fd//50)*50+50}';ab7=cat.stats((a['x'],a['y'],a['z']),a['t'],40,7,'AB',False)['count'];abin='0' if ab7==0 else '1-5' if ab7<=5 else '>=6';cands=[]
  for off in list(range(-60,0))+list(range(1,61)):
   t=a['t']+timedelta(days=off)
   if split_at(t)!=a['split'] or not complete(t,3,a['split']):continue
   p=(t.date()-timedelta(days=1)).isoformat();s=prod.get(p,'未知');d=abs(a['x']-face[p]) if p in face else None;b='未知' if d is None else f'{int(d//50)*50}-{int(d//50)*50+50}';n=cat.stats((a['x'],a['y'],a['z']),t,40,7,'AB',False)['count'];nb='0' if n==0 else '1-5' if n<=5 else '>=6'
   if (s,b,nb)==(status,fbin,abin):cands.append((abs(off),t,off,d,n))
  cands.sort(key=lambda q:(q[0],q[1]));cands=cands[:5];ap={o:cat.stats((a['x'],a['y'],a['z']),a['t'],40,3,o,True)['count']/3 for o in ('CD','AB','all')};row={'source_row':a['source_row'],'month':a['t'].strftime('%Y-%m'),'split':a['split'],'status':status,'face_distance_m':fd,'face_bin':fbin,'prior7_ab_count':ab7,'ab_bin':abin,'controls':len(cands),**{f'anchor_{o}_rate':ap[o] for o in ap}}
  for _,t,off,d,n in cands:
   exact=int(any(r['sec']==t.timestamp() and r['g']>=2 for r in rows));q={o:cat.stats((a['x'],a['y'],a['z']),t,40,3,o,True)['count']/3 for o in ('CD','AB','all')};matched.append({'anchor_source_row':a['source_row'],'anchor_timestamp':a['timestamp'],'control_timestamp':t.isoformat(),'offset_days':off,'status':status,'face_distance_m':d,'prior7_ab_count':n,'simultaneous_cd_exposure':exact,**{f'control_{o}_rate':q[o] for o in q}})
  if cands:
   z=[r for r in matched if r['anchor_source_row']==a['source_row']];row.update({f'control_{o}_rate':float(np.mean([r[f"control_{o}_rate"] for r in z])) for o in ('CD','AB','all')});row.update({f'matched_difference_{o}':row[f'anchor_{o}_rate']-row[f'control_{o}_rate'] for o in ('CD','AB','all')})
  match_anchor.append(row)
 summary=[]
 for aname in anchors_by:
  for split in ('all','train','validation','evaluation'):
   for radius in RADII:
    for days in WINDOWS:
     for projection in ('3D','XY'):
      for outcome in ('D','C','CD','AB','all'):
       z=[r for r in rec if r['anchor_group']==aname and r['radius_m']==radius and r['window_days']==days and r['projection']==projection and r['outcome']==outcome and r['complete_post'] and (split=='all' or r['split']==split)];p=[r for r in prepost if r['anchor_group']==aname and r['radius_m']==radius and r['window_days']==days and r['projection']==projection and r['outcome']==outcome and (split=='all' or r['split']==split)]
       if z:summary.append({'anchor_group':aname,'split':split,'radius_m':radius,'window_days':days,'projection':projection,'outcome':outcome,'complete_post_anchors':len(z),'recurrence_anchors':sum(r['post_any'] for r in z),'recurrence_fraction':np.mean([r['post_any'] for r in z]),'post_events':sum(r['post_count'] for r in z),'post_rate':sum(r['post_count'] for r in z)/(len(z)*days),'complete_paired_anchors':len(p),'pre_rate':np.mean([r['pre_rate'] for r in p]) if p else 'NA','paired_post_rate':np.mean([r['post_rate'] for r in p]) if p else 'NA','paired_rate_difference':np.mean([r['rate_difference'] for r in p]) if p else 'NA','pre_local_share_pooled':sum(r['pre_count'] for r in p)/sum(r['global_pre_count'] for r in p) if p and sum(r['global_pre_count'] for r in p) else 'NA','post_local_share_pooled':sum(r['post_count'] for r in p)/sum(r['global_post_count'] for r in p) if p and sum(r['global_post_count'] for r in p) else 'NA','pre_energy_sum_mean':np.mean([r['pre_energy_sum'] for r in p]) if p else 'NA','post_energy_sum_mean':np.mean([r['post_energy_sum'] for r in p]) if p else 'NA','pre_energy_max_mean':np.mean([r['pre_energy_max'] for r in p]) if p else 'NA','post_energy_max_mean':np.mean([r['post_energy_max'] for r in p]) if p else 'NA'})
 primary=[r|{'month':r['timestamp'][:7]} for r in prepost if r['anchor_group']=='D' and r['radius_m']==40 and r['window_days']==3 and r['projection']=='3D' and r['outcome'] in ('D','CD','AB','all')];intervals=[]
 for o in ('D','CD','AB','all'):
  z=[r for r in primary if r['outcome']==o];intervals.append({'analysis':'pre_minus_post','outcome':o,**bootstrap_month(z,'post_rate','pre_rate')})
 z=[r for r in match_anchor if r['controls']>0]
 for o in ('CD','AB','all'):intervals.append({'analysis':'anchor_minus_matched_control','outcome':o,**bootstrap_month(z,f'anchor_{o}_rate',f'control_{o}_rate')})
 write('anchor_events.csv',anchor_rows);write('recurrence_summary.csv',summary);write('pre_post_summary.csv',prepost);write('matched_controls.csv',matched);write('matched_summary.csv',match_anchor);write('paired_gain_intervals.csv',intervals);write('support_summary.csv',support);write('ring_summary.csv',rings)
 # 静态图
 mainrows=[r for r in summary if r['anchor_group']=='D' and r['split']=='all' and r['radius_m']==40 and r['window_days']==3 and r['projection']=='3D'];fig,ax=plt.subplots(1,2,figsize=(11,4),layout='constrained');outs=('D','CD','AB','all');x=np.arange(4);pre=[next(r for r in mainrows if r['outcome']==o)['pre_rate'] for o in outs];post=[next(r for r in mainrows if r['outcome']==o)['paired_post_rate'] for o in outs];ax[0].bar(x-.18,pre,.36,label='前3日');ax[0].bar(x+.18,post,.36,label='后3日');ax[0].set_xticks(x,outs);ax[0].set_ylabel('事件/(锚窗·日)');ax[0].legend();ax[0].set_title('D锚点40m三维邻域')
 heat=np.array([[next(r for r in summary if r['anchor_group']=='D' and r['split']=='all' and r['radius_m']==rr and r['window_days']==ww and r['projection']=='3D' and r['outcome']=='CD')['paired_rate_difference'] for ww in WINDOWS] for rr in RADII],float);im=ax[1].imshow(heat,aspect='auto',cmap='coolwarm');ax[1].set_xticks(range(len(WINDOWS)),WINDOWS);ax[1].set_yticks(range(len(RADII)),RADII);ax[1].set_xlabel('窗口(日)');ax[1].set_ylabel('半径(m)');ax[1].set_title('CD 后-前频次率差');fig.colorbar(im,ax=ax[1]);fig.savefig(FIG/'主尺度前后与敏感性.png',dpi=180);fig.savefig(FIG/'主尺度前后与敏感性.pdf');plt.close(fig)
 # 最多4个预注册早期例图
 examples=[]
 for has in (1,0):
  candidates=[r for r in anchor_rows if complete(datetime.fromisoformat(r['timestamp']),3,r['split']) and int(r['post_CD_count']>0)==has][:2];examples+=candidates
 for n,a in enumerate(examples,1):
  t=datetime.fromisoformat(a['timestamp']);ids=np.asarray(cat.tree3.query_ball_point((a['x'],a['y'],a['z']),80),int);dt=(cat.sec[ids]-t.timestamp())/86400;m=(dt>=-3)&(dt<=3);ids=ids[m];dt=dt[m];fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained');ax[0].scatter(cat.xyz[ids,0]-a['x'],cat.xyz[ids,1]-a['y'],c=dt,cmap='coolwarm');ax[0].set(xlabel='ΔX(m)',ylabel='ΔY(m)',title='XY');ax[1].scatter(cat.xyz[ids,0]-a['x'],cat.xyz[ids,2]-a['z'],c=dt,cmap='coolwarm');ax[1].set(xlabel='ΔX(m)',ylabel='ΔZ(m)',title='XZ');fig.suptitle(f"{a['timestamp']} D锚；色标为相对日");fig.savefig(FIG/f'例图_{n}.png',dpi=180);fig.savefig(FIG/f'例图_{n}.pdf');plt.close(fig)
 prot={'status':'completed_and_stopped','source_sha256':source_before,'domain':'config/domain.json完整长方体','primary':'D -> CD, 3D radius 40m, pre[-3d,0), post(0,3d]','sensitivities':{'radii_m':RADII,'windows_days':WINDOWS,'projection':['3D','XY'],'rings_m':['(0,20]','(20,40]','(40,80]']},'matching':'same split; +/-1..60 integer days; exact D-1 production status, 50m face-distance bin, prior7d local AB bin; max5','training_runs':0,'model_forward_runs':0};dump('protocol.json',prot)
 source_after=sha(SOURCE);model_after={str(p.relative_to(ROOT)):sha(p) for p in model_files};checks={'source_unchanged':source_before==source_after,'models_unchanged':model_before==model_after,'events':len(rows),'level_counts':dict(zip(LEVELS,map(int,np.bincount(g,minlength=4)))),'d_anchors':len(anchors_by['D']),'same_timestamp_pairs_excluded':True,'primary_complete_pairs':sum(r['anchor_group']=='D' and r['radius_m']==40 and r['window_days']==3 and r['projection']=='3D' and r['outcome']=='CD' for r in prepost),'matched_anchors':sum(r['controls']>0 for r in match_anchor),'unmatched_anchors':sum(r['controls']==0 for r in match_anchor),'training_runs':0,'model_forward_runs':0};dump('numeric_checks.json',checks);dump('runtime.json',{'seconds':time.perf_counter()-t0,'device':'CPU sparse cKDTree','status':'completed_and_stopped'})
 lookup={(r['analysis'],r['outcome']):r for r in intervals};main=next(r for r in mainrows if r['outcome']=='CD');lines=['# 高能事件后局部复发与频次变化：固定尺度只读检验','',f"状态：`completed_and_stopped`。规范目录{len(rows)}条，D锚点{len(anchors_by['D'])}条；训练0、模型前向0。",'', '## 主结果：D后40m三维邻域、3日','',f"- 完整前后窗D锚点：{main['complete_paired_anchors']}；CD前率={main['pre_rate']:.4f}、后率={main['paired_post_rate']:.4f}事件/(锚窗·日)，后-前={main['paired_rate_difference']:.4f}。",f"- 完整后窗复发：{main['recurrence_anchors']}/{main['complete_post_anchors']}个锚点后3日40m内至少一个CD；这足以否定‘绝不再发生’，不单独判定平均概率方向。",f"- 月块bootstrap后-前CD率差：{lookup[('pre_minus_post','CD')]['point']:.4f} [{lookup[('pre_minus_post','CD')]['low']:.4f}, {lookup[('pre_minus_post','CD')]['high']:.4f}]。",f"- 严格匹配可用锚点{checks['matched_anchors']}、无匹配{checks['unmatched_anchors']}；匹配后CD锚-参照率差={lookup[('anchor_minus_matched_control','CD')]['point'] if lookup[('anchor_minus_matched_control','CD')]['point'] is not None else 'NA'}。",'', '## 分开回答四类变化','']
 for o,cn in (('D','高能D复发'),('AB','AB频次'),('all','总频次')):
  r=next(x for x in mainrows if x['outcome']==o);lines.append(f"- {cn}：前率{r['pre_rate']:.4f}，后率{r['paired_post_rate']:.4f}，后-前{r['paired_rate_difference']:.4f}；同期全域活动中的局部占比由{r['pre_local_share_pooled'] if r['pre_local_share_pooled']!='NA' else 'NA'}变为{r['post_local_share_pooled'] if r['post_local_share_pooled']!='NA' else 'NA'}。")
 lines.append('- 能量（平均每锚窗局部总能量 / 最大单事件能量）：')
 for o,cn in (('D','D'),('CD','CD'),('AB','AB'),('all','全部')):
  r=next(x for x in mainrows if x['outcome']==o);lines.append(f"  - {cn}：总能量和 {r['pre_energy_sum_mean']:.3f} -> {r['post_energy_sum_mean']:.3f} J；最大单事件 {r['pre_energy_max_mean']:.3f} -> {r['post_energy_max_mean']:.3f} J。")
 lines+= ['', '## 解释边界','', '- 主尺度在分析前固定；其他半径/窗口、XY投影和环带均为探索性敏感性，不按最有利结果选择。','- 匹配只控制已有生产状态、工作面轴向距离箱及历史AB活动箱；参照可复用/重叠，不能消除回归均值或所有时空混杂，因此不是因果证明。','- 频次不是能量库存；高能量下降、AB频次上升或周边增强可以并存。80m核会覆盖多个潜在破裂体，本结果不授权修改现有预测场。','- 无记录不等于真实无事件；监测完整性、定位误差、Z绝对基准仍pending。半径不是震源破裂半径。D仅54条，分期更稀疏。','- 详细固定尺度、分期、能级与能量结果见CSV；静态图采用原始稀疏事件，不用KDE替代同位置。'];(OUT/'README_中文.md').write_text('\n'.join(lines)+'\n',encoding='utf8');dump('source_manifest.json',{'source':str(SOURCE.relative_to(ROOT)),'source_sha256':source_before,'production_sha256':sha(ROOT/'data/reference/production_daily.csv'),'face_positions_sha256':sha(ROOT/'data/reference/mining_positions_calibrated.csv')});dump('completion.json',{'status':'completed_and_stopped',**checks});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text('\n'.join(f'{sha(p)}  {p.relative_to(OUT).as_posix()}' for p in sorted(files))+'\n',encoding='utf8');print(json.dumps({'status':'completed_and_stopped','D_anchors':54,'matched':checks['matched_anchors']},ensure_ascii=False))
if __name__=='__main__':main()