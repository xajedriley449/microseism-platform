"""仅从冻结缓存补齐月度、bootstrap、重组缓存与固定案例图。"""
from pathlib import Path
import sys,csv,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from vertical_projection_baseline import load_projection_data
from vertical_dynamic_height_blend import blend_height
O=ROOT/'results/vertical_dynamic_height_blend_v1';OLD=ROOT/'results/vertical_mining_ablation_v1';DYN=ROOT/'results/dynamic_layer_memory_v1';FIG=O/'figures';SEEDS=(42,43,44);DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 q=np.load(DYN/'frozen_predictions.npz');qm={str(d):x for d,x in zip(q['days'],q['dynamic_A'])};sel=json.loads((O/'selection.json').read_text(encoding='utf8'));ls={(x['view'],x['family']):float(x['lambda']) for x in sel['groups']};datas={v:load_projection_data(v) for v in ('XZ','YZ')}
 cache={};manifest=[]
 for v in ('XZ','YZ'):
  for k in ('N','P'):
   for s in SEEDS:
    z=np.load(OLD/f'predictions_{v}_{k}_seed{s}.npz');days=z['days'].astype(str);p=z['probabilities'];x=np.stack([blend_height(a,qm[d],ls[v,k])[0] for d,a in zip(days,p)]).astype(np.float32);path=O/f'blend_{v}_{k}_seed{s}.npz';np.savez_compressed(path,days=days,day_indices=z['day_indices'],probabilities=x,lambda_value=ls[v,k]);cache[v,k,s]=(days,p,x);manifest.append({'view':v,'family':k,'seed':s,'lambda':ls[v,k],'days':len(days),'sha256':sha(path)})
 pd.DataFrame(manifest).to_csv(O/'cache_manifest.csv',index=False,encoding='utf-8-sig')
 d=pd.read_csv(O/'daily_metrics.csv');d['month']=d.date.str[:7];base=d[d['lambda']==0];blend=d[d['lambda']==.25];keys=['view','family','seed','date','month','subset'];m=blend.merge(base,on=keys,suffixes=('_selected','_base'));metrics=['nll','z_w1_m','coverage_5pct','coverage_10pct'];
 for x in metrics:m['delta_'+x]=m[x+'_selected']-m[x+'_base']
 monthly=m.groupby(['view','family','seed','month','subset'])[['events_selected']+['delta_'+x for x in metrics]].apply(lambda g:pd.Series({x:np.average(g[x],weights=g.events_selected) for x in ['delta_'+y for y in metrics]}|{'events':int(g.events_selected.sum())}),include_groups=False).reset_index();monthly.to_csv(O/'monthly_differences.csv',index=False,encoding='utf-8-sig')
 rng=np.random.default_rng(20261115);rows=[]
 for (v,k,sub),g in m.groupby(['view','family','subset']):
  months=sorted(g.month.unique());by={(s,mo):g[(g.seed==s)&(g.month==mo)] for s in SEEDS for mo in months}
  for metric in metrics:
   vals=[]
   for _ in range(2000):
    draw=rng.choice(months,len(months),replace=True);sd=[]
    for s in SEEDS:
     parts=[by[s,mo] for mo in draw];num=sum((x['delta_'+metric]*x.events_selected).sum() for x in parts);den=sum(x.events_selected.sum() for x in parts);sd.append(num/den)
    vals.append(np.mean(sd))
   rows.append({'view':v,'family':k,'subset':sub,'metric':metric,'mean':np.mean(vals),'q025':np.quantile(vals,.025),'q975':np.quantile(vals,.975),'replicates':2000,'seed':20261115})
 pd.DataFrame(rows).to_csv(O/'monthly_bootstrap.csv',index=False,encoding='utf-8-sig')
 analyses=[]
 for date in DATES:
  for v in ('XZ','YZ'):
   data=datas[v];idx=int(np.flatnonzero(data.days==date)[0]);truth=data.counts[idx,2:4].sum(0).sum(1);fig,ax=plt.subplots(2,2,figsize=(10,7),sharex=True)
   for row,k in enumerate(('N','P')):
    ps=[];xs=[]
    for s in SEEDS:
     days,p,x=cache[v,k,s]
     if date not in days:
      z=np.load(O/'validation_cache'/f'{v}_{k}_seed{s}.npz');days=z['days'].astype(str);p=z['probabilities'];x=np.stack([blend_height(a,qm[d],ls[v,k])[0] for d,a in zip(days,p)])
     if date in days:j=list(days).index(date);ps.append(p[j].sum(1));xs.append(x[j].sum(1))
    if ps:
     for z in ps:ax[row,0].plot((data.z_edges[:-1]+data.z_edges[1:])/2,z/np.diff(data.z_edges),alpha=.65)
     for z in xs:ax[row,1].plot((data.z_edges[:-1]+data.z_edges[1:])/2,z/np.diff(data.z_edges),alpha=.65)
     ax[row,0].set_title(f'{k} original');ax[row,1].set_title(f'{k} blend λ={ls[v,k]}')
   for a in ax.ravel():a.vlines((data.z_edges[:-1]+data.z_edges[1:])/2,0,truth/max(1,truth.sum()),color='k',alpha=.2);a.set_xlabel('Z m');a.set_ylabel('density / truth marks')
   fig.suptitle(f'{date} {v}: frozen profiles and dynamic-height blend');fig.tight_layout();name=f'case_{date}_{v}';fig.savefig(FIG/(name+'.png'),dpi=180);fig.savefig(FIG/(name+'.pdf'));plt.close(fig);rat=[]
   for k in ('N','P'):
    for s in SEEDS:
     days,p,x=cache[v,k,s]
     if date not in days:z=np.load(O/'validation_cache'/f'{v}_{k}_seed{s}.npz');days=z['days'].astype(str);p=z['probabilities'];x=np.stack([blend_height(a,qm[d],ls[v,k])[0] for d,a in zip(days,p)])
     if date in days:
      j=list(days).index(date)
      for e in data.events[idx]:
       if e['level_index']>=2:rat.append(x[j,e['z_index'],e['horizontal_index']]/max(p[j,e['z_index'],e['horizontal_index']],np.finfo(float).tiny))
   desc='无CD事件' if not rat else f'CD事件点概率倍率范围{min(rat):.3f}–{max(rat):.3f}'
   analyses.append(f'- {date} {v}: {desc}；λ=0.25仅重配层间质量，逐seed原场/重组Z密度与真实事件标记见图；同层水平排序不变。')
 (O/'case_analysis_中文.md').write_text('# 固定案例分析\n\n'+'\n'.join(analyses)+'\n',encoding='utf8')
 p=pd.read_csv(O/'paired_summary.csv');cd=p[p.subset=='CD'];dd=p[p.subset=='D'];text='# 冻结剖面的动态高度温和重分配：阶段总结\n\n训练、反向、优化器更新均为0；新增验证只读前向348模型日，评价前向0。四组均按预登记验证规则冻结为λ=0.25。\n\n## 结果\n- 评价CD的12个实例二维NLL均改善，差值范围 %.4f 至 %.4f；Z-W1均改善，差值范围 %.2f 至 %.2f m。\n- CD 5%%面积覆盖：%d/12实例改善，%d/12不变或下降。\n- D二维NLL有%d/12实例退化，说明6个验证D约束不能保证评价期D安全；因此不自动晋级或覆盖原N/P。\n\n公式保持每层内水平条件分布，但会改变全局水平边缘与二维选区。动态A不使用岩层边界；岩层仅是解释参照。该检验是在看过既有评价结果后提出，仍属探索性后续。完成后停止。\n'% (cd.delta_nll.min(),cd.delta_nll.max(),cd.delta_z_w1_m.min(),cd.delta_z_w1_m.max(),int((cd.delta_coverage_5pct>0).sum()),int((cd.delta_coverage_5pct<=0).sum()),int((dd.delta_nll>0).sum()));(O/'stage_summary_中文.md').write_text(text,encoding='utf8')
 figs=sorted(FIG.glob('*.png'));pd.DataFrame([{'figure':x.name,'pdf':x.with_suffix('.pdf').name,'bytes':x.stat().st_size} for x in figs]).to_csv(O/'figure_index.csv',index=False,encoding='utf-8-sig');c=json.loads((O/'completion.json').read_text(encoding='utf8'));c.update({'status':'completed_and_stopped','blend_caches':12,'monthly_bootstrap_rows':len(rows),'png':len(figs),'pdf':len(list(FIG.glob('*.pdf'))),'CD_nll_all_12_improved':bool((cd.delta_nll<0).all()),'CD_z_w1_all_12_improved':bool((cd.delta_z_w1_m<0).all()),'D_nll_worse_instances':int((dd.delta_nll>0).sum())});(O/'completion.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
 files=sorted(x for x in O.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt');(O/'SHA256SUMS.txt').write_text(''.join(sha(x)+'  '+x.relative_to(O).as_posix()+'\n' for x in files),encoding='utf8');print(json.dumps(c,ensure_ascii=False))
if __name__=='__main__':main()