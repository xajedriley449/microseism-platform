from pathlib import Path
import math,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from common import atomic_json

def safe_ap(y,p):
    y=np.asarray(y)>0
    return float(average_precision_score(y,np.asarray(p))) if y.any() else None

def tie_coverage(scores,event_scores,budget_cells):
    # 同分时计算随机打破同分的期望覆盖，不依赖数组坐标次序。
    s=np.sort(np.asarray(scores));v=np.asarray(event_scores)
    left=np.searchsorted(s,v,'left');right=np.searchsorted(s,v,'right');greater=len(s)-right;equal=right-left
    return np.clip((budget_cells-greater)/np.maximum(equal,1),0,1),greater+1,greater+equal

def evaluate_predictions(cat,days,pred_file,out,cfg,metadata):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pred=np.load(pred_file,mmap_mode='r')
    if pred.shape!=(len(days),4,cat.V):raise ValueError('预测数组形状异常')
    if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('预测非有限或负计数')
    yfile=out/'_targets.npy';target=np.lib.format.open_memmap(yfile,mode='w+',dtype=np.uint16,shape=pred.shape)
    daily=[];eventrows=[];ranks_by_day=[]
    for i,d in enumerate(days):
        y=cat.target(d).reshape(4,-1);target[i]=y
        g=cat.group(d)
        for c in range(4):
            lam=np.asarray(pred[i,c]);truth=y[c];total=float(lam.sum(dtype=np.float64));actual=int(truth.sum())
            rec={'day':str(d.date()),'band':c,'actual_count':actual,'predicted_count':total,'p_any':float(-np.expm1(-total)),
              'catalog_record_present':bool(cat.catalog_counts.get(d,0)>0),'monitoring':cat.monitoring(d)}
            for budget in cfg['coverage_budgets']:
                k=max(1,int(math.floor(cat.V*budget)));ids=np.flatnonzero(truth)
                cov,_,_=tie_coverage(lam,lam[ids],k)
                rec[f'covered_{budget:g}']=float(np.sum(cov*truth[ids]));rec[f'actual_budget_{budget:g}']=k/cat.V
            daily.append(rec)
            gc=g[g.band==c]
            if len(gc):
                vals=lam[gc.flat_id.to_numpy(int)]
                _,lower,upper=tie_coverage(lam,vals,1)
                covs={b:tie_coverage(lam,vals,max(1,int(cat.V*b)))[0] for b in cfg['coverage_budgets']}
                for j,r in enumerate(gc.itertuples()):
                    row={'event_id':r.event_id,'source_row':int(r.source_row),'day':str(d.date()),'band':c,'energy_j':float(r.energy_j),
                         'voxel_id':int(r.flat_id),'lambda':float(vals[j]),'rank_best':int(lower[j]),'rank_worst':int(upper[j]),'rank_mid_fraction':float((lower[j]+upper[j])/(2*cat.V))}
                    row.update({f'coverage_{b:g}':float(covs[b][j]) for b in covs});eventrows.append(row)
    target.flush();daily=pd.DataFrame(daily);daily.to_csv(out/'daily_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(eventrows).to_csv(out/'event_ranks.csv',index=False,encoding='utf-8-sig')
    records=np.array([cat.catalog_counts.get(d,0)>0 for d in days]);rows=[]
    for subset,mask in [('all_catalog_days',np.ones(len(days),bool)),('record_present_days',records)]:
        selected=np.flatnonzero(mask)
        if not len(selected):continue
        selected_dates={str(days[i].date()) for i in selected}
        for c in range(4):
            lam=np.asarray(pred[selected,c],dtype=np.float64);truth=np.asarray(target[selected,c],dtype=np.float64)
            d=daily[(daily.band==c)&daily.day.isin(selected_dates)]
            p=-np.expm1(-lam);occ=truth>0
            with np.errstate(divide='ignore',invalid='ignore'):
                dev=lam-truth+np.where(truth>0,truth*(np.log(np.maximum(truth,1e-12))-np.log(np.maximum(lam,1e-12))),0)
            row={'subset':subset,'band':c,'days':len(selected),'events':int(truth.sum()),'positive_days':int((truth.sum(1)>0).sum()),
             'grid_AP':safe_ap(occ.ravel(),p.ravel()),'day_AP':safe_ap(d.actual_count,d.p_any),
             'day_Brier':float(np.mean((d.p_any-(d.actual_count>0))**2)),
             'count_MAE':float(np.mean(np.abs(d.actual_count-d.predicted_count))),
             'poisson_deviance_half_per_day':float(dev.sum()/len(selected)),
             'expected_count_total':float(lam.sum()),'label_policy':cfg['label_policy'],**metadata}
            for budget in cfg['coverage_budgets']:
                row[f'coverage_{budget:g}']=float(d[f'covered_{budget:g}'].sum()/truth.sum()) if truth.sum()>0 else None
            rows.append(row)
            del lam,truth,p,occ,dev
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    atomic_json(out/'metrics.json',rows)
    cases=[]
    for i,d in enumerate(days):
        if len(cases)>=4:break
        if (cat.group(d).energy_j>=1e5).any():
            np.savez_compressed(out/f'case_{d.date()}.npz',prediction=np.asarray(pred[i]).reshape(4,*cat.shape),target=np.asarray(target[i]).reshape(4,*cat.shape))
            cases.append(str(d.date()))
    atomic_json(out/'evaluation_notes.json',{'case_selection':'按日期顺序最多前4个高能事件日，仅作图示','cases':cases,
      'coverage':'每个目标日独立选固定体积预算；按事件重数加权，同分采用期望覆盖。',
      'grid_AP':'所有评价日期与体素合并排序，占据标签为计数>0；无正例返回null。',
      'record_present_days':'从同一预测中再评价有目录记录的日子，属于条件子集，不能替代全年性能。',
      'monitoring':'有事件记录也不等于全天监测完整；默认评价目录代理标签。',
      'volume_m3':float(cat.V*np.prod(cat.domain['cell_xyz_m'])),'domain_fixed':True})
    del target,pred;yfile.unlink()
    return rows
