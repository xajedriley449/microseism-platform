"""Stage08评价：直接使用原始日总量mu排序，保留同分，分开日总量与空间项。"""
from pathlib import Path
import math,json
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from common import atomic_json
from operating08 import daily_metrics

def safe_ap(y,p):
    y=np.asarray(y)>0
    return float(average_precision_score(y,np.asarray(p))) if y.any() else None

def tie_coverage(scores,event_scores,budget_cells):
    # 同分时计算随机打破同分的期望覆盖，不依赖数组坐标次序。
    s=np.sort(np.asarray(scores));v=np.asarray(event_scores)
    left=np.searchsorted(s,v,'left');right=np.searchsorted(s,v,'right');greater=len(s)-right;equal=right-left
    return np.clip((budget_cells-greater)/np.maximum(equal,1),0,1),greater+1,greater+equal

def evaluate_predictions08(cat,days,pred_file,rate_file,out,cfg,metadata,thresholds):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);pred=np.load(pred_file,mmap_mode='r')
    rates=np.load(rate_file)
    if rates.shape!=(len(days),4) or not np.isfinite(rates).all() or (rates<=0).any():raise ValueError('原始日总量数组非法')
    if pred.shape!=(len(days),4,cat.V):raise ValueError('预测数组形状异常')
    if not np.isfinite(pred).all() or (pred<0).any():raise ValueError('预测非有限或负计数')
    yfile=out/'_targets.npy';target=np.lib.format.open_memmap(yfile,mode='w+',dtype=np.uint16,shape=pred.shape)
    daily=[];eventrows=[];ranks_by_day=[]
    for i,d in enumerate(days):
        y=cat.target(d).reshape(4,-1);target[i]=y
        g=cat.group(d)
        for c in range(4):
            lam=np.asarray(pred[i,c]);truth=y[c];field_total=float(lam.sum(dtype=np.float64));total=float(rates[i,c]);actual=int(truth.sum())
            if not np.isclose(field_total,total,rtol=2e-4,atol=1e-10):raise ValueError('体素预测与原始日总量不一致')
            spatial=float(-(truth*(np.log(np.maximum(lam.astype(float),1e-30))-np.log(total))).sum())
            daily_nll=total-actual*np.log(total)
            rec={'day':str(d.date()),'band':c,'actual_count':actual,'predicted_count':total,'p_any':float(-np.expm1(-total)),
              'field_sum':field_total,'spatial_nll_sum':spatial,'daily_nll':daily_nll,'joint_nll':daily_nll+spatial,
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
                         'voxel_id':int(r.flat_id),'lambda':float(vals[j]),'q':float(vals[j]/total),'rank_best':int(lower[j]),'rank_worst':int(upper[j]),'rank_mid_fraction':float((lower[j]+upper[j])/(2*cat.V))}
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
             'grid_AP':safe_ap(occ.ravel(),lam.ravel()),'day_AP':safe_ap(d.actual_count,d.predicted_count),
             'day_Brier':float(np.mean((d.p_any-(d.actual_count>0))**2)),
             'count_MAE':float(np.mean(np.abs(d.actual_count-d.predicted_count))),
             'poisson_deviance_half_per_day':float(dev.sum()/len(selected)),
             'expected_count_total':float(d.predicted_count.sum()),'spatial_NLL':float(d.spatial_nll_sum.sum()/d.actual_count.sum()) if d.actual_count.sum()>0 else None,
             'joint_NLL_per_day':float(d.joint_nll.mean()),'daily_NLL_per_day':float(d.daily_nll.mean()),
             'spatial_NLL_sum_per_day':float(d.spatial_nll_sum.mean()),'label_policy':cfg['label_policy'],**metadata}
            row.update(daily_metrics(d.actual_count.to_numpy(),d.predicted_count.to_numpy(),thresholds[c]['threshold_mu']))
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
      'grid_AP':'所有日期和体素按lambda排序，避免饱和概率打破次序；占据标签为计数>0。',
      'day_AP':'直接按预测头或基线公式保存的mu排序，同分保留；不用float32体素求和或p_any做排序。',
      'binary_metrics':'报警规则mu>=阈值；阈值在同一模型的验证集上最大化F1后冻结。无报警时Precision=0；无真实阳性时Recall=null。',
      'day_PR_AUC_trapezoid':'梯形积分PR面积，与非插值AP不同；尤其少量不同分数/大量同分时不能等同解释。',
      'false_alarm':'FP为无高能日却报警的天数；FPR=FP/(FP+TN)；False_alarm_fraction=FP/(TP+FP)。',
      'joint_NLL':'mu-sum(y*log(lambda))，省略与模型无关的计数阶乘项；分为每日计数NLL和条件空间NLL总和。',
      'record_present_days':'从同一预测中再评价有目录记录的日子，属于条件子集，不能替代全年性能。',
      'monitoring':'有事件记录也不等于全天监测完整；默认评价目录代理标签。',
      'volume_m3':float(cat.V*np.prod(cat.domain['cell_xyz_m'])),'domain_fixed':True})
    del target,pred;yfile.unlink()
    return rows
