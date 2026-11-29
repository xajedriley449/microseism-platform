"""文献常用日级指标：阈值只由验证集确定，测试集不参与选择。"""
import numpy as np
from sklearn.metrics import average_precision_score,precision_recall_curve,auc,roc_auc_score

def binary_metrics(y,score,threshold):
    y=np.asarray(y)>0;s=np.asarray(score,dtype=float)
    if not len(y) or y.shape!=s.shape or not np.isfinite(s).all():raise ValueError('日标签/分数非法')
    a=s>=threshold;tp=int(np.sum(y&a));fp=int(np.sum(~y&a));fn=int(np.sum(y&~a));tn=int(np.sum(~y&~a))
    p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else None
    return {'TP':tp,'FP':fp,'FN':fn,'TN':tn,'Precision':p,'Recall':r,
      'F1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,'Accuracy':(tp+tn)/len(y),
      'FPR':fp/(fp+tn) if fp+tn else None,'False_alarm_fraction':fp/(tp+fp) if tp+fp else None,
      'Specificity':tn/(tn+fp) if tn+fp else None,'Warning_day_fraction':float(a.mean()),
      'positive_day_fraction':float(y.mean()),'alarm_threshold_mu':float(threshold)}

def select_threshold(y,score):
    """最大验证F1；同分优先更少报警（更高阈值），不拆开同分日期。"""
    y=np.asarray(y)>0;s=np.asarray(score,dtype=float)
    if not len(s) or not np.isfinite(s).all() or s.shape!=y.shape:raise ValueError('验证输入非法')
    if not y.any():
        t=float(np.nextafter(s.max(),np.inf))
        return {'threshold_mu':t,'status':'no_validation_positives_no_alarm_fallback','validation':binary_metrics(y,s,t)}
    candidates=[binary_metrics(y,s,t) for t in np.unique(s)]
    best=max(candidates,key=lambda r:(r['F1'],r['alarm_threshold_mu']))
    return {'threshold_mu':best['alarm_threshold_mu'],'status':'max_validation_F1','validation':best}

def daily_metrics(y,mu,threshold):
    y=np.asarray(y,float);s=np.asarray(mu,float);b=y>0
    result=binary_metrics(b,s,threshold)
    result.update(count_MAE=float(np.mean(np.abs(y-s))),count_RMSE=float(np.sqrt(np.mean((y-s)**2))),
      count_R2=float(1-np.sum((y-s)**2)/np.sum((y-y.mean())**2)) if np.var(y)>0 else None,
      day_AP=float(average_precision_score(b,s)) if b.any() else None,
      day_ROC_AUC=float(roc_auc_score(b,s)) if b.any() and not b.all() else None,
      day_Brier=float(np.mean((-np.expm1(-s)-b)**2)))
    if b.any():
        p,r,_=precision_recall_curve(b,s)
        result['day_PR_AUC_trapezoid']=float(auc(r,p))
    else:result['day_PR_AUC_trapezoid']=None
    return result
