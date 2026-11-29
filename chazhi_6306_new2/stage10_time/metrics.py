import itertools, math
import numpy as np
from sklearn.metrics import average_precision_score
from .utils import VIEWS,AXES

def ap(y,p):
    y=np.asarray(y)>0
    return float(average_precision_score(y.ravel(),np.asarray(p).ravel())) if y.any() else None

def complete_or_counterfactual(pred,prior):
    out={k:v.copy() for k,v in pred.items()}
    margins={'X':(pred['XY'].sum(2)+pred['XZ'].sum(2))/2,
             'Y':(pred['XY'].sum(3)+pred['YZ'].sum(2))/2,
             'Z':(pred['XZ'].sum(3)+pred['YZ'].sum(3))/2}
    for axis in 'XYZ':
        k='T'+axis;spatial=pred[k].sum(2) if k in pred else margins[axis]
        out[k]=prior[None,:,:,None]*spatial[:,:,None,:]
    return out

def coverage(a,y,budget):
    """逐日等单元预算，边界同分采用随机打破平局的期望覆盖，避免索引偏置。"""
    a=a.reshape(len(a),-1);y=y.reshape(len(y),-1);V=a.shape[1];k=max(1,math.ceil(V*budget))
    cut=-np.partition(-a,k-1,axis=1)[:,k-1]
    above=a>cut[:,None];equal=a==cut[:,None]
    fraction=(k-above.sum(1))/equal.sum(1)
    captured=(y*above).sum(1)+fraction*(y*equal).sum(1)
    return {'coverage':float(captured.sum()/y.sum()) if y.sum()>0 else None,
            'selected_cells_per_day':k,'actual_budget':k/V,'events_covered_expected':float(captured.sum())}

def consistency_metrics(pred):
    margins={a:[] for a in 'TXYZ'};mass=[]
    for k in VIEWS:
        a=pred[k].astype(np.float64);total=a.sum((2,3));q=a/np.maximum(total[:,:,None,None],1e-30)
        row,col=AXES[k];margins[row].append(q.sum(3));margins[col].append(q.sum(2))
        mass.append(np.abs(total-pred['mu'])/np.maximum(pred['mu'],1e-30))
    pairs={}
    for axis,arrays in margins.items():
        tv=np.stack([np.abs(a-b).sum(-1)/2 for a,b in itertools.combinations(arrays,2)])
        pairs[axis]={'TV_mean':float(tv.mean()),'TV_max':float(tv.max())}
    return {'total_relative_error_max':float(np.max(mass)),'common_axis_marginals':pairs}

def view_metrics(pred,truth,metadata,budgets):
    rows=[]
    for view in VIEWS:
        for c in range(4):
            a=pred[view][:,c].astype(np.float64);y=truth[view][:,c].astype(np.float64)
            total=a.sum((1,2));count=y.sum((1,2));q=a/np.maximum(total[:,None,None],1e-30)
            row={**metadata,'view':view,'band':c,'days':len(a),'events':int(count.sum()),
              'positive_cells':int((y>0).sum()),'grid_AP':ap(y,a),
              'poisson_NLL_per_day':float((a-y*np.log(np.maximum(a,1e-30))).sum()/len(a)),
              'conditional_projection_NLL_per_event':float(-(y*np.log(np.maximum(q,1e-30))).sum()/count.sum()) if count.sum() else None}
            for budget in budgets:
                cov=coverage(a,y,budget)
                row.update({f'{k}_{budget:g}':v for k,v in cov.items()})
            if view.startswith('T'):
                temporal=a/np.maximum(a.sum(1,keepdims=True),1e-30)
                row['conditional_time_NLL_per_event']=float(-(y*np.log(np.maximum(temporal,1e-30))).sum()/count.sum()) if count.sum() else None
                best=temporal==temporal.max(1,keepdims=True)
                row['time_top1_expected_hit']=float((y*best/best.sum(1,keepdims=True)).sum()/count.sum()) if count.sum() else None
            rows.append(row)
    return rows

