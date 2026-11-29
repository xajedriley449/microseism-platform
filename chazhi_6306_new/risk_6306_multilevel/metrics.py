"""Coherent maximum-energy grade probabilities and fixed argmax decisions."""
import numpy as np
from ._eval.core import require,average_precision,probability
from .data import grade_from_counts
from .model import BANDS


def grade_probabilities(rates):
    """Input [N,3,...]; output [N,...,4]. Independent band Poisson working model.

    P0=exp(-(l1+l2+l3)); P1=exp(-(l2+l3))*(1-exp(-l1));
    P2=exp(-l3)*(1-exp(-l2)); P3=1-exp(-l3).
    Aggregate rates BEFORE this conversion for day/time or other projections.
    """
    a=np.asarray(rates,dtype=np.float64)
    require(a.ndim>=2 and a.shape[1]==3 and np.isfinite(a).all() and (a>=0).all(),'Invalid band rates')
    x,y,z=a[:,0],a[:,1],a[:,2]
    p=np.stack([np.exp(-x-y-z),np.exp(-y-z)*(-np.expm1(-x)),
                np.exp(-z)*(-np.expm1(-y)),-np.expm1(-z)],axis=-1)
    np.testing.assert_allclose(p.sum(-1),1.,rtol=1e-12,atol=1e-12)
    return p


def training_prior(truth):
    n=np.bincount(np.asarray(truth,int).ravel(),minlength=4).astype(float)
    require(n.sum()>0,'Empty training labels')
    return n/n.sum()


def high_plus_prior(high_rate,prior):
    """Explicit comparator: learned high probability + fixed train-only lower-grade proportions.

    This is not a learned four-grade high-only network. No test-fit thresholds.
    """
    prior=np.asarray(prior,float);require(prior.shape==(4,) and prior[:3].sum()>0,'Invalid low-grade prior')
    p=probability(high_rate)
    return np.concatenate([(1-p)[...,None]*(prior[:3]/prior[:3].sum()),p[...,None]],axis=-1)


def classification(truth,prob):
    truth=np.asarray(truth,int).ravel();p=np.asarray(prob,float).reshape(-1,4)
    require(len(truth)==len(p) and ((truth>=0)&(truth<=3)).all(),'Invalid class labels')
    require(np.isfinite(p).all() and (p>=0).all(),'Invalid class probabilities')
    np.testing.assert_allclose(p.sum(1),1.,atol=1e-8)
    pred=p.argmax(1);matrix=np.zeros((4,4),int);np.add.at(matrix,(truth,pred),1)
    tp=np.diag(matrix).astype(float);support=matrix.sum(1);calls=matrix.sum(0)
    precision=np.divide(tp,calls,out=np.zeros(4),where=calls>0)
    recall=np.divide(tp,support,out=np.zeros(4),where=support>0)
    f1=np.divide(2*tp,support+calls,out=np.zeros(4),where=(support+calls)>0)
    row=dict(units=len(truth),accuracy=float((pred==truth).mean()),macro_F1_4=float(f1.mean()),
             balanced_accuracy_present=float(recall[support>0].mean()),
             ordinal_MAE=float(np.abs(pred-truth).mean()),
             multiclass_NLL=float(-np.log(np.maximum(p[np.arange(len(truth)),truth],1e-12)).mean()),
             multiclass_Brier=float(((p-np.eye(4)[truth])**2).sum(1).mean()))
    perclass=[]
    for k in range(4):
        perclass.append(dict(grade=k,support=int(support[k]),predicted_units=int(calls[k]),
                             precision=float(precision[k]),recall=float(recall[k]) if support[k] else None,
                             F1=float(f1[k]),one_vs_rest_AP=average_precision(truth==k,p[:,k])))
    return row,perclass,matrix,pred


def unit_rates(pred,stage,unit,band):
    if unit=='cell_day':return pred[band+'__xy'][:,stage['masks']['xy']]
    if unit=='day':return pred[band+'__day']
    if unit=='time_bin':return pred[band+'__time']
    raise ValueError(unit)


def cumulative_scores(pred,group):
    bands={'band1':('band1',),'band2':('band2',),'band3':('band3',),
           'ge1e3':BANDS,'ge1e4':BANDS[1:],'ge1e5':('band3',)}[group]
    return {k:probability(sum(pred[b+'__'+k].astype(float) for b in bands)) for k in ('xy','day','time')}


def calibration(truth,prob,bins=10):
    y=np.asarray(truth,int).ravel();p=np.asarray(prob,float).reshape(-1,4);rows=[]
    for k in range(4):
        index=np.minimum((p[:,k]*bins).astype(int),bins-1)
        for j in range(bins):
            mask=index==j;count=int(mask.sum())
            rows.append(dict(grade=k,bin=j,lower=j/bins,upper=(j+1)/bins,units=count,
                mean_probability=float(p[mask,k].mean()) if count else None,
                observed_frequency=float((y[mask]==k).mean()) if count else None))
    return rows
