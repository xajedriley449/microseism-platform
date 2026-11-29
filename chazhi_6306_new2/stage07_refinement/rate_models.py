"""保持空间分配不变，单独比较每日次数。拟合只用训练，选择只用验证。"""
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.exceptions import ConvergenceWarning
from scipy.ndimage import gaussian_filter

FEATURE_NAMES=[f'log_count_band{c}_{window}d' for window in [1,3,7] for c in range(4)]+['record_fraction','valid_fraction','known_monitoring_fraction']

class HistoryFeatures:
    def __init__(self,cat):
        self.cat=cat;self.cache={}
    def counts(self,day):
        day=pd.Timestamp(day)
        if day not in self.cache:
            g=self.cat.group(day)
            self.cache[day]=np.bincount(g.band.to_numpy(int),minlength=4).astype(float) if self.cat.monitoring(day)!='invalid' else np.zeros(4)
        return self.cache[day].copy()
    def one(self,day):
        days=[pd.Timestamp(day)-pd.Timedelta(days=k) for k in range(1,8)]
        a=np.stack([self.counts(d) for d in days]);status=[self.cat.monitoring(d) for d in days]
        x=np.concatenate([np.log1p(a[:w].mean(0)) for w in [1,3,7]]+[np.array([np.mean([self.cat.catalog_counts.get(d,0)>0 for d in days]),np.mean([s=='valid' for s in status]),np.mean([s!='unknown' for s in status])])])
        return x,a.sum(0)
    def matrix(self,days):
        a=[self.one(d) for d in days]
        return np.stack([x[0] for x in a]),np.stack([x[1] for x in a])
    def labels(self,days):return np.stack([self.counts(d) for d in days])

def half_deviance(y,mu):
    mu=np.maximum(np.asarray(mu,float),1e-12);y=np.asarray(y,float)
    return mu-y+np.where(y>0,y*(np.log(np.maximum(y,1e-12))-np.log(mu)),0)

def glm_predict(spec,x):
    if spec['kind']=='zero':return np.zeros(len(x))
    linear=((x-np.array(spec['mean']))/np.array(spec['scale']))@np.array(spec['coef'])+spec['intercept']
    with np.errstate(over='raise',invalid='raise'):result=np.exp(linear)
    if not np.isfinite(result).all():raise FloatingPointError('计数回归发生非有限外推，停止而非静默截断')
    return result

def select_rate_pack(features,train_days,validation_days,neural_validation,alphas):
    # 不接收测试日期/标签；神经候选的分数在预定种子上取平均。
    x,train_recent=features.matrix(train_days);v,valid_recent=features.matrix(validation_days)
    y=features.labels(train_days);truth=features.labels(validation_days);mean=y.mean(0)
    center=x.mean(0);scale=x.std(0);scale[scale<1e-10]=1
    neural=np.asarray(neural_validation,float)
    if neural.ndim!=3 or neural.shape[1:]!=truth.shape:raise ValueError('验证日/种子计数形状不匹配')
    pack={'fit_start':str(min(train_days).date()),'fit_end':str(max(train_days).date()),'selection_end':str(max(validation_days).date()),
      'uses_test_to_fit_or_select':False,'features':FEATURE_NAMES,'training_mean':mean.tolist(),'bands':[],'candidate_scores':[]}
    for c in range(4):
        candidates={'neural':neural[:,:,c],'train_mean':np.tile(mean[c],(len(neural),len(v))),
          'recent7':np.tile((valid_recent[:,c]+mean[c])/8,(len(neural),1))};specs={}
        for alpha in alphas:
            name=f'glm_{alpha:g}'
            if y[:,c].sum()==0:spec={'kind':'zero'}
            else:
                model=PoissonRegressor(alpha=float(alpha),max_iter=1000,tol=1e-7)
                with warnings.catch_warnings(record=True) as warn:
                    warnings.simplefilter('always',ConvergenceWarning);model.fit((x-center)/scale,y[:,c])
                if any(issubclass(w.category,ConvergenceWarning) for w in warn):
                    pack['candidate_scores'].append({'band':c,'candidate':name,'eligible':False,'reason':'训练拟合未收敛'});continue
                spec={'kind':'poisson_glm','alpha':float(alpha),'mean':center.tolist(),'scale':scale.tolist(),'coef':model.coef_.tolist(),'intercept':float(model.intercept_),'iterations':int(model.n_iter_)}
            specs[name]=spec;candidates[name]=np.tile(glm_predict(spec,v),(len(neural),1))
        scores={k:float(half_deviance(truth[None,:,c],pred).mean()) for k,pred in candidates.items()}
        # insertion order breaks exact ties in favor of the unmodified neural rate.
        selected=min(scores,key=scores.get)
        pack['bands'].append({'band':c,'selected':selected,'glm':specs.get(selected),'validation_half_deviance':scores[selected]})
        pack['candidate_scores'] += [{'band':c,'candidate':k,'eligible':True,'validation_half_deviance':val} for k,val in scores.items()]
    return pack

def predict_rates(pack,features,days,neural):
    x,recent=features.matrix(days);out=np.asarray(neural,float).copy();mean=np.array(pack['training_mean'])
    for c,spec in enumerate(pack['bands']):
        k=spec['selected']
        if k=='train_mean':out[:,c]=mean[c]
        elif k=='recent7':out[:,c]=(recent[:,c]+mean[c])/8
        elif k.startswith('glm_'):out[:,c]=glm_predict(spec['glm'],x)
        elif k!='neural':raise ValueError(k)
    if out.shape!=(len(days),4) or not np.isfinite(out).all() or (out<0).any():raise ValueError('非法日总量')
    return np.maximum(out,1e-9)

def replace_rates(field,rates):
    a=np.asarray(field);mu=a.sum(axis=-1,dtype=np.float64)
    if (mu<=0).any():raise ValueError('原模型总量非正，不能提取空间分布')
    return (a/mu[...,None]*np.asarray(rates)[...,None]).astype(np.float32)

class RecentKDE:
    def __init__(self,cat,train_days):
        self.cat=cat;self.fallback=np.zeros((4,*cat.shape));self.count=HistoryFeatures(cat)
        for d in train_days:self.fallback+=cat.target(d)
        self.mean=self.count.labels(train_days).mean(0)
        # 高能空间参照只用低于高能阈值的历史事件，检验一般活动区的贡献。
        self.fallback[3]=self.fallback[:3].sum(0)
    def raw(self,day):
        a=np.zeros((4,*self.cat.shape))
        for k in range(1,8):a+=self.cat.target(pd.Timestamp(day)-pd.Timedelta(days=k))
        a[3]=a[:3].sum(0);return a
    def density(self,raw,c,sigma):
        a=raw[c] if raw[c].sum()>0 else self.fallback[c]
        a=gaussian_filter(a,sigma=np.asarray([sigma]*3)/np.asarray(self.cat.domain['cell_xyz_m'][::-1]),mode='constant',truncate=4.)
        return (a+1e-6/self.cat.V)/(a.sum()+1e-6)
    def select(self,days,candidates):
        rows=[];selected=[]
        for c in range(4):
            scores=[]
            for sigma in candidates:
                nll=0.;n=0
                for d in days:
                    y=self.cat.target(d)[c];ids=y>0
                    if ids.any():
                        q=self.density(self.raw(d),c,sigma);nll-=float((y[ids]*np.log(q[ids])).sum());n+=int(y.sum())
                value=nll/n if n else None;scores.append(value);rows.append({'band':c,'sigma_m':sigma,'validation_conditional_NLL':value,'events':n})
            best=min(range(len(candidates)),key=lambda j:float('inf') if scores[j] is None else scores[j]);selected.append(candidates[best])
        return {'sigma_m_by_band':selected,'candidates':rows,'selected_on':'validation only','high_energy_spatial_source':'past7 events below 1e5 J'}
    def predict(self,day,selection):
        raw=self.raw(day);_,recent=self.count.one(day);rate=(recent+self.mean)/8
        return np.stack([self.density(raw,c,selection['sigma_m_by_band'][c])*max(rate[c],1e-9) for c in range(4)]).astype(np.float32)
