"""目标日进尺条件KDE与固定Poisson总量回归；纯CPU、导入无副作用。"""
from datetime import date
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import gammaln

from fouryear_data import count_history_features,prior_recent_rate
from mining_features import load_daily,build as build_history
from kde_borehole170 import axis_kernel,layer_fractions

HS=(90.,365.,np.inf);HCONDS=(.5,1.,np.inf)

def select_candidates(rows,tol=1e-12):
    """只由验证XYZ NLL选择；同值按预定简单性及更大H/h。"""
    def best(q):
        v=min(float(x["xyz_nll_per_event"]) for x in q);z=[x for x in q if float(x["xyz_nll_per_event"])<=v+tol]
        return max(z,key=lambda x:((np.isinf(float(x["H_days"])),float(x["H_days"])),(np.isinf(float(x["h"])),float(x["h"]))))
    m0=next(x for x in rows if np.isinf(float(x["H_days"])) and np.isinf(float(x["h"])))
    return {"M0":m0,"MT":best([x for x in rows if np.isinf(float(x["h"]))]),"MC":best([x for x in rows if np.isinf(float(x["H_days"]))]),"MTC":best(rows)}

def target_features(days,train_ids,path=None):
    rows=load_daily() if path is None else load_daily(path);hist,trace,meta=build_history(days,train_ids) if path is None else build_history(days,train_ids,path)
    advance=np.zeros(len(days));valid=np.zeros(len(days),bool);source=[]
    for i,d in enumerate(days):
        r=rows.get(str(d),{"advance":0.,"valid":False,"source_rows":"","issues":"missing_day"});advance[i]=r["advance"];valid[i]=r["valid"];source.append((r["source_rows"],r["issues"]))
    tr=np.asarray(train_ids,int);pos=advance[tr][valid[tr]&(advance[tr]>0)]
    if not valid[tr].any() or np.ptp(advance[tr][valid[tr]])<=0:raise AssertionError("训练目标日有效进尺无变化")
    q=max(1.,float(np.quantile(advance[tr][valid[tr]],.95)));median=float(np.median(pos))
    u=np.zeros((len(days),4));mask=np.zeros((len(days),4),bool)
    u[:,0]=advance>0;u[:,1]=np.log1p(advance)/np.log1p(q);mask[:,:2]=valid[:,None]
    u[:,2]=hist[:,2];u[:,3]=hist[:,3];mask[:,2]=hist[:,7]>0;mask[:,3]=hist[:,8]>0
    rows_out=[]
    for i,d in enumerate(days):
        state="目标进尺未知" if not valid[i] else "目标日零进尺" if advance[i]==0 else "目标日慢采" if advance[i]<=median else "目标日快采"
        rows_out.append({"target_day":str(d),"advance_m":advance[i] if valid[i] else "NA","advance_valid":int(valid[i]),"advance_source_rows":source[i][0],"advance_issues":source[i][1],"u0":u[i,0] if valid[i] else 0.,"u1":u[i,1] if valid[i] else 0.,"S7_norm":u[i,2] if mask[i,2] else 0.,"L_over_7":u[i,3] if mask[i,3] else 0.,"S7_valid":int(mask[i,2]),"L_valid":int(mask[i,3]),"target_advance_group":state,"history_source_days":trace[i]["source_days"],"history_source_rows":trace[i]["source_rows"]})
    meta.update({"target_q95_train_advance_m":q,"positive_train_median_m":median,"target_actual_as_plan":True,"forecast_type":"conditional_retrospective"})
    return {"advance":advance,"valid":valid,"u":u,"mask":mask,"history":hist,"rows":rows_out,"meta":meta}

def condition_weights(target,train_ids,i,H=np.inf,h=np.inf):
    tr=np.asarray(train_ids,int);days=np.asarray(target["days"],dtype="datetime64[D]");w=np.ones(len(tr));fallback="none"
    if np.isfinite(H):
        cutoff=days[tr].max();age=(cutoff-days[tr]).astype(int);w*=np.exp2(-age/H)
    if np.isfinite(h):
        if not target["valid"][i]:return condition_weights(target,train_ids,i,H,np.inf)[:3]+("target_advance_missing",)
        ok=target["valid"][tr];cw=np.zeros(len(tr));
        for j,d in enumerate(tr):
            if not ok[j]:continue
            shared=target["mask"][i]&target["mask"][d];shared[:2]=True
            dist=np.mean((target["u"][i,shared]-target["u"][d,shared])**2);cw[j]=np.exp(-dist/(2*h*h))
        w*=cw
    sw=w.sum();ess=0. if sw==0 else sw*sw/np.dot(w,w)
    return w,ess,int(np.count_nonzero(w)),fallback

class ConditionedKDE:
    """固定近期核和先验总质量，只按训练日权重改变训练先验形状。"""
    def __init__(self,data,records,layers,train_ids,target):
        self.data,self.records,self.layers=data,records,layers;self.train_ids=np.asarray(train_ids,int);self.target=target;self.target["days"]=data.days
        self.shape=(4,len(data.z_edges)-1,len(data.y_edges)-1,len(data.x_edges)-1);self.th=np.diff(data.z_edges);self.volume=self.th[:,None,None]*data.areas[None];self.mass=self.volume/125.;self.vp=self.volume/self.volume.sum();self.frac=layer_fractions(data.z_edges,layers);self.bg_layer=(self.volume[None]*self.frac[:,:,None,None]).sum((1,2,3))/self.volume.sum()
        self.kx=axis_kernel(self.shape[3],16);self.ky=axis_kernel(self.shape[2],16);self.kz=axis_kernel(self.shape[1],2);self.support=np.einsum('zs,yv,xu,zyx->svu',self.kz,self.ky,self.kx,self.mass,optimize=True);self.ztrans=np.einsum('zs,lz,z->sl',self.kz,self.frac,self.th/5.,optimize=True);self.xyw=np.einsum('yv,xu,yx->vu',self.ky,self.kx,data.areas/25.,optimize=True)
        n=len(self.train_ids);self.day_den=np.zeros((n,4));self.day_layer=np.zeros((n,4,len(layers)));self.day_events=np.zeros((n,4));self.train_records=[];arr=[[] for _ in range(4)]
        for j,i in enumerate(self.train_ids):
            rr=[]
            for g,z,y,x,n0,src in records[int(i)]:
                self.day_den[j,g]+=n0*self.support[z,y,x];self.day_layer[j,g]+=n0*self.ztrans[z]*self.xyw[y,x];self.day_events[j,g]+=n0;rr.append((g,z,y,x,n0));arr[g].append((j,z,y,x,n0))
            self.train_records.append(rr)
        self.train_arrays=[np.asarray(a,float).reshape(-1,5) for a in arr];self.c=self.day_den.mean(0);self.train_index_hash=hashlib.sha256(self.train_ids.astype(np.int64).tobytes()).hexdigest();self._prior_cache={};self._event_cache={}
    def history(self,i,g):return [e for j in range(max(0,int(i)-9),int(i)) for e in self.records[j] if e[0]==g]
    def weights(self,i,H,h):
        w,ess,n,fb=condition_weights(self.target,self.train_ids,i,H,h)
        if w.sum()==0:
            w,ess,n,_=condition_weights(self.target,self.train_ids,i,H,np.inf);fb="zero_match_to_time"
        return w,ess,n,fb
    def prior_stats(self,i,g,H,h):
        key=(int(i),int(g),float(H),float(h))
        if key in self._prior_cache:return self._prior_cache[key]
        w,ess,n,fb=self.weights(i,H,h);den=float(w@self.day_den[:,g]);c=float(self.c[g]);scale=0. if den<=0 else c/den;layer=scale*(w@self.day_layer[:,g]);support_events=float((w>0)@self.day_events[:,g]);out=(w,scale,layer,{"prior_mass":c,"weighted_den":den,"ess":ess,"matched_days":n,"matched_events":support_events,"fallback":fb});self._prior_cache[key]=out;return out
    def _recent(self,i,g):return self.history(i,g)
    def components(self,i,g,H,h,mu=1.):
        w,scale,pl,info=self.prior_stats(i,g,H,h);hist=self._recent(i,g);rd=sum(n*self.support[z,y,x] for _,z,y,x,n,_ in hist);den=rd+self.c[g];rl=np.zeros(len(self.layers))
        for _,z,y,x,n,_ in hist:rl+=n*self.ztrans[z]*self.xyw[y,x]
        if den<=0:return {"recent":np.zeros(len(self.layers)),"train":np.zeros(len(self.layers)),"background":mu*self.bg_layer,"layer":mu*self.bg_layer,"fallback":True,**info}
        out={"recent":mu*.99*rl/den,"train":mu*.99*pl/den,"background":mu*.01*self.bg_layer,"fallback":False,**info};out["layer"]=out["recent"]+out["train"]+out["background"];return out
    def event_prob(self,i,g,z,y,x,H,h):
        key=(int(i),int(g),int(z),int(y),int(x),float(H),float(h))
        if key in self._event_cache:return self._event_cache[key]
        w,scale,_,info=self.prior_stats(i,g,H,h);raw=0.;rawxy=0.
        a=self.train_arrays[g]
        if len(a):
            day,zz,yy,xx,n=a.T;day=day.astype(int);zz=zz.astype(int);yy=yy.astype(int);xx=xx.astype(int);wn=w[day]*n;xy=wn*self.ky[y,yy]*self.kx[x,xx];raw=float(np.sum(xy*self.kz[z,zz]));rawxy=float(np.sum(xy*np.sum(self.kz[:,zz]*self.mass[:,y,x,None],axis=0)))
        raw*=scale;rawxy*=scale;hist=self._recent(i,g);rd=0.
        for _,zz,yy,xx,n,_ in hist:
            raw+=n*self.kz[z,zz]*self.ky[y,yy]*self.kx[x,xx];rawxy+=n*self.ky[y,yy]*self.kx[x,xx]*np.dot(self.kz[:,zz],self.volume[:,y,x]/125.);rd+=n*self.support[zz,yy,xx]
        den=rd+self.c[g]
        if den<=0:out=(float(self.vp[z,y,x]),float(self.vp[:,y,x].sum()),True,info)
        else:out=(float(.99*raw*self.mass[z,y,x]/den+.01*self.vp[z,y,x]),float(.99*rawxy/den+.01*self.vp[:,y,x].sum()),False,info)
        self._event_cache[key]=out;return out
    def dense(self,i,H,h):
        w,_,_,_=self.weights(i,H,h);v=np.zeros(self.shape)
        for wt,rr in zip(w,self.train_records):
            for g,z,y,x,n in rr:v[g,z,y,x]+=wt*n
        s=gaussian_filter(v,sigma=(0,0,16,16),mode='constant',cval=0.,truncate=4.);s=gaussian_filter1d(s,2,axis=1,mode='constant',cval=0.,truncate=4.)
        for g in range(4):
            den=(s[g]*self.mass).sum();s[g]*=0 if den<=0 else self.c[g]/den
        # 核算子是线性的：先聚合9日近期事件，再对四能级全场各卷积一次。
        # 这与旧实现逐事件卷积后求和仅有浮点求和顺序差异。
        recent=np.zeros(self.shape)
        for j in range(max(0,int(i)-9),int(i)):
            for g,z,y,x,n,src in self.records[j]:recent[g,z,y,x]+=n
        recent=gaussian_filter(recent,sigma=(0,0,16,16),mode='constant',cval=0.,truncate=4.)
        recent=gaussian_filter1d(recent,2,axis=1,mode='constant',cval=0.,truncate=4.)
        s+=recent
        out=np.empty_like(s)
        for g in range(4):
            m=s[g]*self.mass;den=m.sum();out[g]=self.vp if den<=0 else .99*m/den+.01*self.vp;out[g]/=out[g].sum()
        return out

def count_design(data,target,ids,include_target,g):
    hist=np.log1p(count_history_features(data.counts)[:,[g,4+g,8+g]]);x=np.c_[hist,target["history"],target["valid"].astype(float),target["u"][:,:2] if include_target else np.zeros((len(data.days),2))]
    return x[np.asarray(ids,int)]

def poisson_objective(w,X,y,offset,penalty=.01):
    eta=offset+w[0]+X@w[1:];mu=np.exp(eta);loss=np.mean(mu-y*eta)+penalty/2*np.dot(w[1:],w[1:]);grad=np.r_[np.mean(mu-y),X.T@(mu-y)/len(y)+penalty*w[1:]];return float(loss),grad

def fit_counts(data,target,include_target):
    ids=np.asarray([i for i in data.splits["train"] if i>=9]);y=data.counts[ids].sum((2,3),dtype=np.float64);base=prior_recent_rate(data.counts,data.splits["train"])[0];coef=[];rows=[]
    for g in range(4):
        X=count_design(data,target,ids,include_target,g)
        off=np.log(base[ids,g]);res=minimize(poisson_objective,np.zeros(X.shape[1]+1),args=(X,y[:,g],off),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12,'gtol':1e-8});coef.append(res.x);rows.append({"level":g,"success":bool(res.success),"message":str(res.message),"iterations":res.nit,"objective":res.fun,"gradient_inf":float(np.max(np.abs(res.jac))),**{f"coef_{j}":v for j,v in enumerate(res.x)}})
    return np.asarray(coef),rows

def predict_counts(data,target,coef,include_target):
    ids=np.arange(len(data.days));base=prior_recent_rate(data.counts,data.splits["train"])[0];out=np.zeros_like(base)
    for g in range(4):
        X=count_design(data,target,ids,include_target,g);out[:,g]=np.exp(np.log(base[:,g])+coef[g,0]+X@coef[g,1:])
    return out

def count_scores(y,mu):
    y=np.asarray(y,float);mu=np.asarray(mu,float);return {"observed":float(y.sum()),"predicted":float(mu.sum()),"daily_mae":float(np.mean(abs(y-mu))),"poisson_nll_per_day":float(np.mean(mu-y*np.log(mu)+gammaln(y+1))),"occurrence_brier":float(np.mean((1-np.exp(-mu)-(y>0))**2))}