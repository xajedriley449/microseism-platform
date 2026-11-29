"""Coherent three-view location forecasts on four whole-workface holdouts."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp


HERE = Path(__file__).resolve().parent
ROOT = HERE / "fits"
NAMES = ("6306","1208","7303","7304")
THRESHOLD = dict(zip(NAMES,(10_000.,10_000.,5_000.,5_000.)))
PITCH = 20.
LAGS = np.arange(2,9)
FLOOR = .025
COMPONENTS = (
    (26.,8.,5.,.15),(35.,12.,3.,.45),(50.,14.,5.,.30),(75.,16.,5.,.30),
    (100.,25.,5.,.30),(145.,38.,5.,.30),
    (50.,9.,5.,.65),(65.,16.,5.,.85),(90.,28.,4.,.85),
    (50.,14.,1.5,.35),(50.,14.,7.,.35),(65.,25.,5.,.15),(85.,12.,2.5,.15),
    (52.,15.,4.,.50),(72.,20.,4.,.50),(52.,20.,4.,.50),
)
DIMS = ((0,1,2),(0,1),(0,2),(1,2),(2,))
METRICS = ("xyz_nll","xy_nll","xz_nll","yz_nll","z_nll")
MODELS = ("reference_3d","stat_joint","xy_only","xz_only","yz_only","triview")
PROFILE_GATES = {"tri_xy_anchor":1., "tri_xy_half":.5}
BOUNDED = "tri_bounded"
PLANAR_TV_LIMIT = .02
EXPERTS = ("xy_only","xz_only","yz_only","triview")
BALANCED = "tri_balanced"
ADVANCE_ANCHORED = "tri_advance_anchored"
REGULARIZATION = (.015,.055,.18,.60)
HORIZONTAL_RANGE = {0:220.,1:125.,2:60.}
GAUSSIAN_TRUNCATE = 4.
VIEW_WEIGHTS = np.array([.4,.2,.2,.2,0.])
COUNT_RIDGE = np.array([0.,.14,.14,.25,.25])


def json_dump(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")


def groups_for_view(dims):
    return np.array(dims,dtype=int)


def kernel_spec(params):
    if len(params)==4:
        horizontal,vertical,half,high=params
        return (horizontal,horizontal,vertical),half,high,FLOOR
    sx,sy,sz,half,high,floor=params[:6]
    return (sx,sy,sz),half,high,floor


@dataclass
class Issue:
    rows: np.ndarray
    band: np.ndarray
    lag: np.ndarray
    features: tuple


class Face:
    def __init__(self,name):
        self.name=name
        with np.load(HERE/"inputs"/f"{name}.npz",allow_pickle=False) as stream:
            self.dates=stream["dates"].astype("datetime64[D]")
            self.eligible=stream["eligible"].astype(bool)
            self.edges=tuple(self.regular_edges(stream[f"edges_{d}"]) for d in "xyz")
            self.xyz=stream["event_xyz"]
            self.day=stream["event_day"]
            self.ids=stream["event_id"].astype(str)
            self.energy=stream["event_energy"]
            self.known=stream["known"].astype(bool)
        self.shape=tuple(len(e)-1 for e in self.edges)
        self.shape_by_dim=np.array(self.shape)
        self.size=int(np.prod(self.shape))
        self.cells=np.column_stack([(np.searchsorted(e,self.xyz[:,j],side="right")-1).clip(0,len(e)-2)
                                    for j,e in enumerate(self.edges)])
        if any(np.any((self.xyz[:,j]<e[0])|(self.xyz[:,j]>e[-1])) for j,e in enumerate(self.edges)):
            raise ValueError(f"{name} has input events outside its predeclared geometry")
        self.high=self.energy>=THRESHOLD[name]
        self.low=(self.energy>=100.) & ~self.high
        self.source_events=[[np.flatnonzero((self.day==day)&band) for band in (self.low,self.high)]
                            for day in range(len(self.dates))]
        self.labels=[x[1] for x in self.source_events]
        requested=self.dates[:,None]-LAGS.astype("timedelta64[D]")
        calendar=np.searchsorted(self.dates,requested).clip(0,len(self.dates)-1)
        self.visible=(self.dates[calendar]==requested)[...,None] & self.known[calendar]
        self.calendar=calendar
        self.test_days=np.flatnonzero(self.eligible & self.visible.any(axis=(1,2)))
        self.kernel_bank=[self.kernels(kernel_spec(params)[0]) for params in COMPONENTS]
        self.issues={d:self.issue(d) for d in self.test_days}

    @staticmethod
    def regular_edges(edges):
        start,stop=float(edges[0]),float(edges[-1])
        return start+np.arange(int(np.ceil((stop-start)/PITCH))+1)*PITCH

    def issue(self, day):
        rows,lags,bands=[],[],[]
        for j in range(len(LAGS)):
            for b in range(2):
                if self.visible[day,j,b]:
                    ids=self.source_events[self.calendar[day,j]][b]
                    rows.extend(ids)
                    bands.extend([b]*len(ids))
                    lags.extend([j]*len(ids))
        rows=np.asarray(rows,dtype=int)
        bands=np.asarray(bands,dtype=int)
        lags=np.asarray(lags,dtype=int)
        f=self.features(day,rows,bands,lags)
        return Issue(rows,bands,lags,f)

    def features(self, day, rows, bands, lags):
        support=self.visible[day].sum(0)
        band_count=np.bincount(bands,minlength=2)
        avg=band_count/support.clip(min=1)
        features=[np.r_[np.log1p(avg),support/len(LAGS)].astype(float)]
        xyz=self.xyz[rows]
        for dims in DIMS[1:4]:
            u,v=dims
            fallback=np.zeros(6)
            if len(xyz)<2:
                features.append(fallback)
                continue
            selected=np.asarray([u,v])
            units=np.array([HORIZONTAL_RANGE[k] for k in dims])
            rounded=xyz[:,selected]
            all_spread=np.quantile(rounded,.85,axis=0)-np.quantile(rounded,.15,axis=0)
            main=rounded[bands==1]
            quiet=rounded[bands==0]
            gap=np.abs(np.median(main,axis=0)-np.median(quiet,axis=0)) if len(main) and len(quiet) else np.zeros(2)
            earlier=rounded[lags>=3]
            recent=rounded[lags<3]
            drift=np.abs(np.median(earlier,axis=0)-np.median(recent,axis=0)) if len(earlier) and len(recent) else np.zeros(2)
            features.append(np.log1p(np.r_[all_spread/units,gap/units,drift/units]))
        return tuple(features)

    def kernels(self, bandwidth):
        result=[]
        for j,sigma in enumerate(bandwidth):
            s=sigma/PITCH
            radius=int(GAUSSIAN_TRUNCATE*s+.5)
            offsets=np.arange(-radius,radius+1)
            k=np.exp(-.5*(offsets/s)**2)
            k/=k.sum()
            coords=np.arange(self.shape[j])
            differences=coords[:,None]-coords[None,:]
            mat=np.where(np.abs(differences)<=radius,k[(differences+radius).clip(0,2*radius)],0.)
            retained=mat.sum(0)
            result.append((mat/retained,retained,s))
        return result

    def kernels_on(self, query, history, bank):
        return [m[np.ix_(query[:,j],history[:,j])] for j,(m,_,_) in enumerate(bank)]

    def component_cells(self, day, info, params):
        return self.cells[info.rows]

    @staticmethod
    def component_weights(info, half, high):
        k=np.exp2(-info.lag/half)
        sums=np.bincount(info.band,weights=k,minlength=2)
        blend=np.array([1-high,high])*(sums>0)
        blend/=blend.sum()
        return k*(blend/sums.clip(min=1e-9))[info.band]

    def marks(self, day):
        info=self.issues[day]
        index=self.labels[day]
        xyz=self.cells[index]
        n=len(index)
        p=np.empty((n,len(DIMS),len(COMPONENTS)))
        if not n:
            return p
        for k,(bank,params) in enumerate(zip(self.kernel_bank,COMPONENTS)):
            _,half,high,floor=kernel_spec(params)
            kernels=self.kernels_on(xyz,self.component_cells(day,info,params),bank)
            if len(info.rows):
                mix=self.component_weights(info,half,high)
            else:
                mix=None
            for j,dims in enumerate(DIMS):
                scale=int(np.prod(self.shape_by_dim[groups_for_view(dims)]))
                value=(np.prod([kernels[ax] for ax in dims],axis=0)@mix) if mix is not None else 1/scale
                p[:,j,k]=(1-floor)*value+floor/scale
        return p

    def raster_components(self, day):
        info=self.issues[day]
        if not len(info.rows):
            return np.broadcast_to(np.asarray(1/self.size,dtype=np.float32),(len(COMPONENTS),*self.shape))
        fields=np.empty((len(COMPONENTS),*self.shape),np.float32)
        for k,(bank,params) in enumerate(zip(self.kernel_bank,COMPONENTS)):
            fields[k]=self.raster_one(info,bank,params,day)
        return fields

    def raster_one(self, info, bank, params, day):
        idx=self.component_cells(day,info,params)
        if not len(idx):
            return np.full(self.shape,1/self.size,dtype=np.float32)
        _,half,high,floor=kernel_spec(params)
        norm=np.prod([scale[idx[:,j]] for j,(_,scale,_) in enumerate(bank)],axis=0)
        weights=self.component_weights(info,half,high)/norm
        histogram=np.zeros(self.shape,np.float32)
        np.add.at(histogram,tuple(idx.T),weights.astype(np.float32))
        smoothed=gaussian_filter(histogram,[a[2] for a in bank],mode="constant",truncate=GAUSSIAN_TRUNCATE)
        return (1-floor)*smoothed+floor/self.size


def combine_features(feature_tuple, arm):
    if arm=="stat_joint":
        return np.empty(0)
    if arm in ("xy_only","xz_only","yz_only"):
        i=("xy_only","xz_only","yz_only").index(arm)+1
        return np.r_[feature_tuple[0],feature_tuple[i]]
    return np.concatenate(feature_tuple)


@dataclass
class FittingEvents:
    site: str
    day: np.ndarray
    densities: np.ndarray
    features: dict


def sample_bank(faces):
    bank={}
    for name,f in faces.items():
        days=[d for d in f.test_days if len(f.labels[d])]
        event_day=np.repeat(days,[len(f.labels[d]) for d in days])
        fields=np.concatenate([f.marks(d) for d in days])
        feature={a:np.stack([combine_features(f.issues[d].features,a) for d in event_day]) for a in MODELS[1:]}
        bank[name]=FittingEvents(name,event_day,fields,feature)
        print(f"Cached legal issue predictions: {name}, {len(event_day)} target events",flush=True)
    return bank


def feature_data(sources, arm, masks=None):
    p,x,w=[],[],[]
    for n,src in sources.items():
        take=slice(None) if masks is None else masks[n][src.day]
        d,f=src.densities[take],src.features[arm][take]
        if not len(d):
            continue
        p.append(d)
        x.append(f)
        w.append(np.full(len(d),1/len(d)))
    values=np.concatenate(w)
    return np.concatenate(p),np.concatenate(x),values/values.sum()


def reference_choice(sources,masks=None):
    p,_,weights=feature_data(sources,"stat_joint",masks)
    means=np.einsum("n,nvk->k",weights,-np.log(p)*VIEW_WEIGHTS[None,:,None])
    return int(np.argmin(means))


def logit_probabilities(z):
    return np.exp(z-logsumexp(z,axis=1,keepdims=True))


def fit_gate(sources, arm, penalty, center, masks=None):
    p,x,weights=feature_data(sources,arm,masks)
    k=len(COMPONENTS)
    if x.shape[1]:
        offset=x.mean(0)
        scale=x.std(0).clip(.10)
        x=((x-offset)/scale).clip(-2.75,2.75)
    else:
        offset,scale=np.empty(0),np.empty(0)
    x=np.column_stack([np.ones(len(x)),x])
    prior=np.log(center)
    regularizer=np.full(x.shape[1],penalty)
    regularizer[0]=.035 if arm=="stat_joint" else max(.05,penalty)

    def objective(params):
        beta=params.reshape(x.shape[1],k)
        pi=logit_probabilities(x@beta+prior[None,:])
        prob=np.einsum("nvk,nk->nv",p,pi)
        loss=-np.sum(weights[:,None]*VIEW_WEIGHTS[None,:]*np.log(prob))
        posterior=np.einsum("nvk,nv->nk",p,VIEW_WEIGHTS[None,:]/prob)*pi
        grad=x.T @ ((pi-posterior)*weights[:,None])
        regularization=regularizer[:,None]*beta
        return loss+.5*np.sum(regularization*beta), (grad+regularization).ravel()
    r=minimize(objective,np.zeros(len(prior)*x.shape[1]),jac=True,method="L-BFGS-B",
               options={"maxiter":155,"ftol":2e-10},bounds=[(-3.,3.)]*(len(prior)*x.shape[1]))
    if not r.success and np.linalg.norm(r.jac,np.inf)>.002:
        raise ValueError(r.message)
    return {"beta":r.x.reshape(x.shape[1],k).tolist(),"location":offset.tolist(),"scale":scale.tolist(),
            "center":center.tolist(),"train_objective":float(r.fun)}


def gate_predict(model, x):
    x=np.asarray(x)
    if x.ndim==1:
        x=x[None,:]
    x=((x-np.asarray(model["location"]))/np.asarray(model["scale"])).clip(-2.75,2.75)
    z=np.column_stack([np.ones(len(x)),x])@np.asarray(model["beta"])+np.log(model["center"])
    return logit_probabilities(z)


def anchor(index):
    prior=np.full(len(COMPONENTS),.60/len(COMPONENTS))
    prior[index]+=.40
    return prior


def select_and_train(sources,masks=None):
    reference=reference_choice(sources,masks)
    fit=fit_gate(sources,"stat_joint",.055,anchor(reference),masks)
    global_weights=gate_predict(fit,np.empty(0))[0]
    fitted={"stat_joint":fit}
    risks={a:{v:[] for v in REGULARIZATION} for a in MODELS[2:]}
    # Hyperparameters scored by leave-one-donor-face-out inside the outer fold.
    if len(sources)>=2:
        for valid in sources:
            train={n:s for n,s in sources.items() if n!=valid}
            i=reference_choice(train,masks)
            global_fit=fit_gate(train,"stat_joint",.055,anchor(i),masks)
            center=gate_predict(global_fit,np.empty(0))[0]
            for arm in MODELS[2:]:
                p,x,w=feature_data({valid:sources[valid]},arm,masks)
                for ridge in REGULARIZATION:
                    candidate=fit_gate(train,arm,ridge,center,masks)
                    prob=np.einsum("nvk,nk->nv",p,gate_predict(candidate,x))
                    loss=-np.sum(w[:,None]*VIEW_WEIGHTS[None,:]*np.log(prob))
                    risks[arm][ridge].append(float(loss))
    for arm in MODELS[2:]:
        reg=min(REGULARIZATION,key=lambda r:np.mean(risks[arm][r])) if len(sources)>=2 else .18
        fitted[arm]=fit_gate(sources,arm,reg,global_weights,masks)
        fitted[arm]["penalty"]=reg
    return reference,fitted,risks


def fit_count(faces, masks):
    x,y,weights=[],[],[]
    for n,face in faces.items():
        days=face.test_days[masks[n][face.test_days]] if masks is not None else face.test_days
        x.extend(np.r_[1.,face.issues[d].features[0][:4]] for d in days)
        y.extend(len(face.labels[d]) for d in days)
        weights.extend(np.full(len(days),1/len(days)))
    x,y,w=np.asarray(x),np.asarray(y),np.asarray(weights)
    w/=w.sum()
    def objective(beta):
        log_mu=x@beta
        mu=np.exp(log_mu)
        return (w@(mu-y*log_mu)+.5*np.dot(beta**2,COUNT_RIDGE),
                x.T@((mu-y)*w)+COUNT_RIDGE*beta)
    return minimize(objective,np.zeros(5),jac=True,method="L-BFGS-B",bounds=[(-4,4)]*5).x


def fit_balanced(sources, models, masks):
    """Use the worst projected log-score regret on held-donor predictions."""
    if len(sources)<2:
        return {"source":"one donor; fixed four-expert weights","weights":[.15,.25,.15,.45]}
    validation=[]
    for n,held in sources.items():
        donors={k:v for k,v in sources.items() if k!=n}
        ref=reference_choice(donors,masks)
        train=fit_gate(donors,"stat_joint",.055,anchor(ref),masks)
        center=gate_predict(train,np.empty(0))[0]
        arms=[]
        for a in EXPERTS:
            fit=fit_gate(donors,a,models[a]["penalty"],center,masks)
            p,x,_=feature_data({n:held},a,masks)
            arms.append(np.einsum("nvk,nk->nv",p,gate_predict(fit,x))[:,:4])
        predictions=np.stack(arms,axis=2)
        best=(-np.log(predictions)).mean(0).min(1)
        validation.append((predictions,best))

    def objective(w):
        regret=[]
        gradient=[]
        for predictions,best in validation:
            mass=predictions@w
            regret.extend(-np.log(mass).mean(0)-best)
            gradient.extend((-predictions/mass[:,:,None]).mean(0))
        regret=np.asarray(regret)
        smooth_max=.025*logsumexp(regret/.025)
        derivative=np.exp(regret/.025-logsumexp(regret/.025))@np.asarray(gradient)
        return smooth_max+.004*np.square(w-.25).sum(), derivative+.008*(w-.25)
    initial=np.r_[.20,.20,.20,.40]
    result=minimize(objective,initial,jac=True,method="SLSQP",bounds=[(.025,.9)]*3+[(.25,.9)],
                    constraints={"type":"eq","fun":lambda w:w.sum()-1.,"jac":lambda w:np.ones(len(w))},
                    options={"ftol":1e-10,"maxiter":100})
    if not result.success:
        raise ValueError(f"Balanced view optimization did not converge: {result.message}")
    return {"source":"Out-of-fold donor forecasts; smooth worst regret against the best expert per donor/projection",
            "experts":list(EXPERTS),"weights":result.x.tolist(),"objective":float(result.fun)}


def ranked_scores(mass, i):
    values=mass.ravel()
    rank=[np.count_nonzero(values>values[x])+np.count_nonzero(values[:x]==values[x]) for x in i]
    return np.array(rank,dtype=float)/len(values)


def profile_anchor(xy_field, three_view_field, strength):
    a=np.sum(xy_field,axis=2,keepdims=True,dtype=float)
    b=np.sum(three_view_field,axis=2,keepdims=True,dtype=float)
    mixed=((1-strength)*xy_field+strength*three_view_field/b*a).astype(np.float32)
    np.testing.assert_allclose(mixed.sum(2,dtype=float),a[:,:,0],rtol=1e-6,atol=1e-9)
    return mixed


def event_values(mass, locations):
    outputs=[]
    for dims in DIMS:
        reduced=mass.sum(axis=tuple(j for j in range(3) if j not in dims),dtype=float)
        outputs.append(reduced[tuple(locations[:,dims].T)])
    return np.column_stack(outputs)


def bounded_correction(xy, xz, tri):
    """Limit how much joint fusion can move between horizontal regions."""
    horizontal=xy.sum(2,keepdims=True,dtype=float)
    blended=.5*tri+.5*xz
    original=blended.sum(2,keepdims=True,dtype=float)
    difference=original-horizontal
    tv=.5*np.abs(difference).sum()
    amount=min(1.,PLANAR_TV_LIMIT/max(tv,1e-12))
    adjusted=((horizontal+amount*difference)*blended/original).astype(np.float32)
    if .5*np.abs(adjusted.sum(2,keepdims=True,dtype=float)-horizontal).sum()>PLANAR_TV_LIMIT+2e-7:
        raise ValueError("XY total variation cap changed")
    return adjusted


def score(face,out,index,models,count,profile=False,balanced=None,advance_anchor=None):
    evrows,days,cases=[],[],[]
    pos=[d for d in face.test_days if len(face.labels[d])]
    examples=set(face.test_days[np.rint((len(face.test_days)-1)*np.array([.15,.50,.85])).astype(int)])
    example_dir=out/"cases"
    example_dir.mkdir(exist_ok=True)
    score_models=(*MODELS,*PROFILE_GATES,BOUNDED) if profile else MODELS
    if balanced is not None:
        score_models=(*score_models,BALANCED)
    if advance_anchor is not None:
        score_models=(*score_models,ADVANCE_ANCHORED)
    for day in face.test_days:
        date=str(face.dates[day])
        rows=face.labels[day]
        count_rate=float(np.exp(np.r_[1.,face.issues[day].features[0][:4]]@count))
        visible=int(face.visible[day].any(1).sum())
        n=len(rows)
        target_field=(n>0 or day in examples)
        if target_field:
            components=face.raster_components(day)
            ck={m:gate_predict(models[m],combine_features(face.issues[day].features,m))[0] for m in MODELS[1:]}
            if balanced is not None:
                ck[BALANCED]=np.asarray(balanced)@np.stack([ck[m] for m in EXPERTS])
            if advance_anchor is not None:
                ck[ADVANCE_ANCHORED]=(1-advance_anchor)*ck["xz_only"]+advance_anchor*ck["triview"]
            fields={"reference_3d":components[index]}
            for m,weights in ck.items():
                fields[m]=np.einsum("i,ijkl->jkl",weights.astype(np.float32),components)
            if profile:
                fields.update({m:profile_anchor(fields["xy_only"],fields["triview"],v) for m,v in PROFILE_GATES.items()})
                fields[BOUNDED]=bounded_correction(fields["xy_only"],fields["xz_only"],fields["triview"])
            if n:
                loc=face.cells[rows]
                flat=np.ravel_multi_index(tuple(loc.T),face.shape)
                exact=face.marks(day)
        for arm in score_models:
            days.append({"date":date,"model":arm,"events":n,"expected_count":count_rate,
                         "count_nll":count_rate-n*np.log(count_rate)+gammaln(n+1),"history_known_days":visible,
                         "history_fully_known":bool(face.visible[day].all())})
            if not target_field:
                continue
            mass=fields[arm]
            if not np.isclose(mass.sum(dtype=float),1,rtol=0,atol=2e-6):
                raise ValueError(f"Nonunit mass {face.name} {date} {arm}")
            if not n:
                continue
            if arm=="reference_3d":
                values=exact[:,:,index]
            elif arm in PROFILE_GATES or arm==BOUNDED:
                values=event_values(mass,loc)
            else:
                values=exact@ck[arm]
            np.testing.assert_allclose(mass[tuple(loc.T)],values[:,0],rtol=2e-5,atol=1e-10)
            nll=-np.log(values)
            rank=ranked_scores(mass,flat)
            for j,row in enumerate(rows):
                evrows.append({"date":date,"event_id":face.ids[row],"model":arm,
                               **dict(zip(METRICS,nll[j])),
                               **{f"hit_{k}":int(rank[j]<v) for k,v in (("1",.01),("2p5",.025),("5",.05),("10",.10))},
                               "volume_through_pct":100*(rank[j]+1/face.size),
                               "ix":loc[j,0],"iy":loc[j,1],"iz":loc[j,2]})
        if day in examples:
            np.savez_compressed(example_dir/f"{date}.npz",date=date,
                      **{f"edges_{k}":e for k,e in zip("xyz",face.edges)},
                      obs_xyz=face.xyz[rows],obs_id=face.ids[rows],past_xyz=face.xyz[face.issues[day].rows],**fields)
            cases.append(date)
    table=pd.DataFrame(evrows)
    table.to_csv(out/"event_scores.csv",index=False)
    pd.DataFrame(days).to_csv(out/"day_scores.csv",index=False)
    table.groupby("model",sort=False)[list(METRICS)+["hit_5"]].agg(
        {**dict.fromkeys(METRICS,"mean"),"hit_5":"sum"}).to_csv(out/"model_summary.csv")
    print(f"{face.name} scored {len(face.test_days)} dates and {sum(len(face.labels[d]) for d in pos)} matched events",flush=True)


def fold(faces, bank, n, scope, profile, balanced):
    dst=faces[n]
    donors={k:f for k,f in faces.items() if k!=n}
    cutoff=dst.dates[dst.test_days[0]]-np.timedelta64(14,"D")
    masks={k:f.dates<cutoff for k,f in donors.items()} if scope=="archive_forward" else None
    if masks is not None:
        donors={k:f for k,f in donors.items() if any(len(f.labels[d]) for d in f.test_days[masks[k][f.test_days]])}
        masks={k:masks[k] for k in donors}
        if not donors:
            print(f"{n}: no forward donors",flush=True)
            return
    sources={k:bank[k] for k in donors}
    out=(ROOT if scope=="whole_face" else HERE/scope)/n
    out.mkdir(parents=True,exist_ok=True)
    fitfile=out/"fit.json"
    if fitfile.is_file():
        frozen=json.loads(fitfile.read_text(encoding="utf8"))
        ref,models,beta=frozen["reference_index"],frozen["models"],frozen["count_beta"]
    else:
        ref,models,risks=select_and_train(sources,masks)
        beta=fit_count(donors,masks).tolist()
        json_dump(fitfile,{"target":n,"sources":list(donors),"scope":scope,"threshold_j":THRESHOLD[n],
                           "exclusive_archive_launch_guard":str(cutoff) if masks is not None else None,
                           "history_lags_days":LAGS.tolist(),"reference_index":ref,"components":COMPONENTS,
                           "models":models,"count_beta":beta,"inner_leave_source_out":risks,
                           "calibration":"One coordinate convention per face; no absolute Z, fit to other faces only.",
                           "primary_metric":"Fixed weighted event spatial log score on XYZ/XY/XZ/YZ (.4/.2/.2/.2).",
                           "target_grid_20m":{"bounds":[e[[0,-1]].tolist() for e in dst.edges],"shape":dst.shape},
                           "test_days":len(dst.test_days)})
    print(f"Frozen {scope} {n}, train {list(donors)}, ref {COMPONENTS[ref]}",flush=True)
    weights=None
    if balanced:
        f=out/"balanced_fit.json"
        if not f.is_file():
            ensemble=fit_balanced(sources,models,masks)
            json_dump(f,ensemble)
        else:
            ensemble=json.loads(f.read_text(encoding="utf8"))
        weights=ensemble["weights"]
    score(dst,out,ref,models,np.asarray(beta),profile,weights)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--targets",nargs="+",choices=NAMES,default=NAMES)
    parser.add_argument("--scope",choices=("whole_face","archive_forward"),default="whole_face")
    parser.add_argument("--profile-guard",action="store_true")
    parser.add_argument("--balanced",action="store_true")
    args=parser.parse_args()
    faces={n:Face(n) for n in NAMES}
    bank=sample_bank(faces)
    for n in args.targets:
        fold(faces,bank,n,args.scope,args.profile_guard,args.balanced)


if __name__=="__main__":
    main()
