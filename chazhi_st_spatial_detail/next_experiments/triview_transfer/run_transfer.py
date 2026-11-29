"""Train on 7303, freeze the forecast, then score 7304 without fitting on it."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "fits" / "7303_to_7304"
THRESHOLD = 5000.
LOW = 100.
LAGS = np.arange(2, 9)
FLOOR = .02
SEEDS = (73041,73042,73043)
PRESETS = [(sx,sz,half,weight) for sx in (30,55,85) for sz in (8,16,32)
           for half,weight in ((2,.5),(5,.5),(5,.15),(5,.85))]
GATES = (0., .25, .5, .75, 1.)
ARMS = ("reference","xy_refinement","triview_refinement")
EPOCHS = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def save_json(file,data):
    file.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")


def load_face(name):
    with np.load(ROOT/"inputs"/f"{name}.npz",allow_pickle=False) as a:
        date = a["dates"].astype("datetime64[D]")
        edges = tuple(a[f"edges_{k}"] for k in "xyz")
        xyz, energy, day = a["event_xyz"], a["event_energy"], a["event_day"]
        mask = np.column_stack([(xyz[:,i]>=e[0])&(xyz[:,i]<=e[-1]) for i,e in enumerate(edges)]).all(axis=1)
        if (~mask & a["eligible"][day] & (energy>=THRESHOLD)).any():
            raise ValueError(f"Qualifying events outside the fixed trial grid {name}")
        return Face(date,edges,xyz[mask],energy[mask],day[mask],a["event_id"][mask].astype(str),
                    a["eligible"],a["known"].astype(bool),a["front_x"],a["front_known"].astype(bool))


@dataclass
class Face:
    date: np.ndarray
    edges: tuple
    xyz: np.ndarray
    energy: np.ndarray
    day: np.ndarray
    id: np.ndarray
    eligible: np.ndarray
    known: np.ndarray
    front_x: np.ndarray
    front_known: np.ndarray

    def __post_init__(self):
        self.shape = tuple(len(e)-1 for e in self.edges)
        self.pitch = [float(np.diff(e)[0]) for e in self.edges]
        assert all(np.allclose(np.diff(e),w) for e,w in zip(self.edges,self.pitch))
        self.cells = tuple((np.searchsorted(e,self.xyz[:,i],side="right")-1).clip(0,len(e)-2)
                           for i,e in enumerate(self.edges))
        self.high = self.energy>=THRESHOLD
        self.low = (self.energy>=LOW)&~self.high
        demand = self.date[:,None]-LAGS.astype("timedelta64[D]")
        ind = np.searchsorted(self.date,demand).clip(0,len(self.date)-1)
        self.indices = ind
        self.visible = self.known[ind] & (self.date[ind]==demand)[...,None]
        self.history = {}
        self.targets = {}
        for i in range(len(self.date)):
            self.targets[i] = np.flatnonzero(self.high & (self.day==i))
            same = self.day==i
            self.history[i] = tuple(np.flatnonzero(same & band) for band in (self.low,self.high))

    def inputs(self,d,half):
        rows = [[],[]]
        weights = [[],[]]
        counts = np.zeros(2)
        for k,(day,availability) in enumerate(zip(self.indices[d],self.visible[d])):
            weight = np.exp2(-k/half)
            for b,on in enumerate(availability):
                if on:
                    indices = self.history[day][b]
                    rows[b].extend(indices)
                    weights[b].extend([weight]*len(indices))
                    counts[b] += weight*len(indices)
        norm = (self.visible[d]*np.exp2(-np.arange(len(LAGS))[:,None]/half)).sum(0).clip(.000001)
        return tuple(np.array(v,dtype=int) for v in rows), weights, counts/norm

    def density(self,d,horizontal,vertical,half,high_weight):
        args,weights,_ = self.inputs(d,half)
        density = None
        coeff = 0.
        centers = []
        for rows,w,b in zip(args,weights,(1-high_weight,high_weight)):
            if not len(rows):
                centers.append(None)
                continue
            histogram = np.zeros(self.shape,np.float32)
            np.add.at(histogram,tuple(ax[rows] for ax in self.cells),w)
            surface = gaussian_filter(histogram,np.array([horizontal,horizontal,vertical])/self.pitch,mode="constant")
            surface *= b/surface.sum(dtype=float)
            coeff += b
            density = surface if density is None else density+surface
            centers.append(np.average(self.xyz[rows],axis=0,weights=w))
        size = np.prod(self.shape)
        if density is None:
            return np.full(self.shape,1/size,np.float32),args,centers
        return ((1-FLOOR)*density/coeff+FLOOR/size).astype(np.float32),args,centers

    def map_inputs(self,d,args,half):
        raw = []
        _,weights,_ = self.inputs(d,half)
        dims = ((0,1),(0,2),(1,2))
        for u,v in dims:
            channels = []
            for rows,w in zip(args,weights):
                counts = np.zeros((self.shape[u],self.shape[v]),np.float32)
                if len(rows):
                    np.add.at(counts,(self.cells[u][rows],self.cells[v][rows]),w)
                    counts /= np.sqrt(sum(w))
                channels.extend(np.log1p(9*gaussian_filter(counts,sigma,mode="constant")) for sigma in (.75,2.5,5.))
            raw.append(np.stack(channels))
        # Identical engineering input in both neural arms. Missing front means all zero channels.
        x = (self.edges[0][:-1]+self.edges[0][1:])/2
        known = bool(self.front_known[d] and np.isfinite(self.front_x[d]))
        x = ((x-self.front_x[d])/150).clip(-3,3) if known else np.zeros(len(x))
        engineer = np.stack((np.maximum(x,0),np.maximum(-x,0),np.exp(-x*x)*known)).astype(np.float32)
        return raw,engineer

    def count_features(self,d,half):
        _,_,n = self.inputs(d,half)
        return np.r_[1.,np.log1p(n),self.visible[d].mean(axis=0)]


def reference_validation(face,days):
    result = []
    for specs in PRESETS:
        value=0.
        events=0
        for d in days:
            rows=face.targets[d]
            if not len(rows):
                continue
            p,_,_=face.density(d,*specs)
            value-=float(np.log(p[tuple(ax[rows] for ax in face.cells)].astype(float)).sum())
            events+=len(rows)
        result.append((value/events,specs))
    return sorted(result)


def select_count(face,days,half):
    x = np.stack([face.count_features(d,half) for d in days])
    y = np.array([len(face.targets[d]) for d in days])
    ridge = np.array([0.,.1,.1,.2,.2])
    def objective(beta):
        eta=x@beta
        mean=np.exp(eta)
        return (mean-y*eta).mean()+.5*np.dot(ridge,beta**2), x.T@(mean-y)/len(y)+ridge*beta
    fit = minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",bounds=[(-4,4)]*x.shape[1])
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


class Correction(nn.Module):
    """Shared-capacity spatial encoder. View scores lift into one XYZ grid."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(6,8,5,padding=2),nn.SiLU(),
                                     nn.Conv2d(8,8,3,padding=1),nn.SiLU(),
                                     nn.Conv2d(8,4,3,padding=1),nn.SiLU(),nn.Conv2d(4,1,1))
        self.direct = nn.Conv2d(6,1,1,bias=False)
        self.engineering = nn.Conv1d(3,1,1,bias=False)
        for part in (self.encoder[-1],self.direct,self.engineering):
            nn.init.zeros_(part.weight)
            if part.bias is not None:
                nn.init.zeros_(part.bias)

    def forward(self, planes, engineer, tri):
        maps = [(self.encoder(x)+self.direct(x))[:,0] for x in planes] if tri else [(self.encoder(planes[0])+self.direct(planes[0]))[:,0]]
        total = maps[0][:,:,:,None]
        if tri:
            total = (total+maps[1][:,:,None,:]+maps[2][:,None,:,:])/np.sqrt(3.)
        total = total+self.engineering(engineer)[:,0,:,None,None]
        return 2.5*torch.tanh(total/2.5)


def field(log_base, delta, amount):
    log_raw = log_base + amount*delta
    z = torch.logsumexp(log_raw.flatten(1),dim=1)
    learned = log_raw-z[:,None,None,None]
    return learned


def batch(face,specs,days):
    fs,views,eng,events = [],[],[],[]
    for k,d in enumerate(days):
        base,args,_=face.density(d,*specs)
        maps,x=face.map_inputs(d,args,specs[2])
        views.append(maps)
        eng.append(x)
        fs.append(np.log(base))
        for e in face.targets[d]:
            events.append((k,*[a[e] for a in face.cells]))
    to = lambda v: torch.as_tensor(v,device=DEVICE)
    return (to(np.stack(fs)), tuple(to(np.stack([v[i] for v in views])) for i in range(3)),
            to(np.stack(eng)),to(np.asarray(events,dtype=int).reshape(-1,4).T))


@torch.inference_mode()
def validate(model,packets,tri):
    outcome=np.zeros(len(GATES))
    n=0
    for base,maps,eng,events in packets:
        delta=model(maps,eng,tri)
        for j,gate in enumerate(GATES):
            outcome[j]-=float(field(base,delta,gate)[tuple(events)].sum())
        n+=events.shape[1]
    return outcome/n


def train(source,specs,early,valid):
    receiver=[]
    positive = [d for d in early if len(source.targets[d])]
    validation = [d for d in valid if len(source.targets[d])]
    packets = {d:batch(source,specs,[d]) for d in sorted(set(positive)|set(validation))}
    dev = [packets[d] for d in validation]
    for name,tri in zip(ARMS[1:],(False,True)):
        for seed in SEEDS:
            rng=np.random.default_rng(seed)
            torch.manual_seed(seed)
            model=Correction().to(DEVICE)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.016)
            best = (float("inf"),None,None,None)
            traces=[]
            for ep in range(EPOCHS+1):
                if ep:
                    model.train()
                    seq = rng.permutation(positive)
                    for start in range(0,len(seq),6):
                        samples=[packets[d] for d in seq[start:start+6]]
                        b=torch.cat([v[0] for v in samples])
                        m=tuple(torch.cat([v[1][j] for v in samples]) for j in range(3))
                        eng=torch.cat([v[2] for v in samples])
                        idx=torch.cat([v[3]+torch.as_tensor([k,0,0,0],device=DEVICE)[:,None] for k,v in enumerate(samples)],dim=1)
                        delta=model(m,eng,tri)
                        nll=-field(b,delta,1.)[tuple(idx)].mean()
                        loss=nll+.015*delta.square().mean()
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step()
                model.eval()
                score=validate(model,dev,tri)
                choice=int(np.argmin(score))
                traces.append(score.tolist())
                if score[choice]<best[0]-1e-6:
                    best=(float(score[choice]),ep,GATES[choice],{k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
            info={"model":name,"seed":seed,"epoch":best[1],"scale":best[2],"validation_nll":best[0]}
            torch.save({"state":best[3],"meta":info},OUTPUT/f"{name}_{seed}.pt")
            receiver.append({**info,"trace":traces})
            print(info,flush=True)
    return receiver


def locations(mass,face,rows):
    flat=mass.ravel()
    idx=np.ravel_multi_index(tuple(ax[rows] for ax in face.cells),face.shape)
    ranks=[]
    n=len(flat)
    for j in idx:
        # Deterministic raster tie order, constant-volume cells.
        ranks.append(np.count_nonzero(flat>flat[j])+np.count_nonzero(flat[:j]==flat[j]))
    ranks=np.asarray(ranks)
    return flat[idx], (ranks+1)/n*100, ranks/n*100


@torch.inference_mode()
def score(target,specs,beta):
    models=[]
    for label in ARMS[1:]:
        restored=[]
        for seed in SEEDS:
            saved=torch.load(OUTPUT/f"{label}_{seed}.pt",map_location="cpu",weights_only=True)
            stage=Correction().to(DEVICE).eval()
            stage.load_state_dict(saved["state"])
            restored.append((stage,saved["meta"]["scale"]))
        models.append(restored)
    dates=np.flatnonzero(target.eligible & target.visible.any(axis=(1,2)))
    selected=set(dates[np.rint(np.asarray([.1,.3,.5,.7,.9])*(len(dates)-1)).astype(int)])
    events=[]
    days=[]
    cases=OUTPUT/"cases"
    cases.mkdir(exist_ok=True)
    for day in dates:
        stamp=str(target.date[day])
        rows=target.targets[day]
        past,_,_=target.inputs(day,specs[2])
        p,_,_=target.density(day,*specs)
        base,maps,eng,_=batch(target,specs,[day])
        fields={ARMS[0]:p}
        for name,stages,tri in zip(ARMS[1:],models,(False,True)):
            out=[field(base,stage(maps,eng,tri),weight)[0].exp() for stage,weight in stages]
            fields[name]=torch.stack(out).mean(0).cpu().numpy()
        mu=float(np.exp(target.count_features(day,specs[2])@beta))
        for name,mass in fields.items():
            if not np.isclose(mass.sum(dtype=float),1.,atol=2e-6):
                raise ValueError(f"Invalid forecast mass at {name} {stamp}")
            values,through,before=locations(mass,target,rows)
            loc_nll=-np.log(values.astype(float))
            n=len(rows)
            days.append({"date":stamp,"model":name,"events":n,"expected_count":mu,"history_known_days":int(target.visible[day].any(axis=1).sum()),
                         "history_fully_known":bool(target.visible[day].all()),"count_nll":mu-n*np.log(mu)+gammaln(n+1),
                         "mass_nll_sum":loc_nll.sum()})
            for i,row in enumerate(rows):
                events.append({"date":stamp,"event_id":target.id[row],"model":name,"mass_nll":loc_nll[i],
                               "ix":target.cells[0][row],"iy":target.cells[1][row],"iz":target.cells[2][row],
                               "area_through_pct":through[i],**{k:int(before[i]<v) for k,v in (
                                   ("hit_1",1.),("hit_2p5",2.5),("hit_5",5.),("hit_10",10.))}})
        if day in selected:
            xyz=target.xyz[np.concatenate(past)]
            np.savez_compressed(cases/f"{stamp}.npz",date=stamp,edges_x=target.edges[0],edges_y=target.edges[1],edges_z=target.edges[2],
                                obs_xyz=target.xyz[rows],obs_id=target.id[rows],past_xyz=xyz,front_x=target.front_x[day],**fields)
    pd.DataFrame(events).to_csv(OUTPUT/"event_scores.csv",index=False)
    pd.DataFrame(days).to_csv(OUTPUT/"day_scores.csv",index=False)
    print(f"Scored {len(dates)} days and {sum(len(target.targets[d]) for d in dates)} events",flush=True)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("fit","score"))
    args=cli.parse_args()
    torch.set_num_threads(2)
    OUTPUT.mkdir(parents=True,exist_ok=True)
    if args.stage=="fit":
        source=load_face("7303")
        all_days=np.flatnonzero(source.eligible & source.visible.any(axis=(1,2)))
        val=all_days[int(len(all_days)*.70):]
        train_days=all_days[source.date[all_days] < source.date[val[0]]-np.timedelta64(8,"D")]
        audit = {"donor":"7303","held_out":"7304","threshold_j":THRESHOLD,"history_cutoff_days":LAGS.tolist(),
                 "eligible_policy":"eligible day with any known date-band in D-8 through D-2",
                 "band_limits_j":[LOW,THRESHOLD],"models":list(ARMS),"grid_volume_m3":float(np.prod(source.pitch)),
                 "epochs":EPOCHS,"seeds":list(SEEDS),"source_train_dates":[str(source.date[d]) for d in train_days],
                 "source_validation_dates":[str(source.date[d]) for d in val],
                 "calibration":"Use only chronological 7303 validation for bandwidth, checkpoint and residual scale. Target read in a separate scoring command.",
                 "ablation":"Identical RBF reference with same 3D mass grid, reference and source-only fitted count head. Shared-capacity convolution. XY only adjusts horizontal scores. Three-view lifts projected corrections into XYZ. No strata. Positive equal-volume ranks use deterministic ties."}
        save_json(OUTPUT/"protocol.json",audit)
        results=reference_validation(source,val)
        specs=results[0][1]
        print(f"Donor reference validation best = {results[0]}",flush=True)
        beta=select_count(source,train_days,specs[2])
        fits=train(source,specs,train_days,val)
        save_json(OUTPUT/"fit.json",{**audit,"reference_specs":list(specs),"reference_validation":results,"count_coefficients":beta.tolist(),
                                     "refinements":fits,"source_last":str(source.date[-1])})
    else:
        frozen=json.loads((OUTPUT/"fit.json").read_text(encoding="utf8"))
        target=load_face("7304")
        if not np.datetime64(frozen["source_last"])<target.date[0]:
            raise ValueError("Target begins before the donor archive ends")
        score(target,frozen["reference_specs"],np.asarray(frozen["count_coefficients"]))


if __name__=="__main__":
    main()
