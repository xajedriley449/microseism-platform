"""Optional same-grid CNN correction around the frozen joint multi-scale reference."""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import torch
from torch import nn

from run_loo import DIMS, METRICS, NAMES, ROOT, VIEW_WEIGHTS, Face, gate_predict, ranked_scores, json_dump


HERE = Path(__file__).resolve().parent
OUT = HERE/"cnn_fits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (41101,41102)
EPOCHS = 7
BATCH = 9
SHRINK = (0.,.25,.5,.75,1.)
VARIANTS = {"xy_cnn":(0,), "xz_cnn":(1,), "yz_cnn":(2,), "triview_cnn":(0,1,2)}


def as_tensor(value):
    return torch.as_tensor(value,device=DEVICE)


class FieldData:
    def __init__(self,face,weights,days):
        self.face=face
        self.days=np.asarray(days)
        self.offsets={d:i for i,d in enumerate(days)}
        self.log_fields=[]
        self.maps=[[],[],[]]
        self.labels=[]
        for d in days:
            info=face.issues[d]
            base=np.einsum("i,ijkl->jkl",weights.astype(np.float32),face.raster_components(d))
            self.log_fields.append(as_tensor(np.log(base)))
            for view,dims in enumerate(DIMS[1:4]):
                self.maps[view].append(as_tensor(self.inputs(info,base,dims)))
            self.labels.append(as_tensor(face.cells[face.labels[d]]))

    def inputs(self,info,base,dims):
        mono=base.sum(axis=tuple(set(range(3))-set(dims)))
        layers=[np.log1p(.1*mono*mono.size)]
        for group in range(2):
            for time in (info.lag<3,info.lag>=3):
                selected=info.rows[(info.band==group)&time]
                hist=np.zeros(mono.shape,np.float32)
                if len(selected):
                    np.add.at(hist,tuple(self.face.cells[selected][:,dims].T),1)
                    hist/=np.sqrt(len(selected))
                layers.extend([np.log1p(12*gaussian_filter(hist,s,mode="constant")) for s in (.8,2.4)])
        return np.stack(layers).astype(np.float32)

    def batch(self,days):
        i=[self.offsets[d] for d in days]
        p=torch.stack([self.log_fields[k] for k in i])
        maps=tuple(torch.stack([view[k] for k in i]) for view in self.maps)
        labels=torch.cat([torch.column_stack((torch.full((len(self.labels[k]),),j,device=DEVICE,dtype=torch.long),
                                            self.labels[k])) for j,k in enumerate(i)])
        return p,maps,labels


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.Sequential(nn.Conv2d(9,10,5,padding=2),nn.SiLU(),nn.Conv2d(10,8,3,padding=1),
                                   nn.SiLU(),nn.Conv2d(8,1,1))
        self.skip=nn.Conv2d(9,1,1,bias=False)
        nn.init.zeros_(self.encoder[-1].bias)
        nn.init.zeros_(self.encoder[-1].weight)
        nn.init.zeros_(self.skip.weight)

    def forward(self,inputs,views):
        delta=0
        for i in views:
            surface=(self.encoder(inputs[i])+self.skip(inputs[i]))[:,0]
            dims=DIMS[1+i]
            omitted=next(j for j in range(3) if j not in dims)
            delta=delta+surface.unsqueeze(omitted+1)
        return 1.65*torch.tanh(delta/(1.65*np.sqrt(len(views))))


def corrected(base,delta,strength):
    raw=base+delta*strength
    return (raw-raw.flatten(1).logsumexp(1)[:,None,None,None]).exp()


def event_probabilities(field,labels,dimensions=DIMS[:4]):
    values=[]
    for dims in dimensions:
        axis=tuple(j+1 for j in range(3) if j not in dims)
        view=field.sum(dim=axis) if axis else field
        idx=[labels[:,0],*(labels[:,k+1] for k in dims)]
        values.append(view[tuple(idx)])
    return torch.column_stack(values)


@torch.inference_mode()
def validate(model, data, valid, views):
    result=[]
    for name,dates in valid.items():
        total=np.zeros((len(SHRINK),4))
        c=0
        for i in range(0,len(dates),BATCH):
            p,x,which=data[name].batch(dates[i:i+BATCH])
            delta=model(x,views)
            for j,scale in enumerate(SHRINK):
                field=corrected(p,delta,scale)
                total[j]-=event_probabilities(field,which).log().sum(0).cpu().numpy()
            c+=len(which)
        result.append(total/c)
    return np.stack(result)


def training(faces, outer, frozen, dest):
    donors=frozen["sources"]
    weights=gate_predict(frozen["models"]["stat_joint"],np.empty(0))[0]
    data={}
    earlier={}
    valid={}
    for name in donors:
        f=faces[name]
        dates=f.test_days
        cut=f.dates[dates[int(.78*len(dates))]]
        positive=np.array([d for d in dates if len(f.labels[d])])
        earlier[name]=positive[f.dates[positive]<cut-np.timedelta64(8,"D")]
        valid[name]=positive[f.dates[positive]>=cut]
        data[name]=FieldData(f,weights,np.r_[earlier[name],valid[name]])
    picked=[]
    for arm,views in VARIANTS.items():
        for seed in SEEDS:
            torch.manual_seed(seed)
            rng=np.random.default_rng(seed)
            network=Residual().to(DEVICE)
            opt=torch.optim.AdamW(network.parameters(),lr=.004,weight_decay=.02)
            vw=as_tensor(VIEW_WEIGHTS[:4].astype(np.float32))
            best=(np.inf,None,None,None,None)
            for epoch in range(EPOCHS+1):
                if epoch:
                    network.train()
                    batches=[]
                    for n,choices in earlier.items():
                        sample=rng.choice(choices,size=min(len(choices),64),replace=False)
                        batches.extend((n,sample[j:j+BATCH]) for j in range(0,len(sample),BATCH))
                    rng.shuffle(batches)
                    for n,group in batches:
                        p,x,event=data[n].batch(group)
                        delta=network(x,views)
                        q=corrected(p,delta,1.)
                        loss=-(event_probabilities(q,event).log()@vw).mean()+.016*delta.square().mean()
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                network.eval()
                score=validate(network,data,valid,views)
                delta=score-score[:,0:1,:]
                mean=delta.mean(0)
                quality=mean@VIEW_WEIGHTS[:4]
                # Guard every marginal on donor average and discourage large per-donor loss.
                permissible=(mean<=.012).all(1)&((delta@VIEW_WEIGHTS[:4])<=.035).all(0)
                choice=int(np.argmin(np.where(permissible,quality,np.inf)))
                if quality[choice]<best[0]-1e-6:
                    best=(float(quality[choice]),epoch,SHRINK[choice],
                          {k:v.detach().cpu().clone() for k,v in network.state_dict().items()},mean[choice].tolist())
            meta={"outer_target":outer,"model":arm,"seed":seed,"epoch":best[1],"scale":best[2],
                  "mean_donor_validation_deltas_xyz_xy_xz_yz":best[4],"donors":donors}
            torch.save({"state":best[3],"meta":meta},dest/f"{arm}_{seed}.pt")
            picked.append(meta)
            print(meta,flush=True)
    json_dump(dest/"fit.json",{"target":outer,"sources":donors,"architecture":"Shared 2D CNN, per-plane log corrections lifted into XYZ",
                             "base":"frozen stat_joint KDE mixture","validation":"same held-late donor positive dates for all branches",
                             "trials":picked,
                             "source_validation_first_date":{n:str(faces[n].dates[valid[n][0]]) for n in valid}})


@torch.inference_mode()
def replay(face, frozen, path):
    models={}
    for name in VARIANTS:
        arms=[]
        for seed in SEEDS:
            stage=torch.load(path/f"{name}_{seed}.pt",map_location="cpu",weights_only=True)
            m=Residual().to(DEVICE).eval()
            m.load_state_dict(stage["state"])
            arms.append((m,stage["meta"]["scale"]))
        models[name]=arms
    weights=gate_predict(frozen["models"]["stat_joint"],np.empty(0))[0]
    recorded=pd.read_csv(ROOT/face.name/"day_scores.csv").query("model=='stat_joint'")
    measures=[]
    for days in np.array_split(np.array([d for d in face.test_days if len(face.labels[d])]),
                               max(1,len(face.test_days)//42)):
        data=FieldData(face,weights,days)
        for d in days:
            p,x,labels=data.batch([d])
            loc=labels[:,1:].cpu().numpy()
            flat=np.ravel_multi_index(tuple(loc.T),face.shape)
            for name,nets in models.items():
                q=torch.stack([corrected(p,net(x,VARIANTS[name]),s) for net,s in nets]).mean(0)
                exact=event_probabilities(q,labels,DIMS)
                losses=-np.log(exact.cpu().numpy().astype(float))
                volume=ranked_scores(q[0].cpu().numpy(),flat)
                for i,row in enumerate(face.labels[d]):
                    measures.append({"date":str(face.dates[d]),"event_id":face.ids[row],"model":name,
                                     **dict(zip(METRICS,losses[i])),
                                     **{f"hit_{k}":int(volume[i]<v) for k,v in (("1",.01),("2p5",.025),("5",.05),("10",.10))},
                                     "volume_through_pct":100*(volume[i]+1/face.size),
                                     "ix":loc[i,0],"iy":loc[i,1],"iz":loc[i,2]})
        del data
    events=pd.DataFrame(measures)
    refs=pd.read_csv(ROOT/face.name/"event_scores.csv",dtype={"event_id":str}).query("model=='stat_joint'")
    for name,group in events.groupby("model"):
        key=["date","event_id","ix","iy","iz"]
        a,b=[x[key].sort_values(key).reset_index(drop=True) for x in (refs,group)]
        pd.testing.assert_frame_equal(a,b)
    events.to_csv(path/"event_scores.csv",index=False)
    pd.concat([recorded.assign(model=a) for a in VARIANTS]).to_csv(path/"day_scores.csv",index=False)
    print(events.groupby("model")[list(METRICS)+["hit_5"]].mean().to_string(),flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--targets",nargs="+",choices=NAMES,default=NAMES)
    args=parser.parse_args()
    torch.set_num_threads(2)
    faces={k:Face(k) for k in NAMES}
    for n in args.targets:
        path=OUT/n
        path.mkdir(parents=True,exist_ok=True)
        fit=json.loads((ROOT/n/"fit.json").read_text(encoding="utf8"))
        if not (path/"fit.json").is_file():
            training(faces,n,fit,path)
        if not (path/"event_scores.csv").is_file():
            replay(faces[n],fit,path)


if __name__=="__main__":
    main()
