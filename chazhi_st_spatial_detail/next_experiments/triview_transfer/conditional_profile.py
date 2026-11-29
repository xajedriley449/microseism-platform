"""Keep a locked XY marginal and train the additional views on conditional depth."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from run_transfer import (ARMS, Correction, DEVICE, EPOCHS, GATES, OUTPUT, SEEDS, batch,
                          field, load_face, locations, save_json)


OUT = OUTPUT/"profile_control"
MODELS = ("reference","xy_refinement","triview_refinement","locked_views_conditional","trained_vertical_views")


class VerticalAdjustment(nn.Module):
    def __init__(self):
        super().__init__()
        common = Correction()
        self.encoder, self.skip = common.encoder, common.direct

    def planes(self, maps):
        return [(self.encoder(x)+self.skip(x))[:,0] for x in maps[1:]]

    def full_delta(self, maps):
        xz,yz = self.planes(maps)
        return 1.5*torch.tanh((xz[:,:,None,:]+yz[:,None,:,:])/(1.5*np.sqrt(2.)))

    def conditional_nll(self, base, maps, events, scale=1.):
        b,x,y,z = events
        xz,yz = self.planes(maps)
        delta = 1.5*torch.tanh((xz[b,x]+yz[b,y])/(1.5*np.sqrt(2.)))
        logp = base[b,x,y]+scale*delta
        score = logp[torch.arange(len(z),device=DEVICE),z]-logp.logsumexp(dim=1)
        return -score.mean(), delta


def train(source, specs, history, validation):
    early = [d for d in history if len(source.targets[d])]
    valid = [d for d in validation if len(source.targets[d])]
    packets={d:batch(source,specs,[d]) for d in set(early+valid)}
    val_events=sum(packets[d][3].shape[1] for d in valid)
    metadata=[]
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        network=VerticalAdjustment().to(DEVICE)
        optimizer=torch.optim.AdamW(network.parameters(),lr=.004,weight_decay=.02)
        best=(np.inf,None,None,None)
        for ep in range(EPOCHS+1):
            if ep:
                network.train()
                shuffled=rng.permutation(early)
                for offset in range(0,len(shuffled),6):
                    samples=[packets[d] for d in shuffled[offset:offset+6]]
                    b=torch.cat([p[0] for p in samples])
                    views=(None,*(torch.cat([p[1][i] for p in samples]) for i in (1,2)))
                    idx=torch.cat([p[3]+torch.as_tensor([k,0,0,0],device=DEVICE)[:,None] for k,p in enumerate(samples)],dim=1)
                    loss,delta=network.conditional_nll(b,views,idx)
                    optimizer.zero_grad(set_to_none=True)
                    (loss+.025*delta.square().mean()).backward()
                    optimizer.step()
            network.eval()
            with torch.no_grad():
                score=np.zeros(len(GATES))
                for d in valid:
                    b,views,_,idx=packets[d]
                    for j,s in enumerate(GATES):
                        nll,_=network.conditional_nll(b,views,idx,s)
                        score[j]+=float(nll)*idx.shape[1]
                score/=val_events
            at=int(np.argmin(score))
            if score[at]<best[0]-1e-6:
                best=(float(score[at]),ep,GATES[at],{k:v.detach().cpu().clone() for k,v in network.state_dict().items()})
        info={"seed":seed,"source_vertical_nll":best[0],"epoch":best[1],"scale":best[2]}
        metadata.append(info)
        torch.save({"state":best[3],"meta":info},OUT/f"vertical_{seed}.pt")
        print(info,flush=True)
    save_json(OUT/"fit.json",{"target_used_for_fitting":False,"status":"exploratory after the primary held-out analysis",
                            "rule":"Keep the frozen XY-only model XY marginal. Learn XZ+YZ log residual by conditional Z NLL on 7303 only.",
                            "settings":metadata})


def restore(location, constructor):
    sets=[]
    for seed in SEEDS:
        pkg=torch.load(location(seed),map_location="cpu",weights_only=True)
        model=constructor().to(DEVICE).eval()
        model.load_state_dict(pkg["state"])
        sets.append((model,pkg["meta"]["scale"]))
    return sets


@torch.inference_mode()
def replay(target,specs):
    xy,tri=[restore(lambda seed: OUTPUT/f"{name}_{seed}.pt",Correction) for name in ARMS[1:]]
    vertical=restore(lambda seed: OUT/f"vertical_{seed}.pt",VerticalAdjustment)
    bins=[]
    observations=pd.read_csv(OUTPUT/"event_scores.csv",dtype={"event_id":str})
    dates=np.flatnonzero(target.eligible & target.visible.any(axis=(1,2)))
    for day in dates:
        rows=target.targets[day]
        if not len(rows):
            continue
        base,views,eng,events=batch(target,specs,[day])
        fields=[torch.stack([field(base,v(views,eng,n),s)[0].exp() for v,s in models]).mean(0)
                for n,models in ((False,xy),(True,tri))]
        xy_mass=fields[0].sum(2)
        # This diagnostic re-uses the frozen three-view ensemble. The final arm learns depth directly.
        same_xy=fields[1]/fields[1].sum(2,keepdim=True)*xy_mass[:,:,None]
        support=torch.stack([(base+v.full_delta(views)*s)[0].softmax(2) for v,s in vertical]).mean(0)
        trained=support*xy_mass[:,:,None]
        for expanded in (same_xy,trained):
            torch.testing.assert_close(expanded.sum(2),xy_mass,atol=2e-7,rtol=1e-6)
        for name,p in zip(MODELS,(base[0].exp(),*fields,same_xy,trained),strict=True):
            p=p.cpu().numpy()
            values,through,before=locations(p,target,rows)
            ix,iy=target.cells[0][rows],target.cells[1][rows]
            horizontal=p.sum(2,dtype=float)[ix,iy]
            joint=-np.log(values.astype(float))
            xynll=-np.log(horizontal)
            for i,row in enumerate(rows):
                bins.append({"date":str(target.date[day]),"event_id":target.id[row],"model":name,"mass_nll":joint[i],
                             "xy_nll":xynll[i],"z_given_xy_nll":joint[i]-xynll[i],"area_through_pct":through[i],
                             **{f"hit_{label}":int(before[i]<limit) for label,limit in (("1",1.),("2p5",2.5),("5",5.),("10",10.))}})
    result=pd.DataFrame(bins)
    original=result[result.model.isin(ARMS)].set_index(["date","event_id","model"]).sort_index()
    ref=observations.set_index(["date","event_id","model"]).sort_index()
    pd.testing.assert_index_equal(original.index,ref.index)
    np.testing.assert_allclose(original.mass_nll,ref.mass_nll,atol=1.2e-6)
    result.to_csv(OUT/"event_scores.csv",index=False)
    stats=result.groupby("model",sort=False).agg(events=("event_id","size"),mass_nll=("mass_nll","mean"),
                                               xy_nll=("xy_nll","mean"),z_given_xy_nll=("z_given_xy_nll","mean"),
                                               hit_1=("hit_1","sum"),hit_2p5=("hit_2p5","sum"),hit_5=("hit_5","sum"))
    stats.to_csv(OUT/"summary.csv")
    print(stats.to_string(),flush=True)
    compare(result)


def compare(results):
    keys=["date","event_id"]
    first=pd.read_csv(OUTPUT/"day_scores.csv").date.min()
    last=pd.read_csv(OUTPUT/"day_scores.csv").date.max()
    width=(pd.Timestamp(last)-pd.Timestamp(first)).days//14+1
    draws=np.random.default_rng(63061208).integers(width,size=(5000,width))
    records=[]
    for a,b in (("xy_refinement","triview_refinement"),("xy_refinement","locked_views_conditional"),
                ("xy_refinement","trained_vertical_views"),("reference","trained_vertical_views")):
        x,y=(results[results.model.eq(m)].set_index(keys).sort_index() for m in (a,b))
        pd.testing.assert_index_equal(x.index,y.index)
        block=(pd.to_datetime(x.index.get_level_values(0))-pd.Timestamp(first)).days.to_numpy()//14
        den=np.bincount(block,minlength=width)[draws].sum(1)
        for metric in ("mass_nll","xy_nll","z_given_xy_nll","hit_1","hit_2p5","hit_5"):
            d=y[metric].to_numpy()-x[metric].to_numpy()
            num=np.bincount(block,weights=d,minlength=width)[draws].sum(1)
            q=np.quantile(num[den>0]/den[den>0],[.025,.975])
            records.append({"reference":a,"comparison":b,"metric":metric,"delta":d.mean(),"q025":q[0],"q975":q[1]})
    pd.DataFrame(records).to_csv(OUT/"paired_14d.csv",index=False)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    args=parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(exist_ok=True)
    fit=json.loads((OUTPUT/"fit.json").read_text(encoding="utf8"))
    specs=fit["reference_specs"]
    if args.stage=="fit":
        src=load_face("7303")
        select=lambda key: np.flatnonzero(np.isin(src.date,np.asarray(fit[key],dtype="datetime64[D]")))
        train(src,specs,select("source_train_dates"),select("source_validation_dates"))
    else:
        replay(load_face("7304"),specs)


if __name__=="__main__":
    main()
