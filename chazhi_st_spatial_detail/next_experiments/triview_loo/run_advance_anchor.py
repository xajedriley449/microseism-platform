"""Guard transported three-view forecasts with a donor-selected XZ anchor."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_anisotropic import ORIGINAL,EXTENSIONS,compare
from run_transport import TransportFace,SHIFTED
import run_loo as core


HERE=Path(__file__).resolve().parent
OUT=HERE/"advance_anchored"
CHOICES=(.10,1/6,.20,.25)


def choose_weight(sources, models, masks):
    if len(sources)<2:
        return 1/6,{}
    risks={}
    arms=("xz_only","triview")
    for name in sources:
        train={n:s for n,s in sources.items() if n!=name}
        valid={name:sources[name]}
        i=core.reference_choice(train,masks)
        stage=core.fit_gate(train,"stat_joint",.055,core.anchor(i),masks)
        prior=core.gate_predict(stage,np.empty(0))[0]
        values=[]
        for arm in arms:
            state=core.fit_gate(train,arm,models[arm]["penalty"],prior,masks)
            p,x,_=core.feature_data(valid,arm,masks)
            w=core.gate_predict(state,x)
            values.append(np.einsum("nk,nk->n",p[:,0,:],w))
        errors=[float(np.mean(np.log(values[0])-np.log((1-g)*values[0]+g*values[1]))) for g in CHOICES]
        risks[name]=errors
    values=np.asarray(list(risks.values()))
    cost=values.mean(0)+.25*np.maximum(values.max(0),0.)
    best=int(np.argmin(cost))
    return CHOICES[best],risks


def paired_anchor(out,old,site):
    new=pd.read_csv(out/"event_scores.csv",dtype={"event_id":str})
    old_scores=pd.read_csv(old/"event_scores.csv",dtype={"event_id":str})
    idx=["date","event_id","ix","iy","iz"]
    arm=new[new.model.eq(core.ADVANCE_ANCHORED)].set_index(idx).sort_index()
    sources={"original_xz":old_scores[old_scores.model.eq("xz_only")],
             "original_bounded":old_scores[old_scores.model.eq("tri_bounded")],
             "transported_xz":new[new.model.eq("xz_only")],
             "transported_triview":new[new.model.eq("triview")]}
    dates=pd.read_csv(out/"day_scores.csv").date
    origin,end=pd.Timestamp(dates.min()),pd.Timestamp(dates.max())
    blocks=(pd.to_datetime(arm.index.get_level_values("date"))-origin).days.to_numpy()//14
    width=(end-origin).days//14+1
    samples=np.random.default_rng(63061208).integers(width,size=(5_000,width))
    den=np.bincount(blocks,minlength=width)[samples].sum(1)
    pairs=[]
    for name,reference in sources.items():
        r=reference.set_index(idx).sort_index()
        pd.testing.assert_index_equal(r.index,arm.index)
        for metric in (*core.METRICS,"hit_1","hit_2p5","hit_5","hit_10"):
            vals=arm[metric].to_numpy()-r[metric].to_numpy()
            weighted=np.bincount(blocks,weights=vals,minlength=width)[samples].sum(1)
            lo,hi=np.quantile(weighted[den>0]/den[den>0],[.025,.975])
            pairs.append({"site":site,"candidate":core.ADVANCE_ANCHORED,"reference":name,"metric":metric,
                          "events":len(vals),"baseline":float(r[metric].mean()),"value":float(arm[metric].mean()),
                          "delta":float(vals.mean()),"q025":lo,"q975":hi})
    out_file=pd.DataFrame(pairs)
    out_file.to_csv(out/"paired.csv",index=False)
    print(out_file.query("metric=='xyz_nll'").round(5).to_string(index=False),flush=True)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=["whole_face","archive_forward"],default="whole_face")
    parser.add_argument("--targets",nargs="+",choices=core.NAMES,default=core.NAMES)
    args=parser.parse_args()
    core.COMPONENTS=(*ORIGINAL,*EXTENSIONS,*SHIFTED)
    core.VIEW_WEIGHTS=np.array([.70,.10,.10,.10,0.])
    faces={n:TransportFace(n) for n in core.NAMES}
    bank=core.sample_bank(faces)
    for n in args.targets:
        old=(core.ROOT if args.scope=="whole_face" else HERE/"archive_forward")/n
        adapted=HERE/"transported"/args.scope/n
        with_fit=adapted/"fit.json"
        if not with_fit.is_file():
            continue
        dst=OUT/args.scope/n
        dst.mkdir(parents=True,exist_ok=True)
        spec=json.loads(with_fit.read_text(encoding="utf8"))
        if tuple(tuple(c) for c in spec["components"])!=core.COMPONENTS:
            raise ValueError("Transported model's frozen candidate bank does not match")
        sources={k:bank[k] for k in spec["sources"]}
        masks=None
        if args.scope=="archive_forward":
            cutoff=np.datetime64(json.loads((old/"fit.json").read_text(encoding="utf8"))["exclusive_archive_launch_guard"])
            masks={k:faces[k].dates<cutoff for k in sources}
        strength,risks=choose_weight(sources,spec["models"],masks)
        core.json_dump(dst/"fit.json",{"target":n,"sources":list(sources),"scope":args.scope,
                 "fixed_candidates":CHOICES,"triview_weight":strength,"donor_validation_delta_xyz_vs_anchor":risks,
                 "selection":"Mean donor XYZ log loss difference plus 0.25 times positive worst donor difference",
                 "experiment_status":"Exploratory modification after previously inspecting holdout results. No target observations used to choose the weight.",
                 "transport_model":str(with_fit)})
        core.score(faces[n],dst,spec["reference"],spec["models"],np.asarray(spec["count_beta"]),advance_anchor=strength)
        paired_anchor(dst,old,n)


if __name__=="__main__":
    main()
