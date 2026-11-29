"""Profile study with separate along-face, cross-face and vertical kernel scales."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_loo as core


HERE=Path(__file__).resolve().parent
OUT=HERE/"anisotropic"
ORIGINAL=core.COMPONENTS
# x, y, z bandwidths in metres, recency half-life, high-band mass, uniform floor
EXTENSIONS=(
    (20.,14.,8.,5.,.15,.025),
    (33.,18.,9.,3.,.25,.025),
    (55.,16.,9.,4.,.30,.025),
    (82.,18.,16.,6.,.30,.025),
    (36.,25.,10.,4.,.55,.025),
    (60.,32.,12.,5.,.50,.025),
    (84.,40.,16.,5.,.40,.025),
    (125.,46.,23.,5.,.30,.025),
    (20.,56.,9.,5.,.15,.025),
    (29.,82.,15.,4.,.30,.025),
    (52.,95.,18.,4.,.50,.025),
    (24.,24.,5.,2.5,.50,.009),
    (34.,22.,7.,1.5,.60,.009),
    (56.,27.,10.,2.5,.80,.014),
    (72.,35.,15.,5.,.90,.036),
    (24.,16.,5.,1.,.10,.025),
    (38.,22.,7.,1.,.15,.025),
    (70.,30.,15.,1.,.15,.050),
    (29.,18.,8.,7.,.05,.009),
    (52.,26.,12.,7.,.05,.009),
    (26.,22.,12.,5.,.35,.075),
    (62.,40.,18.,4.,.45,.105),
    (82.,53.,30.,6.,.55,.150),
)


class ProfileFace(core.Face):
    def features(self, day, rows, bands, lags):
        old=list(super().features(day,rows,bands,lags))
        for j,dims in enumerate(core.DIMS[1:4]):
            xyz=self.xyz[rows][:,dims]
            if len(xyz)<4:
                old[j+1]=np.r_[old[j+1],0.,0.,0.]
                continue
            lo,hi=np.quantile(xyz,[.06,.94],axis=0)
            xyz=xyz.clip(lo,hi)
            center=xyz-np.median(xyz,axis=0)
            w=np.exp2(-lags/4.)
            var=np.average(center**2,axis=0,weights=w)
            c=np.average(center[:,0]*center[:,1],weights=w)/np.sqrt((var+16.).prod())
            diff=np.log((np.sqrt(var[0])+10)/(np.sqrt(var[1])+10))
            b=xyz[bands==1]
            contrast=np.linalg.norm((np.median(b,axis=0)-np.median(xyz,axis=0))/
                                    (np.sqrt(var)+25.)) if len(b) else 0.
            old[j+1]=np.r_[old[j+1],c,np.clip(diff,-2.5,2.5),np.clip(contrast,0,3)]
        return tuple(old)


def compare(root,old,site):
    new=pd.read_csv(root/"event_scores.csv",dtype={"event_id":str})
    original=pd.read_csv(old/"event_scores.csv",dtype={"event_id":str})
    key=["date","event_id","ix","iy","iz"]
    base=original[original.model.eq("xz_only")].set_index(key).sort_index()
    local=original[original.model.eq("stat_joint")].set_index(key).sort_index()
    gathered=[]
    day=pd.read_csv(old/"day_scores.csv").date
    start,end=pd.Timestamp(day.min()),pd.Timestamp(day.max())
    width=(end-start).days//14+1
    draw=np.random.default_rng(63061208).integers(width,size=(5_000,width))
    for name,g in new.groupby("model"):
        tested=g.set_index(key).sort_index()
        pd.testing.assert_index_equal(tested.index,base.index)
        blocks=(pd.to_datetime(tested.index.get_level_values("date"))-start).days.to_numpy()//14
        den=np.bincount(blocks,minlength=width)[draw].sum(1)
        for label,b in [("frozen_xz",base),("frozen_stat_joint",local)]:
            for metric in (*core.METRICS,"hit_5"):
                delta=tested[metric].to_numpy()-b[metric].to_numpy()
                nums=np.bincount(blocks,delta,minlength=width)[draw].sum(1)
                low,high=np.quantile(nums[den>0]/den[den>0],[.025,.975])
                gathered.append({"site":site,"model":name,"baseline":label,"metric":metric,"n":len(delta),
                                 "value":tested[metric].mean(),"ref_value":b[metric].mean(),"delta":delta.mean(),
                                 "q025":low,"q975":high})
    result=pd.DataFrame(gathered)
    result.to_csv(root/"paired_against_frozen.csv",index=False)
    print(result.query("metric=='xyz_nll' and baseline=='frozen_xz'")[["site","model","value","delta","q025","q975"]].round(5).to_string(index=False),flush=True)


def main(face_type=ProfileFace, extra=(), out=OUT,
         change="Add distinct horizontal direction scales, extra recency and background alternatives, and history-only projected covariance features."):
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--scope",choices=["whole_face","archive_forward"],default="whole_face")
    parser.add_argument("--targets",nargs="+",choices=core.NAMES,default=core.NAMES)
    args=parser.parse_args()
    core.COMPONENTS=(*ORIGINAL,*EXTENSIONS,*extra)
    # Prefer the 3D primary endpoint while keeping the three planes in donor selection.
    core.VIEW_WEIGHTS=np.array([.70,.10,.10,.10,0.])
    faces={n:face_type(n) for n in core.NAMES}
    bank=core.sample_bank(faces)
    for n in args.targets:
        old=(core.ROOT if args.scope=="whole_face" else HERE/"archive_forward")/n
        if not (old/"fit.json").exists():
            continue
        protocol=json.loads((old/"fit.json").read_text(encoding="utf8"))
        masks=None
        if args.scope=="archive_forward":
            cutoff=np.datetime64(protocol["exclusive_archive_launch_guard"])
            masks={k:faces[k].dates<cutoff for k in protocol["sources"]}
        sources={k:bank[k] for k in protocol["sources"]}
        destination=out/args.scope/n
        destination.mkdir(parents=True,exist_ok=True)
        fit=destination/"fit.json"
        if fit.exists():
            recipe=json.loads(fit.read_text(encoding="utf8"))
            index,weights,beta=recipe["reference"],recipe["models"],recipe["count_beta"]
        else:
            index,weights,risks=core.select_and_train(sources,masks)
            beta=protocol["count_beta"]
            core.json_dump(fit,{"scope":args.scope,"target":n,"sources":list(sources),
                     "reference":index,"components":core.COMPONENTS,"models":weights,"count_beta":beta,
                     "score_weights_xyz_xy_xz_yz":core.VIEW_WEIGHTS[:4].tolist(),"risks":risks,
                     "status":"Exploratory redesign following earlier holdout analysis. No target used in fit.",
                     "change":change})
        core.score(faces[n],destination,index,weights,np.asarray(beta),profile=True)
        compare(destination,old,n)


if __name__=="__main__":
    main()
