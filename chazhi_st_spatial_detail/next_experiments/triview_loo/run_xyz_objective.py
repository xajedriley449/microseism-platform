"""Contrast an XYZ-only training objective with the frozen multi-marginal objective."""

from argparse import ArgumentParser
from contextlib import contextmanager
import json

import numpy as np
import pandas as pd

import run_loo as base
from run_expert_mix import KEYS, score_pairs


OUTPUT = base.HERE / "xyz_objective"
ARMS = {"xz_xyz_loss": "xz_only", "threeview_xyz_loss": "triview"}


@contextmanager
def xyz_only_loss():
    weight = base.VIEW_WEIGHTS
    base.VIEW_WEIGHTS = np.array([1., 0., 0., 0., 0.])
    try:
        yield
    finally:
        base.VIEW_WEIGHTS = weight


def check_field(case, field, rows):
    np.testing.assert_allclose(field.sum(dtype=float), 1., atol=2e-6, rtol=0.)
    matching = rows[rows.date.eq(str(case["date"].item()))].set_index("event_id")
    xyz = matching.reindex(case["obs_id"])[["ix","iy","iz"]].to_numpy(dtype=int)
    nll = -np.log(base.event_values(field, xyz))
    np.testing.assert_allclose(nll, matching.reindex(case["obs_id"])[list(base.METRICS)], atol=5e-6, rtol=0.)


def run(faces, bank, target):
    out = OUTPUT / target
    cases = out / "cases"
    cases.mkdir(parents=True,exist_ok=True)
    path = base.ROOT / target
    frozen = json.loads((path / "fit.json").read_text(encoding="utf-8"))
    donor_names = [name for name in faces if name != target]
    if set(donor_names) != set(frozen["sources"]):
        raise ValueError("Unexpected frozen donor split")
    donors = {name: bank[name] for name in donor_names}
    with xyz_only_loss():
        _, models, risk = base.select_and_train(donors)
    face, marks = faces[target], bank[target]
    truth = pd.read_csv(path / "event_scores.csv", dtype={"event_id":str}).query("model=='xz_only'")
    dates, ix = [], []
    for day in np.unique(marks.day):
        dates.extend([str(face.dates[day])]*len(face.labels[day]))
        ix.extend(face.labels[day])
    ix = np.array(ix)
    manifest = pd.DataFrame({"date":dates,"event_id":face.ids[ix],"ix":face.cells[ix,0],"iy":face.cells[ix,1],"iz":face.cells[ix,2]})
    order = manifest.set_index(KEYS).index
    old = truth.set_index(KEYS).reindex(order)
    xz = np.einsum("ndk,nk->nd", marks.densities, base.gate_predict(frozen["models"]["xz_only"],marks.features["xz_only"]))
    np.testing.assert_allclose(-np.log(xz), old[list(base.METRICS)].to_numpy(), atol=1e-9, rtol=1e-7)
    evaluated = [truth]
    for name, original in ARMS.items():
        seen = base.gate_predict(models[original],marks.features[original])
        probs = np.einsum("ndk,nk->nd", marks.densities, seen)
        evaluated.append(pd.concat([manifest,pd.DataFrame(-np.log(probs),columns=base.METRICS)],axis=1).assign(model=name))
    scores = pd.concat(evaluated,ignore_index=True)
    for k in sorted((path/"cases").glob("*.npz")):
        with np.load(k,allow_pickle=False) as old_case:
            case = {key:old_case[key] for key in ("date","edges_x","edges_y","edges_z","obs_xyz","obs_id","past_xyz","xz_only")}
        day = int(np.searchsorted(face.dates,np.datetime64(str(case["date"].item()))))
        kernels = face.raster_components(day)
        for candidate, arm in ARMS.items():
            context = base.combine_features(face.issues[day].features,arm)
            weights = base.gate_predict(models[arm],context)[0].astype(np.float32)
            field = np.einsum("i,ijkl->jkl",weights,kernels)
            check_field(case,field,scores[scores.model.eq(candidate)])
            case[candidate] = field
        np.savez_compressed(cases/k.name,**case)
    scores.to_csv(out/"event_scores.csv",index=False)
    keep = pd.DataFrame(score_pairs(target,scores))
    keep.to_csv(out/"paired.csv",index=False)
    base.json_dump(out/"fit.json",{"target":target,"sources":donor_names,"fit_objective":"negative log XYZ cell probability",
                                 "models":{arm:models[old] for arm,old in ARMS.items()},"inner_donor_losses":risk})
    print(keep.query("metric=='xyz_nll'").round(5).to_string(index=False),flush=True)
    return keep


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--targets",nargs="+",choices=base.NAMES,default=base.NAMES)
    args=parser.parse_args()
    faces={name:base.Face(name) for name in base.NAMES}
    bank=base.sample_bank(faces)
    pd.concat([run(faces,bank,target) for target in args.targets],ignore_index=True).to_csv(OUTPUT/"paired.csv",index=False)


if __name__=="__main__":
    main()
