"""Compare fixed-XY section calibration with a control preserving both marginals."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREV = ROOT / "dongtan_reinforcement_20261207"
sys.path[:0] = [str(PREV / "budget"), str(HERE.parent / "coordinate_uncertainty")]
from run_budget import FORMAL, intervals, iter_fields, minimum_budget
from run_causal_fusion import projections

COMPARISONS = [
    ("sections", "baseline_z_matched"),
    ("sections_z_matched", "baseline"),
    ("sections", "baseline"),
]
PERIOD = {**FORMAL, "later": ("2024-06-17", "2025-10-20")}
TOL = 2e-9


def rake(field, target, device):
    if field.shape != target.shape or field.ndim != 3 or field.size == 0:
        raise ValueError("Marginal matching requires two nonempty probability fields on the same 3-D grid")
    matrix = torch.from_numpy(field.reshape(field.shape[0],-1)).to(device=device, dtype=torch.float64)
    wanted = torch.from_numpy(target.reshape(target.shape[0],-1)).to(device=device, dtype=torch.float64)
    for mass in (matrix, wanted):
        if not torch.isfinite(mass).all() or mass.min() < 0:
            raise ValueError("Marginal matching requires finite, nonnegative mass")
        if not ((mass.sum(dim=0) > 0).all() and (mass.sum(dim=1) > 0).all()):
            raise ValueError("Marginal matching requires positive mass in every XY column and Z layer")
    z = wanted.sum(dim=1)
    xy = wanted.sum(dim=0)
    scale_xy = torch.ones_like(xy)
    t = matrix.T
    for iteration in range(1, 2001):
        scale_z = z / (matrix @ scale_xy)
        scale_xy = xy / (t @ scale_z)
        if iteration % 10 == 0:
            now = scale_z * (matrix @ scale_xy)
            if torch.max(torch.abs(now / z - 1)).item() < TOL:
                break
    else:
        raise RuntimeError("Proportional fitting failed the relative marginal tolerance")
    matched = matrix * scale_z[:, None] * scale_xy[None, :]
    got_xy, got_z = matched.sum(dim=0), matched.sum(dim=1)
    error = {
        "iterations": iteration,
        "max_relative_z": torch.max(torch.abs(got_z/z-1)).item(),
        "max_relative_xy": torch.max(torch.abs(got_xy/xy-1)).item(),
        "tv_z": torch.sum(torch.abs(got_z-z)).item()/2,
        "tv_xy": torch.sum(torch.abs(got_xy-xy)).item()/2,
    }
    assert error["max_relative_z"] < TOL and error["max_relative_xy"] < TOL
    return matched.cpu().numpy().reshape(field.shape), error


def historical():
    for record, volume, coords, edges, fields in iter_fields(FORMAL, include_compact=False):
        yield record, volume, coords, edges, fields["full_base"], fields["same_xy_sections"]


def later():
    from later_fields import iter_later_fields

    for observed, volume, coords, axes, raw, adjusted in iter_later_fields():
        record = observed[["event_id","day"]].assign(split="later", band=np.where(observed.energy_j.ge(100000), 3, 2))
        yield record, volume, coords, axes, raw, adjusted


def verify_legacy(table):
    earlier = pd.read_csv(PREV/"budget/event_ranks.csv",parse_dates=["day"])
    ext = pd.read_csv(PREV/"replication/results/event_scores.csv",parse_dates=["day"])
    for model, h, l in (("baseline","full_base","network_base"),
                        ("sections","same_xy_sections","section_update")):
        a = earlier[earlier["model"].eq(h)].assign(hit1=lambda t:t.minimum_pct.le(1+1e-11),
                                                    hit5=lambda t:t.minimum_pct.le(5+1e-11))
        b = ext[ext["method"].eq(l)].assign(split="later")
        keys=["event_id","day","split"]
        expected = pd.concat([a,b],ignore_index=True).set_index(keys)
        actual = table[table["model"].eq(model)].set_index(keys)
        found = expected.reindex(actual.index)
        assert found["xyz_nll"].notna().all() and not actual.index.duplicated().any()
        np.testing.assert_allclose(actual[["xyz_nll","xy_nll","z_given_xy_nll"]],
                                   found[["xyz_nll","xy_nll","z_given_xy_nll"]],atol=1e-8,rtol=0)
        np.testing.assert_array_equal(actual[["hit1","hit5"]],found[["hit1","hit5"]])


def summarize(table):
    out = []
    for period, data in table.groupby("split"):
        for band, frame in (("C+D",data),("D",data[data["band"].eq(3)])):
            for candidate, reference in COMPARISONS:
                c = frame[frame.model.eq(candidate)].set_index("event_id").sort_index()
                b = frame[frame.model.eq(reference)].set_index("event_id").sort_index()
                assert c.index.equals(b.index)
                np.testing.assert_allclose(c.xy_nll,b.xy_nll,atol=1e-8,rtol=0)
                delta=(c.z_given_xy_nll-b.z_given_xy_nll).to_numpy()
                details = intervals(c["day"],delta,PERIOD[period]) if c["day"].dt.to_period("M").nunique() >= 2 else {}
                out.append({"split":period,"group":band,"n":len(c),"n_days":c.day.nunique(),"candidate":candidate,
                            "reference":reference,"cond_z_nll_candidate":c.z_given_xy_nll.mean(),
                            "cond_z_nll_reference":b.z_given_xy_nll.mean(),"delta_cond_z_nll":delta.mean(),
                            "events_gain":int((delta<-1e-8).sum()),"events_loss":int((delta>1e-8).sum()),
                            "hit1_candidate":c.hit1.sum(),"hit1_reference":b.hit1.sum(),
                            "hit5_candidate":c.hit5.sum(),"hit5_reference":b.hit5.sum(),**details})
    return pd.DataFrame(out)


def main(part, out=HERE):
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    emit = historical if part == "historical" else later
    score_rows, audit_rows = [], []
    with torch.inference_mode():
        for idx,(d,volume,coords,axes,base,sections) in enumerate(emit(),start=1):
            np.testing.assert_allclose(base.sum(axis=0), sections.sum(axis=0),atol=1e-13,rtol=0)
            no_section_z_match, audit = rake(base,sections,device)
            section_z_match, audit_rev = rake(sections,base,device)
            date = d["day"].iloc[0]
            split = d["split"].iloc[0]
            audit_rows.extend([
                {"split":split,"day":date,"direction":"base_to_sections",**audit},
                {"split":split,"day":date,"direction":"sections_to_base",**audit_rev},
            ])
            for method,p in (("baseline",base),("sections",sections),("baseline_z_matched",no_section_z_match),
                             ("sections_z_matched",section_z_match)):
                np.testing.assert_allclose(p.sum(),1.0,atol=1e-12,rtol=0)
                budget = minimum_budget(p,volume,coords)
                measures = projections(p,volume,coords,axes,hits=False)
                score_rows.append(d.assign(model=method,minimum_pct=budget,
                                           hit1=budget <= 1+1e-11,hit5=budget <= 5+1e-11,**measures))
            if idx%10 == 0:
                print("checked",idx,"dates",date,flush=True)
    table=pd.concat(score_rows,ignore_index=True)
    verify_legacy(table)
    assert table.drop_duplicates("event_id").groupby("split").size().to_dict() == (
        {"evaluation":139,"extension":10} if part=="historical" else {"later":60})
    audits=pd.DataFrame(audit_rows)
    summary=summarize(table)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out/f"{part}_event_scores.csv",index=False,encoding="utf-8-sig")
    summary.to_csv(out/f"{part}_paired.csv",index=False,encoding="utf-8-sig")
    audits.to_csv(out/f"{part}_margin_audit.csv",index=False,encoding="utf-8-sig")
    print("max numerical margins",audits[["iterations","tv_xy","tv_z","max_relative_z"]].max().to_dict())
    print(summary[["split","group","n","candidate","reference","delta_cond_z_nll","block14_lower","block14_upper"]].to_string(index=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period",choices=["historical","later"])
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    main(args.period, args.out)

