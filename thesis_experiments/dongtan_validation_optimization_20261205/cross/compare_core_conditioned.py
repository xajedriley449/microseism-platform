"""Condition both maps on the same physical cells and test whether domain effects remain."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from run_fixed_cohort_transfer import MINING_ORDER, Replay, THRESHOLDS, _paired_14day_interval, _sha, _top_hits, _write, eligible_events, mass_for


def run(path):
    replay = Replay()
    selections = pd.read_csv(path / "frozen_choices.csv", dtype={"face":"string"}).query("face == '6306'")
    source_dtype={"face":"string","donors":"string","month_end":"string","release_day":"string"}
    native = pd.read_csv(path/"event_scores.csv", dtype=source_dtype, parse_dates=["day"]).query("face == '6306' and buffer_m == 250")
    narrow,wider = (replay.geometry[r]["6306"] for r in (100,250))
    subset = narrow["support"][wider["support"]]
    assert subset.sum() == narrow["support"].sum()
    donors = MINING_ORDER[:-1]
    records = []
    for threshold in THRESHOLDS:
        target = eligible_events(replay.events["6306"],threshold)
        transferred=replay.transfer("6306",donors,250,threshold)
        for family,timing in (("static","static"),("lagged_front","end0")):
            params = selections.query("threshold == @threshold and family == @family and timing == @timing")
            compare = native.query("threshold == @threshold and family == @family and timing == @timing").set_index(["event_id","policy"])
            for day,events in target.groupby("day",sort=True):
                base = replay.base("6306",250,family,timing,day)
                if base is None:
                    continue
                previous,recent,kernel=replay.state("6306",250,day)
                broad_cells=wider["support_index"][events["cell"].to_numpy()]
                common_cells=narrow["support_index"][events["cell"].to_numpy()]
                assert subset[broad_cells].all()
                for row in params.itertuples():
                    if row.policy not in ("baseline","fixed","fading"):
                        continue
                    wide,_=mass_for(base[0],transferred,kernel,previous,recent,row.alpha,row.half)
                    core_mass=wide[subset].sum()
                    common=wide[subset]/core_mass
                    original=-np.log(wide[broad_cells])
                    expected=compare.loc[[(event,row.policy) for event in events["event_id"]],"nll"].to_numpy()
                    np.testing.assert_allclose(original,expected,atol=1e-12,rtol=0)
                    conditional=-np.log(common[common_cells])
                    np.testing.assert_allclose(conditional,original+np.log(core_mass),atol=1e-12,rtol=0)
                    records.append(events[["event_id","day"]].assign(threshold=threshold,family=family,timing=timing,
                        prior_cd=previous,policy=row.policy,wide_native_nll=original,wide_conditional_nll=conditional,
                        common_mass=core_mass,wide_conditional_hit20=_top_hits(common,common_cells,.20)))
    detail=pd.concat(records,ignore_index=True)
    matching=["event_id","threshold","family","timing","policy"]
    assert not detail.duplicated(matching).any()
    events=pd.read_csv(path/"event_scores.csv",dtype=source_dtype).query("face == '6306' and buffer_m == 100")
    detail=detail.merge(events[matching+["nll","hit20"]],on=matching,validate="one_to_one").rename(columns={"nll":"narrow_nll","hit20":"narrow_hit20"})
    baseline=detail.query("policy == 'baseline'")
    metrics=["wide_native_nll","wide_conditional_nll","narrow_nll"]
    detail=detail.merge(baseline[matching[:-1]+metrics],on=matching[:-1],suffixes=("","_ref"),validate="many_to_one")
    for m in metrics:
        detail[m+"_delta"]=detail[m]-detail[m+"_ref"]
    detail["support_change_after_common_normalizing"]=detail["wide_conditional_nll_delta"]-detail["narrow_nll_delta"]
    detail["support_change_in_native_maps"]=detail["wide_native_nll_delta"]-detail["narrow_nll_delta"]
    cols=["threshold","family","timing","policy","window"]
    bins=[detail.assign(window="all"),detail.loc[detail["prior_cd"].lt(10)].assign(window="0_to_9"),
          detail.loc[detail["prior_cd"].ge(10)].assign(window="mature")]
    rows=[]
    for key, part in pd.concat(bins,ignore_index=True).groupby(cols):
        part=part.reset_index(drop=True)
        ci=_paired_14day_interval(part,part["day"].min(),part["support_change_after_common_normalizing"])
        rows.append(dict(zip(cols,key),events=len(part),wide_native_delta=part["wide_native_nll_delta"].mean(),
            wide_conditional_delta=part["wide_conditional_nll_delta"].mean(),narrow_delta=part["narrow_nll_delta"].mean(),
            difference_same_target=part["support_change_after_common_normalizing"].mean(),
            difference_low=ci[0] if ci else np.nan,difference_high=ci[1] if ci else np.nan,
            narrow_hit20=part["narrow_hit20"].sum(),wide_conditioned_hit20=part["wide_conditional_hit20"].sum()))
    pd.DataFrame(rows).to_csv(path/"core_conditioned_summary.csv",index=False)
    detail.to_csv(path/"core_conditioned_events.csv",index=False,encoding="utf-8-sig")
    _write(path/"core_conditioned_verification.json", {"wide_predictions_reconciled":len(detail),
        "same_area_cells":int(subset.sum()),"well_inside_each_support":True,
        "scope":"native 250 m and 250 m conditioned on 100 m; compare native 100 m on identical cells",
        "verified_files":{f:_sha(path/f) for f in ("core_conditioned_summary.csv","core_conditioned_events.csv","event_scores.csv","frozen_choices.csv")}})
    print(f"Replayed {len(detail)} original wide predictions on common 100 m cells",flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.results)
