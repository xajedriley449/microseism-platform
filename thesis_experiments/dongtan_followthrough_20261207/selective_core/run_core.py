"""Fixed history-support selector for the 1% spatial core."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "dongtan_reinforcement_20261207"
sys.dont_write_bytecode = True
sys.path.insert(0, str(ARCHIVE / "budget"))
from run_budget import CACHE, FORMAL, intervals, load


def replay_history(dates):
    """Count physically in-grid events from D-60 through D-2."""
    events, _ = load()
    with np.load(CACHE / "axes.npz") as axes:
        for name, coordinate in zip(("z_m", "local_y_m", "local_x_m"), "zyx", strict=True):
            edge = axes[f"{coordinate}_edges"]
            events = events.loc[events[name].ge(edge[0]) & events[name].lt(edge[-1])]
    days = np.sort(events.loc[events["energy_j"].ge(10_000), "day"].to_numpy())
    unique_dates = pd.DatetimeIndex(dates).unique()
    asof = unique_dates - pd.Timedelta(days=2)
    low = asof - pd.Timedelta(days=58)
    n_history = np.searchsorted(days, asof, side="right") - np.searchsorted(days, low)
    return pd.DataFrame({"day":unique_dates,"asof":asof,"history_cd":n_history})


def main():
    base = pd.read_csv(ARCHIVE/"budget/event_ranks.csv",parse_dates=["day"])
    wide = base.query('model in ["recent_59","paper_triview"]').pivot(
        index=["split","day","event_id","band"], columns="model", values="minimum_pct").reset_index()
    nested = pd.read_csv(ARCHIVE/"nested/event_ranks.csv",parse_dates=["day"]).query(
        'model=="kde_core_then_triview"').rename(columns={"minimum_pct":"tiered"})
    scored = wide.merge(replay_history(wide["day"]),on="day",validate="many_to_one")
    scored = scored.merge(nested[["event_id","tiered"]],on="event_id",how="left",validate="one_to_one")
    scored["gate_triview"] = scored["history_cd"].lt(5)
    scored["fixed_kde"] = scored["recent_59"]
    scored["fixed_triview"] = scored["paper_triview"]
    scored["support_gate"] = np.where(scored["gate_triview"],scored["paper_triview"],scored["recent_59"])
    models = ["fixed_kde","fixed_triview","support_gate"]
    val = scored.loc[scored["split"].eq("validation")]
    assert len(val) == 36
    selection_results = val[models].le(1+1e-11).sum()
    selected = selection_results.sort_values(ascending=False,kind="stable").index[0]
    (HERE/"frozen_selection.json").write_text(json.dumps(
        {"threshold":5,"calibration_events":len(val),"hit1_calibration":selection_results.to_dict(),
         "selected":selected,"tie_break_order":models,
         "criterion":"maximize number of 2022 target events inside fixed 1% physical volume"},indent=2),encoding="utf-8")
    scored["support_gate_nested"] = np.where(scored["gate_triview"],scored["fixed_triview"],scored["tiered"])
    scored["selected"] = scored[selected]
    scored["selected_nested"] = {
        "support_gate":scored["support_gate_nested"],
        "fixed_kde":scored["tiered"],
        "fixed_triview":scored["fixed_triview"],
    }[selected]
    for x in ("support_gate","selected"):
        mask = scored["split"].ne("validation")
        np.testing.assert_array_equal(scored.loc[mask,x].le(1+1e-11),
                                      scored.loc[mask,f"{x}_nested"].le(1+1e-11))
    rows = []
    for split, part in scored.groupby("split"):
        for scope, group in (("C+D",part),("D",part.loc[part["band"].eq(3)])):
            for m in models+["tiered","support_gate_nested","selected","selected_nested"]:
                if split=="validation" and m in {"tiered","support_gate_nested","selected_nested"}:
                    continue
                rows.append({"split":split,"group":scope,"model":m,"events":len(group),
                             "events_with_support_lt5":int(group["gate_triview"].sum()),
                             "hit1":int(group[m].le(1+1e-11).sum()),
                             "hit5":int(group[m].le(5+1e-11).sum())})
    table=pd.DataFrame(rows)
    parts=[]
    for split, group in scored.loc[scored["split"].isin(FORMAL)].groupby("split"):
        for candidate, reference in (
            ("selected","fixed_kde"),("selected","fixed_triview"),
            ("support_gate","fixed_kde"),("support_gate","fixed_triview"),
            ("support_gate_nested","tiered"),("selected_nested","tiered"),
        ):
            for pct in (1,5):
                diff = group[candidate].le(pct+1e-11).astype(float)-group[reference].le(pct+1e-11).astype(float)
                pair = intervals(group["day"],diff.to_numpy(),FORMAL[split])
                parts.append(dict(split=split,candidate=candidate,reference=reference,percent=pct,
                                  n=len(diff),delta=diff.mean(),**pair))
    table.to_csv(HERE/"summary.csv",encoding="utf-8-sig",index=False)
    pd.DataFrame(parts).to_csv(HERE/"paired_coverage.csv",encoding="utf-8-sig",index=False)
    scored.to_csv(HERE/"case_replay.csv",encoding="utf-8-sig",index=False)
    print(selection_results.to_dict(),selected)
    print(table.query("group=='C+D'").to_string(index=False))

if __name__ == "__main__":
    main()

