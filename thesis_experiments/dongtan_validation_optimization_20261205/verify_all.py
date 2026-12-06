"""Independently check the scope and numeric anchors in the optimization review."""

from hashlib import sha256
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent


def table(path):
    return pd.read_csv(HERE/path)


def record(path):
    return json.loads((HERE/path).read_text(encoding="utf-8"))


def main():
    doc=HERE/"实验优化与全面复查.md"
    links=re.findall(r"\]\(([^)]+)\)",doc.read_text(encoding="utf-8"))
    assert all((HERE/x).is_file() or x=="总核验.json" for x in links)
    changed=table("domain/results/flag_discrepancies.csv")
    assert changed.groupby("phase").size().to_dict()["validation"]==7
    selected=record("history/exact_grid_selection/locked.json")
    assert (selected["n_validation_events"],selected["n_validation_events_under_5"],selected["scale"])==(36,6,1)
    support=table("history/exact_grid_selection/event_scores.csv")
    assert support.groupby("split")["event_id"].nunique().to_dict()=={"evaluation":139,"extension":10,"validation":36}
    correct=support["history_cd"].le(1)
    np.testing.assert_allclose(support["revised_nll"],np.where(correct,support["multi_nll"],support["high_nll"]),atol=1e-11,rtol=0)
    late=table("history/external_policy_scores.csv")
    assert late.groupby("policy")["event_id"].nunique().eq(60).all()
    late_arm=late.query("policy == 'exact_2022_threshold'")
    assert late_arm["day"].nunique()==44 and tuple(late_arm[["hit1","hit5"]].sum())==(28,53)
    np.testing.assert_allclose(late_arm["delta"].mean(),-0.070928,atol=1e-6,rtol=0)

    risk=record("risk/results_exact/protocol_and_checks.json")
    assert risk["target_count_mismatch_days_after_xyz_edges"]==0
    assert risk["future_outcome_corruption_tests"]==841
    assert record("risk/sparse_guard/audit.json")["selected"]=="production_update"
    cross=table("cross/results/core_conditioned_summary.csv")
    early=cross.query("threshold == 'cd' and family == 'lagged_front' and timing == 'end0' and window == '0_to_9'")
    assert early["events"].eq(9).all()
    assert early["wide_conditioned_hit20"].notna().all()
    assert np.any(np.isclose(early["wide_conditional_delta"],-0.0533,atol=5e-5))
    front=table("front/results/event_scores.csv")
    assert front.groupby(["method","recipe"])["event_id"].nunique().eq(149).all()
    present=front["report_asof"].notna()
    dates=pd.to_datetime(front.loc[present,"report_asof"])
    days=pd.to_datetime(front.loc[present,"day"])
    assert (dates<=days-pd.Timedelta(days=2)).all()
    assert record("front/results/audit.json")["original_D2_scores_reproduced"]
    value={"resolved_report_links":len(links),"2022_CD_grid_cases":36,"2022_CD_cases_with_under_5_causal_history":6,
           "independent_recorded_events":60,"independent_observed_event_days":44,"independent_policy_event_pairs":len(late),
           "regional_forecast_corruption_checks":841,"slow_report_matched_scores":len(front),"matched_crossface_early_CD_cases":9,
           "review_sha256":sha256(doc.read_bytes()).hexdigest()}
    (HERE/"总核验.json").write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
