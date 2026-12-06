"""Check the comparisons and writing-readiness anchors in the closeout report."""

import json
from pathlib import Path
import re
from hashlib import sha256

import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent


def table(name):
    return pd.read_csv(HERE/name)


def record(name):
    return json.loads((HERE/name).read_text(encoding="utf-8"))


def main():
    report=HERE/"收尾复核与论文写作判断.md"
    links=re.findall(r"\]\(([^)]+)\)",report.read_text(encoding="utf-8"))
    assert all((HERE/link).is_file() or link=="总核验.json" for link in links)
    energy=table("energy/results/threshold_and_weight_summary.csv")
    energy=energy.query("contrast == 'optimized_3views_vs_KDE' and weighting == 'equal'").set_index("threshold_j")
    assert energy["events"].to_dict()=={10000:139,30000:64,50000:33,100000:10}
    assert (energy.loc[[10000,30000,50000],"block14_hi"]<0).all()
    assert energy.loc[100000,"block14_lo"]<0<energy.loc[100000,"block14_hi"]
    assert tuple(energy.loc[10000,["ref_hit1","ref_hit5","new_hit1","new_hit5"]])==(47,126,99,129)

    catalogue=pd.read_csv(HERE/"catalogue/results/event_scores.csv",parse_dates=["day","front_asof","max_catalogue_day"])
    assert not catalogue.duplicated(["event_id","lag","layout","recipe"]).any()
    assert catalogue.groupby(["lag","layout","recipe"])["event_id"].nunique().eq(149).all()
    np.testing.assert_array_equal((catalogue["day"]-catalogue["front_asof"]).dt.days,2)
    np.testing.assert_array_equal((catalogue["day"]-catalogue["max_catalogue_day"]).dt.days,catalogue["lag"])
    assert record("catalogue/results/audit.json")["exact_D2_incumbent_reproduced"]

    alerts=record("alerts/results/audit.json")
    assert (alerts["atomic_corruption_checked_days"],alerts["pre2023_restart_days_for_fit"],alerts["official_choice"])==(841,0,"production_update")
    transfer=record("transfer/results/audit.json")
    assert transfer["same_6306_event_set_each_omission"] and transfer["old_all_donors_exactly_reproduced"]
    manuscript=record("manuscript/证据核验.json")
    assert manuscript["numerical_anchors_match"] and len(manuscript["chapter_titles"])==6
    original=HERE.parent/manuscript["manuscript"]
    assert sha256(original.read_bytes()).hexdigest()==manuscript["manuscript_sha256"]
    testcase=(HERE/"核心单元测试.log").read_text(encoding="utf-8-sig")
    assert re.search(r"Ran 22 tests.*?\n\s*OK",testcase,re.S)
    final={"matched_catalogue_latency_scores":len(catalogue),"main_events":139,"extension_events":10,
        "hindcast_restart_cutoff_checks":841,"matched_donor_omission_scores":transfer["target_event_scores"],
        "verified_manuscript_and_input_items":sum(manuscript["files_sha256_verified"].values())+manuscript["later_sources_verified"],
        "passed_existing_unit_tests":22,"read_only_six_chapter_manuscript":True,
        "report_links":len(links),"report_sha256":sha256(report.read_bytes()).hexdigest(),
        "conclusion":"freeze main experiments and begin the six-chapter manuscript"}
    (HERE/"总核验.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(final,ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
