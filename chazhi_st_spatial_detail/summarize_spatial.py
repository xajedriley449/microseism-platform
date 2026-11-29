"""Verify the fixed-threshold holdouts and summarize skill and advance records."""

import json
import numpy as np
import pandas as pd

from run_spatial import ROOT
from fixed_protocol import THRESHOLD_J, engineering_inputs, primary_event_mask, threshold_for
from faces import load_all


IDENTITY = ["site", "test_days", "positive_days", "events"]
SUMMARY = ["site", "threshold_j", "model", "test_days", "positive_days", "events", "hit_5", "mass_nll",
           "area_for_80pct_events_pct", "expected_events", "low_event_support"]
FIXED_ROOT = ROOT / "fixed"
FAMILIES = ("analog", "nn", "anchored")


def table(directory, name):
    return pd.read_csv(directory / f"{name}.csv", dtype={"site": str})


def matched_scores(site):
    paths = {family: FIXED_ROOT / family / site.name for family in FAMILIES}
    tables = [table(paths[family], "summary") for family in FAMILIES]
    base = tables[0].query("model == 'gaussian'").set_index("site")
    cutoff = threshold_for(site)
    count = int(np.count_nonzero(site.eligible[site.event_day] & primary_event_mask(site)))
    for data in tables:
        if (not data.site.eq(site.name).all() or not data.threshold_j.eq(cutoff).all()
                or not data.events.eq(count).all() or not data.test_days.eq(sum(site.eligible)).all()):
            raise AssertionError(f"Incorrect target threshold or population for {site.name}")
    for data in tables[1:]:
        local_base = data.query("model == 'gaussian'").set_index("site").reindex(base.index)
        for key in IDENTITY[1:] + ["hit_5", "mass_nll", "expected_events"]:
            if not np.allclose(base[key], local_base[key], rtol=1e-7):
                raise AssertionError(f"Unmatched {site.name} Gaussian rows for {key}")
    donor_thresholds = {name: value for name, value in THRESHOLD_J.items() if name != site.name}
    manifests = (("analog", "frozen_source.json", "source_thresholds_j"),
                 ("nn", "fold.json", "source_thresholds_j"), ("anchored", "selection.json", "donor_thresholds_j"))
    for family, filename, key in manifests:
        packet = json.loads((paths[family] / filename).read_text(encoding="utf8"))
        if packet[key] != donor_thresholds:
            raise AssertionError(f"Incorrect donor threshold for {family} on {site.name}")
    merged = pd.concat([tables[0], *(data.query("model != 'gaussian'") for data in tables[1:])])
    unique = merged[SUMMARY].copy()
    unique["hit_5_pct"] = 100 * unique.hit_5 / unique.events
    audit = {"site": site.name, "heldout_threshold_j": cutoff, "scored_events": count,
             "target_days": int(sum(site.eligible)), "source_thresholds_j": donor_thresholds,
             "inference_fields": sorted(vars(engineering_inputs(site)))}
    return unique, audit


def advance_status(sites):
    states = []
    for site in sites.values():
        daily = table(FIXED_ROOT / "nn" / site.name, "daily_scores").query("model == 'gaussian'")
        keys = pd.DataFrame({"site": site.name, "date": site.dates, "lagged_seven_day_advance_m": site.advance[:, 2]})
        values = daily[daily.site == site.name].merge(keys, on=["site", "date"], validate="one_to_one")
        advance = values.lagged_seven_day_advance_m
        values["advance_state"] = np.select([advance.eq(0), advance.gt(0)], ["zero", "positive"], default="unknown")
        rows = values.groupby("advance_state").agg(days=("date", "size"), observed_events=("events", "sum"),
                                                   observed_event_days=("events", lambda value: value.gt(0).sum()),
                                                   predicted_events=("expected_count", "sum"))
        rows["site"] = site.name
        rows["threshold_j"] = threshold_for(site)
        states.append(rows.reset_index())
    return pd.concat(states)


if __name__ == "__main__":
    all_sites = load_all()
    scores, audits = zip(*(matched_scores(site) for site in all_sites.values()), strict=True)
    pd.concat(scores).to_csv(FIXED_ROOT / "matched_scorecard.csv", index=False)
    advance_status(all_sites).to_csv(FIXED_ROOT / "advance_state_audit.csv", index=False)
    (FIXED_ROOT / "protocol_audit.json").write_text(json.dumps(audits, ensure_ascii=False, indent=2), encoding="utf8")
