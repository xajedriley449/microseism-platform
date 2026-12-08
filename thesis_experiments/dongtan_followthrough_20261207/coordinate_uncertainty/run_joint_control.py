"""Repeat fixed location-window scoring while equalizing both forecast marginals."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from run_coordinate_uncertainty import WINDOWS, early, exact_column_nll, late, window_nll


HERE = Path(__file__).resolve().parent
MARGINAL_CONTROL = HERE.parent / "dependence"
sys.path.insert(0, str(MARGINAL_CONTROL))
from run_marginal_control import COMPARISONS, PERIOD, TOL, intervals, rake


def score(cohort, device):
    scores, audits = [], []
    for day_index, (events, cells, edges, positions, fields) in enumerate(cohort, start=1):
        positions_in_cells = np.stack([
            np.searchsorted(axis, positions[:, dim], side="right") - 1
            for dim, axis in enumerate(edges)
        ], axis=-1)
        np.testing.assert_array_equal(np.stack(cells, axis=-1), positions_in_cells)
        baseline, sections = fields
        np.testing.assert_allclose(baseline.sum(axis=0), sections.sum(axis=0), atol=1e-13, rtol=0)
        baseline_matched, baseline_audit = rake(baseline, sections, device)
        sections_matched, sections_audit = rake(sections, baseline, device)
        identity = events[["day", "event_id", "split", "energy_j"]]
        details = {"day": identity.day.iloc[0], "split": identity.split.iloc[0]}
        audits.extend([
            {**details, "direction": "base_to_sections", **baseline_audit},
            {**details, "direction": "sections_to_base", **sections_audit},
        ])
        for model, mass in (
            ("baseline", baseline), ("sections", sections),
            ("baseline_z_matched", baseline_matched), ("sections_z_matched", sections_matched),
        ):
            point = exact_column_nll(mass, edges, cells)
            scores.append(identity.assign(model=model, scenario="point", nll=point))
            for scenario, radius in WINDOWS.items():
                values = window_nll(mass, edges, positions, cells, radius)
                scores.append(identity.assign(model=model, scenario=scenario, nll=values))
        if day_index % 10 == 0:
            print(f"Scored {day_index} dates through {details['day']}", flush=True)
    return pd.concat(scores, ignore_index=True), pd.DataFrame(audits)


def verify_scores(scored, stage):
    archive = "historical" if stage == "early" else "later"
    prior_points = pd.read_csv(MARGINAL_CONTROL / f"{archive}_event_scores.csv")
    prior_windows = pd.read_csv(HERE / stage / "event_scores.csv")
    identity = ["day", "event_id", "split", "scenario", "model"]
    for table in (prior_points, prior_windows):
        table["day"] = pd.to_datetime(table["day"])
    scored = scored.assign(day=scored.day.astype("datetime64[ns]"))
    point = scored.loc[scored.scenario.eq("point")].set_index(identity, verify_integrity=True).nll.sort_index()
    expected = prior_points.assign(scenario="point").set_index(identity, verify_integrity=True).z_given_xy_nll.sort_index()
    pd.testing.assert_index_equal(point.index, expected.index)
    np.testing.assert_allclose(point, expected, atol=1e-8, rtol=0)
    models = {"base": "baseline", "sections": "sections"}
    expected = (prior_windows.assign(model=prior_windows.model.map(models))
                .set_index(identity, verify_integrity=True).nll.sort_index())
    original = (scored.loc[scored.model.isin(models.values())]
                .set_index(identity, verify_integrity=True).nll.sort_index())
    pd.testing.assert_index_equal(original.index, expected.index)
    np.testing.assert_allclose(original, expected, atol=1e-8, rtol=0)
    return {"matched_point_scores_reproduced": len(point), "original_window_scores_reproduced": len(original)}


def summarize(scored):
    rows = []
    for (split, scenario), group in scored.groupby(["split", "scenario"]):
        matrix = group.pivot(index=["day", "event_id", "energy_j"], columns="model", values="nll").reset_index()
        for threshold, events in (("C+D", matrix), ("D only", matrix[matrix.energy_j.ge(100_000)])):
            for candidate, reference in COMPARISONS:
                delta = (events[candidate] - events[reference]).to_numpy()
                blocks = intervals(events.day, delta, PERIOD[split]) if events.day.nunique() > 1 else {}
                rows.append({
                    "split": split, "threshold": threshold, "scenario": scenario,
                    "candidate": candidate, "reference": reference, "events": len(events),
                    "days": events.day.nunique(), "candidate_nll": events[candidate].mean(),
                    "reference_nll": events[reference].mean(), "delta": delta.mean(),
                    "improved_events": int((delta < -1e-10).sum()),
                    "worsened_events": int((delta > 1e-10).sum()), **blocks,
                })
    return pd.DataFrame(rows)


def main(stage, out=None):
    cohort = early if stage == "early" else late
    target_sizes = {"evaluation": 139, "extension": 10} if stage == "early" else {"later": 60}
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    with torch.inference_mode(), threadpool_limits(limits=1):
        scored, audits = score(cohort(), device)
        assert scored.drop_duplicates("event_id").groupby("split").size().to_dict() == target_sizes
        verification = verify_scores(scored, stage)
        summary = summarize(scored)
    out = out if out is not None else HERE / "joint" / stage
    out.mkdir(parents=True, exist_ok=True)
    for table, filename in ((scored, "event_scores.csv"), (audits, "margin_audit.csv"), (summary, "summary.csv")):
        table.to_csv(out / filename, encoding="utf-8-sig", index=False)
    verification.update({
        "accepted_relative_marginal_tolerance": TOL,
        "observed_max_relative_marginal_errors": audits[["max_relative_xy", "max_relative_z"]].max().to_dict(),
        "events": target_sizes,
    })
    (out / "verification.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    print(summary.loc[summary.threshold.eq("C+D"), [
        "split", "scenario", "candidate", "reference", "delta", "block14_lower", "block14_upper",
    ]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=["early", "later"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    main(args.stage, args.out)
