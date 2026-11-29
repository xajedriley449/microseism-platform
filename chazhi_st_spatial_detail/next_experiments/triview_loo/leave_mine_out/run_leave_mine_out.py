"""Sensitivity test that jointly excludes both Zhaolou faces from fitting."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
import run_loo as core


DONORS = ("6306", "1208")
TARGETS = ("7303", "7304")
EVENT_KEY = ["date", "event_id", "ix", "iy", "iz"]
SCORE_METRICS = (*core.METRICS, "hit_1", "hit_2p5", "hit_5", "hit_10")
SPATIAL_ARMS = ("reference_3d", "stat_joint", "xy_only", "xz_only", "yz_only", "triview", core.BOUNDED)


def read_arm(path, model):
    table = pd.read_csv(path / "event_scores.csv", dtype={"event_id": str})
    result = table.loc[table.model.eq(model)].set_index(EVENT_KEY).sort_index()
    if not result.index.is_unique or result.empty:
        raise ValueError(f"{path} has missing or duplicated events for {model}")
    return result


def compare(target, reference_name, reference, candidate_name, candidate, dates):
    pd.testing.assert_index_equal(reference.index, candidate.index)
    origin, end = pd.Timestamp(min(dates)), pd.Timestamp(max(dates))
    blocks = (pd.to_datetime(candidate.index.get_level_values("date")) - origin).days.to_numpy() // 14
    width = (end - origin).days // 14 + 1
    samples = np.random.default_rng(63061208).integers(width, size=(5_000, width))
    n_events = np.bincount(blocks, minlength=width)[samples].sum(1)
    rows = []
    for metric in SCORE_METRICS:
        diff = candidate[metric].to_numpy() - reference[metric].to_numpy()
        numerator = np.bincount(blocks, weights=diff, minlength=width)[samples].sum(1)
        lo, hi = np.quantile(numerator[n_events > 0] / n_events[n_events > 0], [.025, .975])
        rows.append(dict(target=target, candidate=candidate_name, reference=reference_name,
                         metric=metric, events=len(diff), baseline=float(reference[metric].mean()),
                         value=float(candidate[metric].mean()), delta=float(diff.mean()),
                         q025=float(lo), q975=float(hi)))
    return rows


def score_and_compare(face, donors, reference, models, count, base_out, advance_weight=None):
    target = face.name
    out = base_out / target
    out.mkdir(exist_ok=True)
    core.score(face, out, reference, models, count, profile=True, advance_anchor=advance_weight)
    previous = core.HERE / "fits" / target
    scores = pd.read_csv(out / "day_scores.csv")
    prev_scores = pd.read_csv(previous / "day_scores.csv")
    support_columns = ["date", "events", "history_known_days", "history_fully_known"]
    support = scores.loc[scores.model.eq("reference_3d"), support_columns].reset_index(drop=True)
    original = prev_scores.loc[prev_scores.model.eq("reference_3d"), support_columns].reset_index(drop=True)
    pd.testing.assert_frame_equal(support, original)
    dates = support.date
    score_arms = SPATIAL_ARMS if advance_weight is None else (*SPATIAL_ARMS, core.ADVANCE_ANCHORED)
    arms = {arm: read_arm(out, arm) for arm in score_arms}
    paired = []
    candidates = ("xz_only", "triview", core.BOUNDED)
    if advance_weight is not None:
        candidates = (*candidates, core.ADVANCE_ANCHORED)
    for candidate in candidates:
        for ref in ("reference_3d", "stat_joint", "xy_only", "xz_only", "yz_only"):
            if candidate != ref:
                paired.extend(compare(target, ref, arms[ref], candidate, arms[candidate], dates))
        if candidate != core.ADVANCE_ANCHORED:
            paired.extend(compare(target, f"whole_face/{candidate}", read_arm(previous, candidate),
                                  candidate, arms[candidate], dates))
        if advance_weight is not None:
            original_same_donors = read_arm(OUT / target, candidate if candidate != core.ADVANCE_ANCHORED else "xz_only")
            paired.extend(compare(target, "original_configuration_same_donors", original_same_donors,
                                  candidate, arms[candidate], dates))
    # A descriptive stress test against the stronger, differently fitted frozen XZ models.
    frozen_xz = [
        ("anisotropic/xz_only", core.HERE / "anisotropic" / "whole_face" / target),
        ("transported/xz_only", core.HERE / "transported" / "whole_face" / target),
    ]
    for name, directory in frozen_xz:
        if (directory / "event_scores.csv").is_file():
            paired.extend(compare(target, name, read_arm(directory, "xz_only"),
                                  "triview", arms["triview"], dates))
    cutoff = face.dates[face.test_days[0]] - np.timedelta64(14, "D")
    chronological = {
        name: {
            "first_issue": str(donor.dates[donor.test_days[0]]),
            "last_issue": str(donor.dates[donor.test_days[-1]]),
            "issues_at_or_after_guard": int(np.count_nonzero(donor.dates[donor.test_days] >= cutoff)),
            "events_at_or_after_guard": sum(len(donor.labels[day]) for day in donor.test_days
                                            if donor.dates[day] >= cutoff),
        }
        for name, donor in donors.items()
    }
    target_summary = {
        "first_issue": dates.iloc[0],
        "last_issue": dates.iloc[-1],
        "issue_days": len(dates),
        "events": int(support.events.sum()),
        "threshold_j": core.THRESHOLD[target],
        "exclusive_14d_archive_guard": str(cutoff),
        "donor_support": chronological,
        "matches_preceding_whole_face_issue_support": True,
        "matches_preceding_whole_face_event_support": True,
        "scores": {name: {
            **{metric: float(arm[metric].mean()) for metric in core.METRICS},
            **{metric: int(arm[metric].sum()) for metric in SCORE_METRICS if metric.startswith("hit_")},
        } for name, arm in arms.items()},
    }
    return target_summary, paired


def archive_forward_check(summaries):
    path = core.HERE / "archive_forward" / "7303"
    fit = json.loads((path / "fit.json").read_text(encoding="utf8"))
    if tuple(fit["sources"]) != DONORS:
        raise ValueError("The historical 7303 forward fold used different donors")
    audit = summaries["7303"]
    if fit["exclusive_archive_launch_guard"] != audit["exclusive_14d_archive_guard"]:
        raise ValueError("The historical 7303 forward fold used a different archive guard")
    dates = pd.read_csv(OUT / "7303" / "day_scores.csv").date.unique()
    forward_dates = pd.read_csv(path / "day_scores.csv").date.unique()
    np.testing.assert_array_equal(dates, forward_dates)
    tri = read_arm(path, "triview")
    pd.testing.assert_index_equal(tri.index, read_arm(OUT / "7303", "triview").index)
    rows = []
    for ref in ("reference_3d", "stat_joint", "xy_only", "xz_only", "yz_only"):
        rows.extend(compare("7303", ref, read_arm(path, ref), "triview", tri, dates))
    pd.DataFrame(rows).to_csv(OUT / "archive_forward_7303_paired_14d.csv", index=False)
    if any(support["issues_at_or_after_guard"] for support in summaries["7304"]["donor_support"].values()):
        raise ValueError("The 7304 full-archive fit is no longer strictly forward")
    return {
        "7303": {
            "existing_result": "../archive_forward/7303",
            "donors": list(DONORS),
            "exclusive_archive_guard": fit["exclusive_archive_launch_guard"],
            "same_scored_days_and_events": True,
            "triview_hit_5": int(tri.hit_5.sum()),
            "xyz_comparisons": [row for row in rows if row["metric"] == "xyz_nll"],
        },
        "7304": "The joint mine holdout already meets the strict archive guard for both donors.",
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--transported", action="store_true", help="Run the optional matched-donor advance comparison")
    args = parser.parse_args()
    face_type = core.Face
    base_out = OUT
    if args.transported:
        from run_advance_anchor import choose_weight
        from run_anisotropic import ORIGINAL, EXTENSIONS
        from run_transport import SHIFTED, TransportFace

        face_type = TransportFace
        core.COMPONENTS = (*ORIGINAL, *EXTENSIONS, *SHIFTED)
        core.VIEW_WEIGHTS = np.array([.70, .10, .10, .10, 0.])
        base_out = OUT / "transported"
        base_out.mkdir(exist_ok=True)
    donors = {name: face_type(name) for name in DONORS}
    sources = core.sample_bank(donors)
    reference, models, validation = core.select_and_train(sources)
    count = core.fit_count(donors, None)
    fit = {
        "donor_faces": list(donors),
        "excluded_from_fitting": list(TARGETS),
        "source_event_counts": {name: len(bank.day) for name, bank in sources.items()},
        "reference_index": reference,
        "candidate_library": core.COMPONENTS,
        "models": models,
        "count_beta": count.tolist(),
        "donor_only_regularization_validation": validation,
        "objective_weights_xyz_xy_xz_yz_z": core.VIEW_WEIGHTS.tolist(),
    }
    advance_weight = None
    if args.transported:
        advance_weight, anchor_validation = choose_weight(sources, models, None)
        fit["donor_chosen_triview_weight"] = advance_weight
        fit["donor_anchor_validation"] = anchor_validation
    core.json_dump(base_out / "fit.json", fit)
    print(f"One frozen donor fit on {tuple(donors)}; reference {core.COMPONENTS[reference]}", flush=True)
    summaries = {}
    rows = []
    for name in TARGETS:
        summary, matched = score_and_compare(face_type(name), donors, reference, models, count,
                                             base_out, advance_weight)
        summaries[name] = summary
        rows.extend(matched)
        table = pd.DataFrame(matched)
        print(table.query("metric=='xyz_nll'").round(5).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(base_out / "paired_14d.csv", index=False)
    result = {
        "experiment": "Zhaolou mine excluded jointly from fitting and tuning",
        "history_lags_days": core.LAGS.tolist(),
        "target_grid_voxel_pitch_m": core.PITCH,
        "model_configuration": "front-transport" if args.transported else "original whole-face LOO",
        "scores": summaries,
        "xyz_comparisons": [row for row in rows if row["metric"] == "xyz_nll"],
    }
    if not args.transported:
        result["archive_forward"] = archive_forward_check(summaries)
    core.json_dump(base_out / "summary.json", result)


if __name__ == "__main__":
    main()
