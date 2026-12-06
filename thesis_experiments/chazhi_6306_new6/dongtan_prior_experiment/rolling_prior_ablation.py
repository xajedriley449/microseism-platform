"""Add the frozen other-face location prior to the archived 6306 rolling replay."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from data import REPO, load_data
from sector_prior import _paired_interval
from spatial import COORDINATES, Grid, _field_axes

sys.path.append(str(Path(__file__).resolve().parent / "transfer"))
from four_fold_replay import _read, _sha, _write, load_outlines, make_geometry


ARCHIVE = REPO / "results/dongtan_engineering_prior_v3"
TRANSFER = REPO / "results/dongtan_four_face_transfer_v1"
SCOPES = ("100000_all_energy_history", "10000_all_energy_history")
SELECTIONS = ("threshold_figure", "verified_threshold")


def donor_ratio(selection, grid, geometry, receipt):
    fold = next(row for row in receipt["fits"]
                if row["selection"] == selection and row["held_out_face"] == "6306")
    assert fold["train_faces"] == ["6303", "6304", "6305"]
    source = TRANSFER / f"{selection}_frozen_predictions.npz"
    with np.load(source) as frozen:
        np.testing.assert_array_equal(frozen["6306_x_edges"], grid.axes[2])
        np.testing.assert_array_equal(frozen["6306_y_edges"], grid.axes[1])
        donor_mass = frozen["6306"]
    reference_mass = np.exp(geometry["log_base"].reshape(geometry["shape"]))
    np.testing.assert_allclose([donor_mass.sum(), reference_mass.sum()], 1, atol=1e-12)
    assert (donor_mass > 0).all() and (reference_mass > 0).all()
    return donor_mass / reference_mass, source


def score_scope(data, grid, baseline, scope, cut, mix, selection, ratio):
    score_rows = baseline.loc[baseline["scope"] == scope]
    per_event = score_rows.pivot(index=["event_id", "day", "split"], columns="model",
                                 values="mass_at_event").reset_index()
    per_event.columns.name = None
    targets = data.events.set_index("event_id")[COORDINATES]
    per_event = per_event.join(targets, on="event_id")
    assert per_event[COORDINATES].notna().all().all()
    per_event["adjusted_engineering_mass"] = np.nan
    for day, group in per_event.groupby("day", sort=True):
        z, y, x, _ = _field_axes(grid, data.days.loc[day], cut, historical_weight=0)
        iz, iy, ix = grid.indices(group[COORDINATES].to_numpy(float))
        generic_xy = np.outer(y, x)
        adjusted_xy = generic_xy * ratio
        adjusted_xy /= adjusted_xy.sum()
        np.testing.assert_allclose(generic_xy[iy, ix] * z[iz],
                                   group["engineering_generic"], rtol=2e-7, atol=1e-13)
        per_event.loc[group.index, "adjusted_engineering_mass"] = adjusted_xy[iy, ix] * z[iz]

    history = (1 - mix) * per_event["history_only"]
    base = history + mix * per_event["engineering_generic"]
    with_donors = history + mix * per_event["adjusted_engineering_mass"]
    np.testing.assert_allclose(base, per_event["history_plus_generic"], rtol=3e-7, atol=1e-13)
    return per_event.assign(
        scope=scope, donor_selection=selection, engineering_weight=mix,
        donor_adjusted_mixture_mass=with_donors, history_only_nll=-np.log(per_event["history_only"]),
        baseline_nll=-np.log(per_event["history_plus_generic"]),
        donor_adjusted_nll=-np.log(with_donors),
        delta_nll=np.log(per_event["history_plus_generic"]) - np.log(with_donors),
    )


def run(output):
    data = load_data()
    archive_receipt = _read(ARCHIVE / "run_receipt.json")
    assert archive_receipt["input_audit"]["sources"] == data.audit["sources"]
    archive_paths = [ARCHIVE / name for name in ("spatial_protocol.json", "spatial_event_scores.csv")]
    assert all(_sha(path) == archive_receipt["result_files"][path.name] for path in archive_paths)
    protocol = _read(archive_paths[0])
    baseline = pd.read_csv(archive_paths[1], parse_dates=["day"])

    fit_path = TRANSFER / "四折训练记录.json"
    fit_receipt = _read(fit_path)
    assert all(_sha(Path(path)) == digest for path, digest in fit_receipt["sha256"].items())
    grid = Grid.from_domain(data.domain)
    geometry = make_geometry("6306", load_outlines(), data.domain)
    predictions, prior_files = [], []
    for selection in SELECTIONS:
        ratio, source = donor_ratio(selection, grid, geometry, fit_receipt)
        prior_files.append(source)
        for scope in SCOPES:
            mix = protocol["scopes"][scope]["engineering_mixture_weight_same_for_both_prior_variants"]
            predictions.append(score_scope(data, grid, baseline, scope, protocol["cut_anchor_u_m"],
                                           mix, selection, ratio))

    scores = pd.concat(predictions, ignore_index=True)
    summaries = []
    for tags, rows in scores.groupby(["scope", "donor_selection", "split"], sort=False):
        scope, selection, split = tags
        summaries.append({
            "scope": scope, "donor_selection": selection, "split": split,
            "events": len(rows), "event_days": rows["day"].nunique(),
            "history_only_nll": rows["history_only_nll"].mean(),
            "history_plus_own_geometry_nll": rows["baseline_nll"].mean(),
            "history_plus_donor_adjusted_geometry_nll": rows["donor_adjusted_nll"].mean(),
            "donor_increment_nll": rows["delta_nll"].mean(),
            "paired_14day_block_95_interval": _paired_interval(rows["day"], rows["delta_nll"]),
        })

    output.mkdir(parents=True, exist_ok=False)
    scores.to_csv(output / "逐震配对评分.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summaries).to_csv(output / "滚动先验消融汇总.csv", index=False, encoding="utf-8-sig")
    _write(output / "实验记录.json", {
        "formula": "Mix the archived history mass with daily generic engineering mass after "
                   "multiplication by the fixed donor-to-static-geometry XY ratio and XY renormalization.",
        "timing": "Original 6306 lagged inputs and 2022-selected baseline weights. "
                  "No new tuning. Previously reviewed evaluation dates, retrospective diagnostic.",
        "scope": "Conditional XYZ location given a catalogued target event. Donor labels are horizontal. "
                 "The height model, daily count and history are shared by the paired comparisons. "
                 "The 10 kJ target is an exploratory cross-threshold check.",
        "sha256": {str(path): _sha(path) for path in [*archive_paths, fit_path, *prior_files, Path(__file__)]},
        "summaries": summaries,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "results/dongtan_rolling_prior_ablation_v1")
    run(parser.parse_args().out)
