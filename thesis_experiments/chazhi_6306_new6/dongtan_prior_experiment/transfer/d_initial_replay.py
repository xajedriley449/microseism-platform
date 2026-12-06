"""Freeze a donor-only D-event prior and replay the first 400 m of 6306 mining."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from four_fold_model import fit_engineering, predict_engineering
from four_fold_replay import (
    CAD_REGISTRATION, DOMAIN, HISTORICAL, OUTLINE_6303, OUTLINES, PROJECT,
    _read, _sha, _top_hits, _write, event_cells, feature_only, get_cases,
    load_outlines, make_geometry,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data import ENGINEERING_LAG_DAYS, load_data
from phase import CUTOFF_M, REPORT_END
from spatial import Grid, _field_axes


DONORS = ("6303", "6304", "6305")
RECEIVER = "6306"
WEIGHTS = (0.0, 0.25, 0.50, 1.0)
PRIMARY_SELECTION = "threshold_figure"
SELECTIONS = (PRIMARY_SELECTION, "verified_threshold")
D_THRESHOLD_J = 100_000
RASTER = HISTORICAL.parent / "6304_阈值图件可辨震点.csv"
RASTER_AUDIT = HISTORICAL.parent / "6304_阈值图件配准核查.json"
REPORT = HISTORICAL.parent.parent / "0兖矿集团东滩煤矿矿震防治专家研讨会汇报材料.docx"


def _normalize(mass):
    mass = np.asarray(mass, dtype=float)
    result = mass / mass.sum()
    assert np.isfinite(result).all() and (result > 0).all()
    np.testing.assert_allclose(result.sum(), 1, rtol=0, atol=1e-12)
    return result


def _pool(base, donor, weight):
    return _normalize((1 - weight) * base + weight * donor)


def _donor_fit(donor_cases, donor_geometry, train_faces):
    assert set(train_faces).issubset(DONORS) and len(set(train_faces)) == len(train_faces)
    inputs = []
    for face in train_faces:
        fields = feature_only(donor_geometry[face])
        fields["event_indices"] = event_cells(donor_cases[face], donor_geometry[face])
        inputs.append(fields)
    return fit_engineering(inputs, "ridge_loglinear")


def _choose_weight(selection, donor_geometry, raster):
    donor_cases = {face: get_cases(face, selection, raster) for face in DONORS}
    for face, cases in donor_cases.items():
        assert cases["day"].dropna().lt(REPORT_END).all()
        if cases["day"].isna().any():
            assert face == "6304" and selection == PRIMARY_SELECTION
            assert cases["source"].str.contains("image18", regex=False).all()

    folds = []
    for held in DONORS:
        folds_fit_faces = tuple(face for face in DONORS if face != held)
        fit = _donor_fit(donor_cases, donor_geometry, folds_fit_faces)
        assert {item["face_id"] for item in fit["donors"]} == set(folds_fit_faces)
        held_geometry = donor_geometry[held]
        base = np.exp(held_geometry["log_base"])
        transferred = predict_engineering(feature_only(held_geometry), fit)
        cells = event_cells(donor_cases[held], held_geometry)
        folds.append({
            "held_face": held,
            "training_faces": list(folds_fit_faces),
            "held_event_count": len(cells),
            "nll_by_candidate": {str(weight): float(-np.log(_pool(base, transferred, weight)[cells]).mean())
                                 for weight in WEIGHTS},
        })
    means = {str(weight): float(np.mean([fold["nll_by_candidate"][str(weight)] for fold in folds]))
             for weight in WEIGHTS}
    weight = min(WEIGHTS, key=lambda w: (means[str(w)], w))
    assert means[str(weight)] <= means["0.0"] + 1e-12
    fit = _donor_fit(donor_cases, donor_geometry, DONORS)
    return {
        "selected_weight": weight, "equal_face_nll_by_candidate": means, "folds": folds,
        "donor_case_counts": {face: len(cases) for face, cases in donor_cases.items()},
        "latest_dated_donor_event": {
            face: (str(cases["day"].max().date()) if cases["day"].notna().any() else None)
            for face, cases in donor_cases.items()
        },
        "full_donor_fit": fit,
    }


def _prepare_receipt(out, raster):
    outlines, domain = load_outlines(), _read(DOMAIN)
    donor_geometry = {face: make_geometry(face, outlines, domain) for face in DONORS}
    receiver_geometry = make_geometry(RECEIVER, outlines, domain)
    routes = {selection: _choose_weight(selection, donor_geometry, raster) for selection in SELECTIONS}
    base = _normalize(np.exp(receiver_geometry["log_base"]))
    arrays = {"geometry": base.reshape(receiver_geometry["shape"]),
              "x_edges": receiver_geometry["edges"][0], "y_edges": receiver_geometry["edges"][1]}
    for selection, route in routes.items():
        learned = predict_engineering(feature_only(receiver_geometry), route["full_donor_fit"])
        arrays[f"{selection}_learned"] = learned.reshape(receiver_geometry["shape"])
        arrays[f"{selection}_selected"] = _pool(base, learned, route["selected_weight"]).reshape(
            receiver_geometry["shape"])
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / "frozen_6306_static_fields.npz"
    np.savez_compressed(frozen, **arrays)
    hashes = [DOMAIN, OUTLINE_6303, OUTLINES, CAD_REGISTRATION, HISTORICAL, raster, RASTER_AUDIT,
              REPORT, Path(__file__), Path(__file__).with_name("four_fold_replay.py"),
              Path(__file__).with_name("four_fold_model.py"),
              Path(__file__).with_name("donor_only_transfer.py")]
    receipt = {
        "primary_selection": PRIMARY_SELECTION,
        "primary_weight": routes[PRIMARY_SELECTION]["selected_weight"],
        "routes": routes, "candidates": list(WEIGHTS), "receiver_excluded": RECEIVER,
        "method": "Equal-face leave-one-donor-out location NLL. Fit two donor faces per fold. "
                  "Choose the minimum mean NLL, breaking exact ties toward the lower weight. "
                  "Refit the learned location distribution on all three donors only, then "
                  "apply the frozen convex weight to the receiving face.",
        "threshold": "6306 canonical D is energy_j >= 100000. Earlier exact donor lists "
                     "use the archived strict >100000 convention. The primary 6304 report-plot "
                     "route has 36 approximate anonymous high-energy points. The sensitivity "
                     "route uses the one 6304 event with individually verified energy.",
        "report_cutoff_assumption": str(REPORT_END.date()),
        "publication_availability_limit": "The end of the report's archive month is used as a "
                                          "conservative nominal cutoff. A delivery timestamp is "
                                          "unavailable, including for 6304 raster points.",
        "receiver_catalog_read_at_fit": False,
        "frozen_6306_static_fields_sha256": _sha(frozen),
        "input_sha256": {str(path): _sha(path) for path in hashes},
    }
    _write(out / "selection.json", receipt)
    return receipt, receiver_geometry, arrays


def _scope(data):
    days = data.days.copy()
    lag = pd.Timedelta(days=ENGINEERING_LAG_DAYS)
    days["information_day_limit"] = days.index - lag
    eligible = days["information_day_limit"].ge(REPORT_END) & days["cumulative_m_d2"].between(0, CUTOFF_M)
    known = days.loc[eligible]
    assert known["production_asof_day"].eq(known["information_day_limit"]).all()
    assert known["position_asof_day"].dropna().le(known["information_day_limit"]).all()
    days["in_primary_scope"] = eligible
    days["documented_position_available"] = (
        days["position_quality_d2"].eq("reported_valid") & days["face_u_m_d2"].notna()
    )
    days["in_archive_same_day_scope"] = (
        (days.index > REPORT_END) & days["advance_valid"].eq(1) & days["chainage_valid"].eq(1)
        & days["monitor_reported_normal"].eq(True) & days["cumulative_m"].between(0, CUTOFF_M)
        & days["advance_m"].ge(0)
    ).fillna(False)
    labels = data.events.loc[data.events["energy_j"].ge(D_THRESHOLD_J),
                             ["event_id", "source_row", "day", "local_x_m", "local_y_m", "z_m", "energy_j"]]
    labels = labels.rename(columns={"local_x_m": "u_m", "local_y_m": "v_m"})
    return days, labels


def _replay_dates(days, labels, geometry, fields, domain):
    pub = Grid.from_domain(domain)
    np.testing.assert_array_equal(pub.axes[1], geometry["edges"][1])
    np.testing.assert_array_equal(pub.axes[2], geometry["edges"][0])
    scored = []
    dates = days.loc[days["in_primary_scope"]]
    labels_by_date = {day: rows for day, rows in labels.groupby("day")}
    for target_day, row in dates.iterrows():
        # Build every eligible day's map by the same rule, including days without target events.
        axes = _field_axes(pub, row, geometry["edges"][0][0], historical_weight=0)
        front_factor = np.outer(axes[1], axes[2]) if row["documented_position_available"] else None
        basic = {"geometry": fields["geometry"]}
        for route in SELECTIONS:
            basic[f"{route}_selected"] = fields[f"{route}_selected"]
            basic[f"{route}_learned"] = fields[f"{route}_learned"]
        daily = {"static": basic}
        if front_factor is not None:
            daily["lagged_front"] = {name: _normalize(value * front_factor) for name, value in basic.items()}
        points = labels_by_date.get(target_day)
        if points is None:
            continue
        bins = event_cells(points, geometry)
        for family, maps in daily.items():
            score = points.copy()
            score["comparison_family"] = family
            score["production_asof_day"] = row["production_asof_day"]
            score["position_asof_day"] = row["position_asof_day"]
            score["cumulative_m_d2"] = row["cumulative_m_d2"]
            score["front_u_m_d2"] = row["face_u_m_d2"]
            for name, mass in maps.items():
                flat = mass.ravel()
                score[f"{name}_nll"] = -np.log(flat[bins])
                score[f"{name}_top20_credit"] = _top_hits(flat, bins, 0.2)
            scored.append(score)
    result = pd.concat(scored, ignore_index=True)
    assert not result.duplicated(["event_id", "comparison_family"]).any()
    return result


def _paired_14day_interval(rows, anchored, differences):
    block = (rows["day"] - anchored).dt.days // 14
    grouped = pd.Series(differences).groupby(block).agg(["sum", "size"]).to_numpy()
    if len(grouped) < 3:
        return None
    rng = np.random.default_rng(6306)
    sampled = grouped[rng.integers(0, len(grouped), size=(4000, len(grouped)))].sum(axis=1)
    return np.quantile(sampled[:, 0] / sampled[:, 1], (0.025, 0.975)).tolist()


def _comparisons(scores, days, receipt):
    comparisons = []
    scope_start = days.index[days["in_primary_scope"]].min()
    for family, group in scores.groupby("comparison_family", sort=False):
        for selection, route in receipt["routes"].items():
            for arm, weight in (("selected", route["selected_weight"]), ("full_weight_diagnostic", 1.0)):
                prefix = f"{selection}_{'selected' if arm == 'selected' else 'learned'}"
                nll = group[f"{prefix}_nll"]
                hits = group[f"{prefix}_top20_credit"]
                delta = nll - group["geometry_nll"]
                comparisons.append({
                    "selection": selection, "comparison_family": family, "arm": arm, "weight": weight,
                    "events": len(group), "event_days": group["day"].nunique(),
                    "baseline_mean_nll": float(group["geometry_nll"].mean()),
                    "candidate_mean_nll": float(nll.mean()), "delta_nll": float(delta.mean()),
                    "paired_delta_nll_14day_95_interval": _paired_14day_interval(group, scope_start, delta),
                    "baseline_top20_hits": float(group["geometry_top20_credit"].sum()),
                    "candidate_top20_hits": float(hits.sum()),
                })
    return comparisons


def _plot(out, geometry, fields, scores, weight):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    reference = fields["geometry"]
    transfer = fields[f"{PRIMARY_SELECTION}_selected"]
    limits = LogNorm(min(reference.min(), transfer.min()), max(reference.max(), transfer.max()))
    faces = [("本面工程几何", reference), (f"本面几何与跨面先验（权重 {weight:.2f}）", transfer)]
    fig, grid = plt.subplots(2, 1, figsize=(9.0, 7.8), layout="constrained")
    targets = scores.loc[scores["comparison_family"].eq("static")]
    for ax, (name, mass) in zip(grid, faces, strict=True):
        mesh = ax.pcolormesh(*geometry["edges"], mass, cmap="cividis", norm=limits)
        ax.plot(*geometry["outline"].T, linewidth=1.1, color="white")
        ax.scatter(targets["u_m"], targets["v_m"], s=30, facecolor="none",
                   edgecolor="#FE676C", linewidth=1.1, label="留出 D 级震点")
        ax.set_title(name, loc="left")
        ax.set_aspect("equal")
        ax.set_xlabel("CAD 局部 U（m）")
        ax.set_ylabel("CAD 局部 V（m）")
    grid[0].legend(loc="upper right", fontsize=9)
    fig.colorbar(mesh, ax=grid, label="条件落点概率／5 m 平面网格", shrink=0.78)
    fig.suptitle(f"6306 初采位置回放｜留出 {len(targets)} 起 D 级事件", weight="bold")
    fig.savefig(out / "6306初采D级位置回放.png", dpi=170, facecolor="white")
    plt.close(fig)


def run(out, raster):
    receipt, geometry, fields = _prepare_receipt(out, raster)
    # Read the 6306 outcomes only after the donor fits, weight selection and fields are frozen.
    data = load_data()
    days, labels = _scope(data)
    scores = _replay_dates(days, labels, geometry, fields, data.domain)
    day_keys = days.loc[days["in_primary_scope"] | days["in_archive_same_day_scope"], [
        "information_day_limit", "production_asof_day", "position_asof_day",
        "cumulative_m_d2", "face_u_m_d2", "in_primary_scope",
        "in_archive_same_day_scope", "documented_position_available", "monitor_reported_normal",
    ]].copy()
    day_keys["observed_d_count"] = labels.groupby("day").size().reindex(day_keys.index, fill_value=0)
    comparisons = _comparisons(scores, days, receipt)
    pd.DataFrame(comparisons).to_csv(out / "comparison_summary.csv", index=False, encoding="utf-8-sig")
    day_keys.astype(object).where(day_keys.notna(), "").to_csv(out / "daily_scope.csv", encoding="utf-8-sig")
    scores.to_csv(out / "paired_events.csv", index=False, encoding="utf-8-sig")
    _plot(out, geometry, fields, scores, receipt["primary_weight"])
    target_days = days.index[days["in_primary_scope"]]
    old_days = days.index[days["in_archive_same_day_scope"]]
    old_cases, new_cases = (labels.loc[labels["day"].isin(cases)] for cases in (old_days, target_days))
    summary = {
        "primary_selection": receipt["primary_selection"], "primary_weight": receipt["primary_weight"],
        "primary_days": len(target_days),
        "first_issue_target_day": str(target_days.min().date()), "last_issue_target_day": str(target_days.max().date()),
        "primary_events": len(new_cases),
        "old_archive_same_day_filter_days": len(old_days), "old_archive_same_day_filter_events": len(old_cases),
        "old_and_new_event_overlap": len(set(old_cases["event_id"]) & set(new_cases["event_id"])),
        "days_with_lagged_front": int(days.loc[target_days, "documented_position_available"].sum()),
        "primary_scope": "Same canonical 6306 fixed XYZ inclusion bounds limiting the D-event "
                         "catalog to energy >=100000 J. Score 5 m XY conditional location. "
                         "At D, require D−2 >= report cutoff and a reported D−2 cumulative advance "
                         "in [0,400] m. The monitoring indicator is disclosed and not an input.",
        "lagged_front_method": "Compare normalized geometry and donor-blended mass after applying "
                               "the same D−2 front/lane multiplier from the archived spatial model. "
                               "This diagnostic involves no refit on 6306.",
        "uncertainty": "Percentile resampling interval of paired per-event NLL differences across "
                       "observed event-bearing 14-calendar-day blocks. Few events, selected reports "
                       "and the shared retrospective CAD limit inference.",
        "limitations": [
            "Static CAD includes a retrospective archive outline. Date-stamped premining versions and "
            "actual release timestamps were unavailable.",
            "Report threshold plot supplies anonymous approximate 6304 locations, with no exact dates, Z "
            "or energies for those symbols. Verified-threshold sensitivity has one 6304 event.",
            "This replay estimates conditional position performance. It does not estimate occurrence rates "
            "or verify independent monitoring completeness."
        ],
        "comparisons": comparisons,
        "selection_sha256": _sha(out / "selection.json"),
        "source_audit": data.audit["sources"],
    }
    _write(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=PROJECT / "results/dongtan_d_mark_transfer_v1/cold_start")
    parser.add_argument("--raster", type=Path, default=RASTER)
    args = parser.parse_args()
    run(args.out, args.raster)
