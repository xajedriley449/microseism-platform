"""Compare chronological engineering and multi-energy donor location priors."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dongtan_followup_20261204/transfer"))
from run_transfer import (CAD_ITEMS, CAD_LABELS, CAD_REGISTRATION, CATALOGUES, DOMAIN,
                          OUTLINE_6303, OUTLINES, PROJECT, _paired_14day_interval, _read, _scope,
                          _sha, _top_hits, _write, event_cells, front_factors, historical_frames,
                          load_data, load_outlines, make_geometry, monthly_fronts, phase_groups,
                          training_input)
from four_fold_model import fit_engineering, predict_engineering_log_mass
from four_fold_replay import MINING_ORDER, feature_only


DONORS = MINING_ORDER[:-1]
THRESHOLDS = {"cd": 10_000, "d": 100_000}
BANDS = {"low_a": (100, 1_000), "b": (1_000, 10_000), "c": (10_000, 100_000),
         "cd": (10_000, np.inf), "d": (100_000, np.inf)}
FAMILIES = ("static", "lagged_front")
WEIGHTS = (0.0, 0.25, 0.50, 1.0)
SHRINKAGE = (0.25, 0.50, 0.75)
OUTPUT = Path(__file__).with_name("results")


def fit_bands(donors, geometry, cases, low_limit):
    bands = {**BANDS, "low_a": (low_limit, BANDS["low_a"][1])}
    return {band: fit_engineering([
        training_input(face, geometry, cases[face].loc[cases[face].in_map
                       & cases[face].energy_j.ge(lo) & cases[face].energy_j.lt(hi)])
        for face in donors], "ridge_loglinear") for band, (lo, hi) in bands.items()}


def log_ratios(fitted, geometry):
    target = feature_only(geometry)
    return {band: predict_engineering_log_mass(target, fit) - target["log_base"]
            for band, fit in fitted.items()}


def fit_fields(geometry, ratios, threshold, arm, shrinkage):
    log_base = geometry["log_base"]
    if arm == "direct":
        return softmax(log_base + ratios[threshold])
    low = (ratios["low_a"] + ratios["b"]) / 2
    if arm == "c_only":
        auxiliary = ratios["c"]
    elif threshold == "d":
        auxiliary = (ratios["c"] + low) / 2
    else:
        auxiliary = low
    return softmax(log_base + (1 - shrinkage) * ratios[threshold] + shrinkage * auxiliary)


def arms(threshold):
    return ("direct", "c_only", "multilevel") if threshold == "d" else ("direct", "multilevel")


def eligible_events(frame, threshold):
    return frame.loc[frame["in_map"] & frame["energy_j"].ge(THRESHOLDS[threshold])].copy()


def historical_groups(face, geometry, points, monthly):
    front = monthly.loc[monthly["face"].eq(face)].sort_values("month")
    if front.empty:
        raise ValueError(f"No CAD front chronology for {face}")
    front_days = pd.to_datetime(front["month"]).dt.to_period("M").dt.end_time.dt.normalize().to_numpy()
    limits = (points["day"] - pd.Timedelta(days=2)).to_numpy()
    front_index = np.searchsorted(front_days, limits, side="right") - 1
    for index, completed in points.groupby(front_index):
        if index < 0:
            row = front.iloc[0]
            value = row["front_low_u_m"]
            asof = "design_cut"
        else:
            row = front.iloc[index]
            value = row["front_high_u_m"]
            asof = str(pd.Timestamp(front_days[index]).date())
            assert (completed["day"] - pd.Timedelta(days=2)).ge(pd.Timestamp(asof)).all()
        yield completed, front_factors(geometry, value, value, row["lane_low_v_m"], row["lane_high_v_m"])[0], asof, value


def group_context(face, geometry, points, family, monthly, daily=None):
    if family == "static":
        yield points, None, "design_only", np.nan
    elif face == "6306":
        for subset, factors, asof, start, _ in phase_groups(face, geometry, points, monthly, daily):
            if factors.shape[0] != 1:
                raise ValueError("The archived 6306 D−2 front should be point-valued")
            yield subset, factors[0], asof, start
    else:
        yield from historical_groups(face, geometry, points, monthly)


def update_front(mass, factor):
    if factor is None:
        return mass
    updated = mass * factor
    return updated / updated.sum()


def select_weights(donors, geometry, cases, monthly, low_limit):
    """Select each model on earlier-to-later folds lying completely within its donor set."""
    evidence = []
    for index, held in enumerate(donors[1:], start=1):
        train = donors[:index]
        assert all(cases[site]["day"].max() < cases[held]["day"].min() for site in train)
        recipient = geometry[held]
        geom = np.exp(recipient["log_base"])
        ratios = log_ratios(fit_bands(train, geometry, cases, low_limit), recipient)
        for threshold in THRESHOLDS:
            points = eligible_events(cases[held], threshold)
            for family in FAMILIES:
                groups = [(event_cells(subset, recipient), front)
                          for subset, front, _, _ in group_context(held, recipient, points, family, monthly)]
                for arm in arms(threshold):
                    for strength in ((0.0,) if arm == "direct" else SHRINKAGE):
                        shape = fit_fields(recipient, ratios, threshold, arm, strength)
                        for weight in WEIGHTS:
                            mass = (1 - weight) * geom + weight * shape
                            nll = -np.concatenate([np.log(update_front(mass, front)[cells]) for cells, front in groups])
                            evidence.append({"held_face": held, "train_faces": ",".join(train), "threshold": threshold,
                                             "family": family, "arm": arm, "strength": strength, "weight": weight,
                                             "events": len(nll), "mean_nll": float(nll.mean())})
    table = pd.DataFrame(evidence)
    if table.empty:
        raise ValueError("At least two chronological donors are required to select transfer weights")
    mean = table.groupby(["threshold", "family", "arm", "strength", "weight"], as_index=False)["mean_nll"].mean()
    selection = {}
    for (threshold, family, arm), group in mean.groupby(["threshold", "family", "arm"], sort=False):
        # Define the active donor shape from positive weights even when the final pool chooses geometry alone.
        shape = group.loc[group["weight"].gt(0)].sort_values(["mean_nll", "strength", "weight"]).iloc[0]
        baseline = float(group.loc[group["weight"].eq(0), "mean_nll"].iloc[0])
        weight = float(shape["weight"]) if float(shape["mean_nll"]) < baseline - 1e-12 else 0.0
        selection[(threshold, family, arm)] = {"strength": float(shape["strength"]), "weight": weight,
                                               "geometry_nll": baseline, "best_active_nll": float(shape["mean_nll"])}
    return selection, table


def selected_fields(geometry, ratios, selection, threshold, family):
    geom = np.exp(geometry["log_base"])
    result = {"geometry": geom}
    raw = {}
    for arm in arms(threshold):
        config = selection[(threshold, family, arm)]
        strength, weight = config["strength"], config["weight"]
        raw[arm] = fit_fields(geometry, ratios, threshold, arm, strength)
        result[arm] = (1 - weight) * geom + weight * raw[arm]
    return result, raw


def export_prior(path, geometry, ratios, selection):
    x, y = geometry["edges"]
    arrays = {"x_edges": x, "y_edges": y, "geometry": np.exp(geometry["log_base"]).reshape(geometry["shape"])}
    for threshold in THRESHOLDS:
        fields, raw = selected_fields(geometry, ratios, selection, threshold, "lagged_front")
        for arm in arms(threshold):
            arrays[f"{arm}_{threshold}"] = raw[arm].reshape(geometry["shape"])
            arrays[f"{arm}_{threshold}_source_selected"] = fields[arm].reshape(geometry["shape"])
    for name, value in arrays.items():
        if name not in {"x_edges", "y_edges"}:
            assert value.shape == (len(y) - 1, len(x) - 1) and (value > 0).all()
            np.testing.assert_allclose(value.sum(), 1, rtol=0, atol=1e-12)
    np.savez_compressed(path, **arrays)


def score_receiver(site, geometry, ratios, selection, case, monthly, scope, daily=None):
    scores = []
    for threshold in THRESHOLDS:
        points = eligible_events(case, threshold)
        for family in FAMILIES:
            fields, _ = selected_fields(geometry, ratios, selection, threshold, family)
            for subset, front, asof, front_u in group_context(site, geometry, points, family, monthly, daily):
                cells = event_cells(subset, geometry)
                result = subset[["event_id", "day", "energy_j", "u_m", "v_m"]].copy()
                result = result.assign(face=site, scope=scope, threshold=threshold, family=family,
                                       front_asof=asof, front_u_m=front_u)
                for name, field in fields.items():
                    mass = update_front(field, front)
                    result[f"{name}_nll"] = -np.log(mass[cells])
                    for fraction, budget in ((0.05, 5), (0.20, 20)):
                        result[f"{name}_hit{budget}"] = _top_hits(mass, cells, fraction)
                scores.append(result)
    if not scores:
        raise ValueError(f"No target events for {site}, {scope}")
    combined = pd.concat(scores, ignore_index=True)
    assert not combined.duplicated(["face", "scope", "threshold", "family", "event_id"]).any()
    return combined


def summarize(scores):
    rows = []
    for (mode, face, scope, threshold, family), group in scores.groupby(["mode", "face", "scope", "threshold", "family"]):
        group = group.reset_index(drop=True)
        start = group["day"].min()
        contrasts = [(arm, "geometry") for arm in arms(threshold)] + [("multilevel", "direct")]
        if threshold == "d":
            contrasts.append(("multilevel", "c_only"))
        for arm, reference in contrasts:
            actual = group[f"{arm}_nll"]
            base = group[f"{reference}_nll"]
            differences = actual - base
            interval = _paired_14day_interval(group, start, differences)
            rows.append({"mode": mode, "face": face, "scope": scope, "threshold": threshold, "family": family,
                         "arm": arm, "reference": reference, "events": len(group), "event_days": group["day"].nunique(),
                         "reference_nll": base.mean(), "candidate_nll": actual.mean(), "delta": differences.mean(),
                         "ci_low": interval[0] if interval else np.nan, "ci_high": interval[1] if interval else np.nan,
                         **{f"{side}_hit{budget}": group[f"{model}_hit{budget}"].sum()
                            for side, model in (("reference", reference), ("candidate", arm)) for budget in (5, 20)}})
    return pd.DataFrame(rows)


def plot_main(path, table):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained", sharex=True)
    main = table.query("mode == 'primary' and face == '6306' and reference == 'geometry'")
    scopes = [("initial_le400", "static", "初采 / 静态"), ("initial_le400", "lagged_front", "初采 / 滞后前缘"),
              ("all", "static", "全目录 / 静态"), ("all", "lagged_front", "全目录 / 滞后前缘"),
              ("2023_2024", "static", "严格留后日期 / 静态"), ("2023_2024", "lagged_front", "严格留后日期 / 滞后前缘")]
    for axis, threshold, title in zip(axes, THRESHOLDS, ("C+D（≥10 kJ）", "D（≥100 kJ）"), strict=True):
        for index, (arm, label) in enumerate((("direct", "同阈值供体"), ("multilevel", "多能级供体"))):
            sub = main.query("threshold == @threshold and arm == @arm").set_index(["scope", "family"])
            order = sub.loc[[(scope, family) for scope, family, _ in scopes]]
            y = np.arange(len(scopes)) + index * .2
            errors = np.vstack((order.delta - order.ci_low, order.ci_high - order.delta))
            axis.errorbar(order.delta, y, xerr=np.maximum(0, errors), fmt="o", capsize=3, label=label)
        axis.set(yticks=np.arange(len(scopes)) + .1, yticklabels=[label for _, _, label in scopes], title=title,
                 xlabel="相对同条件几何基线的逐震 NLL 差")
        axis.axvline(0, color="grey", linewidth=0.8)
        axis.legend(loc="best", fontsize=9)
        axis.invert_yaxis()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def json_selection(selection):
    return {"/".join(key): value for key, value in selection.items()}


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    config = _read(DOMAIN)
    polygons = load_outlines()
    geometry = {face: make_geometry(face, polygons, config) for face in MINING_ORDER}
    cases, archive = historical_frames(geometry, polygons, _read(CAD_REGISTRATION))
    monthly = monthly_fronts(polygons)
    assert len(monthly) == 42
    inside = archive.loc[archive["in_map"]]
    assert len(archive) == 9_647 and len(inside) == 9_640
    assert int(inside["energy_j"].ge(THRESHOLDS["cd"]).sum()) == 1_068
    assert int(inside["energy_j"].ge(THRESHOLDS["d"]).sum()) == 259
    assert all(cases[face]["day"].max() < pd.Timestamp(config["calendar"][0]) for face in DONORS)
    all_selection, selection_data, fits = {}, [], {}
    specifications = {"primary": (DONORS, 100), "sub_100j": (DONORS, 0), "to_6303": (DONORS[:2], 100)}
    for mode, (donors, low_limit) in specifications.items():
        weights, evidence = select_weights(donors, geometry, cases, monthly, low_limit)
        all_selection[mode] = weights
        selection_data.append(evidence.assign(mode=mode))
        fits[mode] = fit_bands(donors, geometry, cases, low_limit)
    _write(output / "frozen_donor_fits.json", {mode: {"selection": json_selection(all_selection[mode]), "fits": fit}
                                               for mode, fit in fits.items()})
    pd.concat(selection_data, ignore_index=True).to_csv(output / "donor_chronological_validation.csv", index=False, encoding="utf-8-sig")
    export_prior(output / "prior_6306.npz", geometry["6306"], log_ratios(fits["primary"], geometry["6306"]), all_selection["primary"])

    # Read the recipient outcomes only after all donor fitting, selection and XY export.
    data = load_data()
    daily, old_d = _scope(data)
    recipient = data.events.rename(columns={"local_x_m": "u_m", "local_y_m": "v_m"}).assign(in_map=True)
    first = recipient.loc[recipient["day"].isin(daily.index[daily["in_primary_scope"]])]
    assert len(old_d) == 54 and len(eligible_events(first, "d")) == 13
    target_periods = {"all": recipient, "initial_le400": first,
                      "2020_2021": recipient.loc[recipient["day"].lt("2022-01-01")],
                      "2022": recipient.loc[recipient["day"].dt.year.eq(2022)],
                      "2023_2024": recipient.loc[recipient["day"].ge("2023-01-01")]}
    assert len(eligible_events(target_periods["2023_2024"], "cd")) == 139
    assert len(eligible_events(target_periods["2023_2024"], "d")) == 10
    score_sets = []
    for mode in ("primary", "sub_100j"):
        ratios = log_ratios(fits[mode], geometry["6306"])
        for label, rows in target_periods.items():
            score_sets.append(score_receiver("6306", geometry["6306"], ratios, all_selection[mode], rows, monthly, label, daily).assign(mode=mode))
    ratios = log_ratios(fits["to_6303"], geometry["6303"])
    score_sets.append(score_receiver("6303", geometry["6303"], ratios, all_selection["to_6303"], cases["6303"], monthly, "all").assign(mode="to_6303"))
    scores = pd.concat(score_sets, ignore_index=True)
    scores.to_csv(output / "paired_event_scores.csv", index=False, encoding="utf-8-sig")
    table = summarize(scores)
    table.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    plot_main(output / "6306多能级跨面配对.png", table)
    sources = [*CATALOGUES, CAD_ITEMS, CAD_LABELS, CAD_REGISTRATION, DOMAIN, OUTLINE_6303, OUTLINES,
               ROOT / "dongtan_followup_20261204/transfer/intake.py", ROOT / "dongtan_followup_20261204/transfer/run_transfer.py",
               PROJECT / "dongtan_prior_experiment/transfer/four_fold_model.py", Path(__file__).resolve()]
    _write(output / "protocol.json", {"thresholds_j_inclusive": THRESHOLDS, "chronological_order": MINING_ORDER,
        "shape_method": "Donor-equal ridge log-linear conditional location PMFs. On the same geometry base, shrink the log ratio for energy-specific donors toward lower-energy evidence. For C+D use equal low-A/B. For D use 1/2 C, 1/4 low-A and 1/4 B, with a C-only arm to isolate adding low energy.",
        "selection": "For 6306 choose in 6304→6305 and 6304+6305→6303, equal workface mean of per-event NLL. For 6303 use only 6304→6305. Choose strength and pool weight from active candidates, with geometry-only always available. No 6306 labels read before export. Separate low-A sensitivity includes [0, 100) J.",
        "front_availability": "Historical fronts use the most recent archived month-end no later than D−2, with design cut before first completed month. Report publication timestamp is not known. 6306 uses only documented D−2-or-earlier positions and excludes retrospective interpolation. Event-day actuals are not features.",
        "estimand": "One recorded threshold event conditional XY location in a fixed study domain, no daily occurrence or zero-event label claim. Dates previously inspected as historical cohorts. Fractional credit on probability ties at a fixed area budget.",
        "export": "Raw selected shape PMFs on fixed original 6306 grid. Source-selected convex variants exported separately. Shape uses donor-only lagged-front validation. Same front factor cancels in normalized geometry-relative correction at one known front.",
        "source_sha256": {str(path): _sha(path) for path in sources}, "receiver_sources": data.audit["sources"]})
    _write(output / "verified_outputs.json", {name.name: _sha(name) for name in output.iterdir() if name.is_file()})
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    with threadpool_limits(limits=1):
        result = run(parser.parse_args().output.resolve())
    print(result.query("mode == 'primary' and scope in ['initial_le400', '2023_2024']").to_string(index=False))
