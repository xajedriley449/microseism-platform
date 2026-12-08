"""Fit chronologically transferred location priors on common physical XY supports."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import shapely
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dongtan_deep_experiments_20261205/transfer"))
from run_rolling_transfer import (
    CAD_REGISTRATION, DOMAIN, MINING_ORDER, THRESHOLDS, _paired_14day_interval,
    _read, _sha, _scope, _top_hits, _write, eligible_events, event_cells,
    feature_only, fit_engineering, group_context, historical_frames, load_data,
    load_outlines, make_geometry, monthly_fronts, predict_engineering_log_mass, training_input,
)
from run_transfer import (CAD_ITEMS, CAD_LABELS, CATALOGUES, DESIGN_6307, OUTLINE_6303, OUTLINES, REGISTERED_DRAWING,
                          front_factors, register_plan, receiver_grid)


BUFFER_METRES = (100, 250)
ALPHAS = (0.0, 0.25, 0.50, 1.0)
HALFLIVES = (5, 20, 60)
FAMILIES = ("static", "lagged_front")
POLICIES = ("baseline", "fixed", "fading")
RECIPIENTS = MINING_ORDER[1:]
GRID = tuple((policy, alpha, half) for policy in POLICIES
             for alpha in ((0.0,) if policy == "baseline" else ALPHAS)
             for half in (HALFLIVES if policy == "fading" else (0,))
             if alpha or half in (0, HALFLIVES[0]))


def restrict(geometry, polygon, radius):
    """Restrict all forecast and observed cells to the same face-relative domain."""
    x, y = ((axis[:-1] + axis[1:]) / 2 for axis in geometry["edges"])
    centers = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    support = shapely.distance(polygon, shapely.points(centers)) <= radius
    if not support.any():
        raise ValueError(f"{geometry['face_id']} has no grid cells within the {radius} m support")
    log_base = np.where(support, geometry["log_base"], -np.inf)
    log_base -= logsumexp(log_base)
    return {**geometry, "support": support, "log_base": log_base,
            "support_index": np.cumsum(support) - 1}


def mapped_events(events, geometry):
    x, y = geometry["edges"]
    valid = events["u_m"].between(x[0], x[-1]) & events["v_m"].between(y[0], y[-1])
    rows = events.loc[valid].copy()
    cells = event_cells(rows, geometry)
    rows["cell"] = cells
    rows["in_map"] = geometry["support"][cells]
    return rows


def inputs():
    polygons = load_outlines()
    config = _read(DOMAIN)
    # Use the actual 5 m local lattice, expanding 6306 bounds symmetrically to match the three donor maps.
    xlow, ylow, xhigh, yhigh = polygons["6306"].bounds
    step = config["xy_cell_m"]
    config = {**config, "x_min_m": step * np.floor((xlow - 300) / step),
              "x_max_m": step * np.ceil((xhigh + 300) / step),
              "y_min_m": step * np.floor((ylow - 300) / step),
              "y_max_m": step * np.ceil((yhigh + 300) / step)}
    geometry = {face: make_geometry(face, polygons, config) for face in MINING_ORDER}
    reg = _read(CAD_REGISTRATION)
    cases, pool = historical_frames(geometry, polygons, reg)
    assert len(pool) == 9647
    old = load_data()
    daily, _ = _scope(old)
    imported = pd.read_csv(old.audit["sources"]["events"]["path"])
    assert not imported["event_id"].duplicated().any()
    day = pd.to_datetime(imported["timestamp"], utc=True).dt.tz_convert(config["timezone"]).dt.tz_localize(None).dt.normalize()
    cases["6306"] = imported.rename(columns={"local_x_m": "u_m", "local_y_m": "v_m"}).assign(day=day)
    cases["6306"] = cases["6306"].loc[day.between(*config["calendar"])]
    return geometry, cases, polygons, reg, daily, monthly_fronts(polygons), old.audit["sources"]


def fit_offset(donors, threshold, geometry, events):
    return fit_engineering([training_input(face, geometry, eligible_events(events[face], threshold))
                            for face in donors], "ridge_loglinear")


def ratio(geometry, fit):
    active = geometry["support"]
    return predict_engineering_log_mass(feature_only(geometry), fit)[active] - geometry["log_base"][active]


def local_history(day, hist_day, hist_cells, geom):
    delta = (np.datetime64(day, "D") - hist_day).astype("timedelta64[D]").astype(int)
    used = (delta >= 2) & (delta <= 90)
    all_count = int((delta >= 2).sum())
    recent = int(used.sum())
    if not recent:
        return all_count, 0, None
    assert np.max(hist_day[used]) <= np.datetime64(day, "D") - np.timedelta64(2, "D")
    weights = np.exp(-(delta[used] - 2) / 30)
    raw = np.bincount(hist_cells[used], weights, minlength=len(geom["support"])).reshape(geom["shape"])
    smoothed = gaussian_filter(raw, sigma=60 / 5, mode="constant").ravel()[geom["support"]]
    return all_count, recent, smoothed / smoothed.sum()


def class_stage(count):
    return "zero" if count == 0 else "few" if count < 10 else "mature"


def mass_for(base, transfer, local, n_previous, n_recent, alpha, half):
    weight = alpha * 2 ** (-n_previous / half) if half else alpha
    p = softmax(base + weight * transfer)
    if local is not None:
        fraction = 0.65 * n_recent / (n_recent + 5)
        p = (1 - fraction) * p + fraction * local
    return p, weight


def contexts(face, geom, target, monthly, daily, family):
    matched = {}
    if family == "lagged_front":
        for rows, front, asof, _ in group_context(face, geom, target, family, monthly, daily):
            for event in rows["event_id"]:
                matched[event] = (front, asof)
    active = geom["support"]
    for day, rows in target.groupby("day", sort=True):
        if family == "static":
            yield day, rows, geom["log_base"][active], "design_only"
        else:
            # Earlier maps group many events by one monthly boundary; preserve the actual outcome dates.
            rows = rows.loc[rows["event_id"].isin(matched)]
            if not len(rows):
                continue
            front, asof = matched[rows.iloc[0]["event_id"]]
            assert all(matched[e][1] == asof for e in rows["event_id"])
            if asof != "design_cut":
                assert pd.Timestamp(asof) <= day - pd.Timedelta(days=2)
            yield day, rows, geom["log_base"][active] + np.log(front[active]), asof


def evaluate(face, donors, threshold, geometry, events, family, monthly, daily, candidates, scores,
             *, scored_candidates=None):
    geom = geometry[face]
    transferred = ratio(geom, fit_offset(donors, threshold, geometry, events))
    target = eligible_events(events[face], threshold)
    history = eligible_events(events[face], "cd")
    hist_days = history["day"].to_numpy(dtype="datetime64[D]")
    hist_cells = history["cell"].to_numpy()
    rows = []
    for day, cases, baseline, asof in contexts(face, geom, target, monthly, daily, family):
        previous, recent, local = local_history(day, hist_days, hist_cells, geom)
        cells = geom["support_index"][cases["cell"].to_numpy()]
        stage = class_stage(previous)
        for policy, alpha, half in candidates:
            mass, weight = mass_for(baseline, transferred, local, previous, recent, alpha, half)
            extra = {}
            if scores and (scored_candidates is None or (policy, alpha, half) in scored_candidates):
                assert np.isfinite(mass).all() and abs(mass.sum() - 1) < 1e-10
                extra = {"hit20":_top_hits(mass, cells, 0.20), "hit05":_top_hits(mass, cells, 0.05)}
            row = cases[["event_id", "day", "energy_j"]].assign(face=face, family=family, threshold=threshold,
                donors=",".join(donors), prior_cd=previous, recent_cd=recent, stage=stage, policy=policy, alpha=alpha,
                half=half, effective_alpha=weight, nll=-np.log(mass[cells]), front_asof=asof, **extra)
            rows.append(row)
    if not rows:
        raise ValueError(f"No matched {threshold} outcomes for face {face}, family {family}")
    return pd.concat(rows, ignore_index=True)


def select(inner):
    """Give the first/few/mature contexts equal weight within each already-past face."""
    keys = ["threshold", "family", "policy", "alpha", "half"]
    cells = inner.groupby(["face", "stage", *keys], as_index=False).agg(nll=("nll", "mean"), n=("nll", "size"))
    # A context requires at least three matched events to influence hyperparameters.
    retained = cells.loc[cells["n"].ge(3)]
    pooled = retained.groupby(["face", *keys], as_index=False)["nll"].mean().groupby(keys, as_index=False)["nll"].mean()
    best = pooled.sort_values(["nll", "alpha", "half"]).drop_duplicates(keys[:3])
    return {(x.threshold, x.family, x.policy): (float(x.alpha), int(x.half)) for x in best.itertuples()}, cells


def summaries(result, daily):
    stage = result.copy()
    eras = result.loc[result["face"].eq("6306")]
    initial = eras.loc[eras["day"].isin(daily.index[daily["in_primary_scope"]])]
    score = pd.concat([stage, result.assign(stage="all"), initial.assign(stage="initial_le400"),
                       eras.loc[eras["day"].ge("2023-01-01")].assign(stage="2023_2024")], ignore_index=True)
    measures = []
    keys = ["buffer_m", "face", "threshold", "family", "stage", "policy"]
    for labels, group in score.groupby(keys):
        if labels[-1] == "baseline":
            continue
        group = group.reset_index(drop=True)
        delta = group["delta"]
        bounds = _paired_14day_interval(group, group["day"].min(), delta)
        measures.append(dict(zip(keys, labels), n=len(group), days=group["day"].nunique(), alpha=group["alpha"].iloc[0],
            half=group["half"].iloc[0], effective_alpha_mean=group["effective_alpha"].mean(), ref_nll=group["ref_nll"].mean(),
            nll=group["nll"].mean(), delta=delta.mean(), lower=bounds[0] if bounds else np.nan,
            upper=bounds[1] if bounds else np.nan, hit20=group["hit20"].sum(), ref_hit20=group["ref_hit20"].sum(),
            hit05=group["hit05"].sum(), ref_hit05=group["ref_hit05"].sum()))
    return pd.DataFrame(measures)


def compare_supports(result):
    part = result.loc[result["policy"].eq("fading")]
    keys = ["face", "event_id", "family", "threshold"]
    common = part.loc[part["buffer_m"].eq(100), keys + ["delta", "stage"]].merge(
        part.loc[part["buffer_m"].eq(250), keys + ["delta", "stage"]], on=keys, suffixes=("_100", "_250"), validate="one_to_one")
    return common.groupby(["face", "threshold", "family"], as_index=False).agg(
        common_events=("delta_100", "size"), delta100=("delta_100", "mean"), delta250=("delta_250", "mean"),
        stage_preserved=("stage_100", lambda x: np.mean(x == common.loc[x.index, "stage_250"])))


def scenario_inputs(snapshot, events, inner):
    """Use completed calendar days because the archives carry daily availability only."""
    cutoff = pd.Timestamp(snapshot).tz_localize(None).normalize()
    archives = {face: rows.loc[rows["day"].lt(cutoff)] for face, rows in events.items()}
    tuning_rows = inner.loc[inner["day"].lt(cutoff)]
    tuning, _ = select(tuning_rows)
    required = {(threshold, family, policy)
                for threshold in THRESHOLDS for family in FAMILIES for policy in POLICIES}
    if missing := required - tuning.keys():
        raise ValueError(f"6307 has insufficient pre-snapshot tuning outcomes: {sorted(missing)}")
    return cutoff, archives, tuning_rows, tuning


def make_scenario(out, radius, geometry, polygons, registration, events, inner):
    design = _read(DESIGN_6307)
    if _sha(ROOT / design["source"]["file"]) != design["source"]["sha256"]:
        raise ValueError("6307 design drawing does not match its recorded digest")
    if _sha(REGISTERED_DRAWING) != registration["original_dxf_sha256"]:
        raise ValueError("Registration reference drawing does not match its recorded digest")
    snapshot = pd.Timestamp(design["source"]["native_last_save_local"]).tz_localize(None)
    plan, older, alignment = register_plan(design, registration, polygons)
    geom = restrict(receiver_grid(plan, list(older.values()), 5), plan, radius)
    cutoff, archives, tuning_rows, tuning = scenario_inputs(snapshot, events, inner)
    arrays = {"x_edges":geom["edges"][0], "y_edges":geom["edges"][1], "outline":np.asarray(plan.exterior.coords),
              "support":geom["support"].reshape(geom["shape"])}
    choices = []
    low, high = plan.bounds[1], plan.bounds[3]
    for threshold in THRESHOLDS:
        rel = ratio(geom, fit_offset(MINING_ORDER, threshold, geometry, archives))
        for name in ("static", "100", "200", "400"):
            family = "static" if name == "static" else "lagged_front"
            active = geom["support"]
            base = geom["log_base"][active]
            if family == "lagged_front":
                f = front_factors(geom, float(name), float(name), low, high)[0]
                base = base + np.log(f[active])
            old = softmax(base)
            for policy in POLICIES:
                a, half = tuning[(threshold, family, policy)]
                p, _ = mass_for(base, rel, None, 0, 0, a, half)
                fill = np.zeros(len(active))
                fill[active] = p
                arrays[f"{threshold}_{name}_{policy}"] = fill.reshape(geom["shape"])
                choices.append({"buffer_m":radius,"event_threshold":threshold,"stage":name,"policy":policy,"weight":a,"half":half,
                    "total_variation_from_geometry":np.abs(old-p).sum()/2,"clarification":"6307 catalog input 0. Conditioning on one event in map. No occurrence or rate modeled."})
    np.savez_compressed(out / f"6307_scenarios_{radius}m.npz", **arrays)
    pd.DataFrame(choices).to_csv(out / f"6307_scenarios_{radius}m.csv", index=False)
    _write(out / f"6307_provenance_{radius}m.json", {
        "snapshot": str(snapshot), "exclusive_calendar_cutoff": str(cutoff), "alignment": alignment,
        "input_6307_events": 0, "dated_source_max": {face: str(rows["day"].max()) for face, rows in archives.items()},
        "tuning_outcome_dates": tuning_rows.groupby("face")["day"].agg(["min", "max"]).astype(str).to_dict("index"),
        "scope": "one recorded event within area given geometry or selected advancement",
    })


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    historical_paths = (*CATALOGUES, CAD_ITEMS, CAD_LABELS, CAD_REGISTRATION, DOMAIN, OUTLINE_6303, OUTLINES)
    historical_sources = {str(path): _sha(path) for path in historical_paths}
    grids, originals, polygons, registration, daily, monthly, sources = inputs()
    pool = []
    for radius in BUFFER_METRES:
        geometry = {face:restrict(grids[face], polygons[face], radius) for face in MINING_ORDER}
        events = {face:mapped_events(originals[face], geometry[face]) for face in MINING_ORDER}
        all_candidates = []
        chosen_records = []
        for i, face in enumerate(RECIPIENTS, start=1):
            donor_faces = MINING_ORDER[:i]
            if not all(originals[f]["day"].max() < originals[face]["day"].min() for f in donor_faces):
                raise ValueError(f"Donor event dates must precede the first event of face {face}")
            if all_candidates:
                tuning, counts = select(pd.concat(all_candidates, ignore_index=True))
                counts.to_csv(out / f"tuning_{radius}m_for_{face}.csv", index=False)
            else:
                tuning = {(t,f,p):(0.0,0) if p == "baseline" else (0.50,20 if p == "fading" else 0)
                          for t in THRESHOLDS for f in FAMILIES for p in POLICIES}
            for threshold in THRESHOLDS:
                for family in FAMILIES:
                    candidates = {(p, *tuning[(threshold, family, p)]) for p in POLICIES}
                    if not candidates.issubset(GRID):
                        raise ValueError(f"Selected candidates outside grid for {face}/{threshold}/{family}")
                    trials = evaluate(face, donor_faces, threshold, geometry, events, family, monthly, daily,
                                      GRID, scores=True, scored_candidates=candidates)
                    chosen = trials.loc[trials["hit20"].notna()]
                    reference = chosen.loc[chosen["policy"].eq("baseline"), ["event_id", "nll", "hit05", "hit20"]].rename(columns={"nll":"ref_nll","hit05":"ref_hit05","hit20":"ref_hit20"})
                    chosen = chosen.merge(reference, on="event_id", validate="many_to_one")
                    chosen_records.append(chosen.assign(delta=chosen["nll"]-chosen["ref_nll"], buffer_m=radius,
                        selection="prespecified_diagnostic" if i == 1 else "earlier_faces_only"))
                    all_candidates.append(trials.drop(columns=["hit20", "hit05"]))
        pool.extend(chosen_records)
        make_scenario(out, radius, geometry, polygons, registration, events, pd.concat(all_candidates, ignore_index=True))
    scores = pd.concat(pool, ignore_index=True)
    assert not scores.duplicated(["buffer_m", "face", "threshold", "family", "event_id", "policy"]).any()
    assert np.array_equal(scores.loc[scores["alpha"].eq(0), "delta"], np.zeros(scores["alpha"].eq(0).sum()))
    scores.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    summarized = summaries(scores, daily)
    summarized.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    compare_supports(scores).to_csv(out / "common_events_support_check.csv", index=False)
    groups = scores.query("policy == 'baseline'").groupby(["buffer_m", "face", "family", "threshold", "stage"], as_index=False).agg(events=("event_id","size"),days=("day","nunique"),first=("day","min"),last=("day","max"))
    groups.to_csv(out / "stage_inventory.csv", index=False)
    if any(_sha(path) != historical_sources[str(path)] for path in historical_paths):
        raise RuntimeError("A historical transfer input changed while the experiment was running")
    _write(out / "protocol.json", {"geometry":"one registered 5 m physical XY lattice with matched polygon distance. Input catalog XY for all faces, no Z censoring. Compare with previous 6306 XYZ-core only through separate validation.",
          "cutoff_days":2,"threshold_j":THRESHOLDS,"chronological_order":MINING_ORDER,
          "matched_front":"last ended CAD month before D−2, or 6306 documented daily front as of D−2; real publication dates unknown for historical monthly CAD lines",
          "conditional":"location of one recorded earthquake at a chosen energy threshold inside mapped support; events assigned to this source face in archives",
          "gating":"static equal-face ridge geometry residual tilted by frozen alpha or alpha times 2^(-prior_CD/half). Prior receivers' C+D count is cumulative through D−2. Local KDE shares causal 90-day history, 30-day decay, 60m kernel across all models. Zero, 1–9, >=10 stages. No same-day target outcomes available for their own predictions.",
          "selection":"target candidates only chosen on strictly earlier chronological folds. Stage-equal within face (minimum three events per fold/stage), then face-equal. 6305 fixed diagnostic 0.5/20 (no earlier recipient face to tune). 6307 tuning outcomes and donor events must precede the calendar day of the drawing snapshot.",
          "buffers_m":BUFFER_METRES,"source6306":sources,"historical_input_sha256":historical_sources,
          "script_sha256":_sha(Path(__file__))})
    _write(out / "verified_outputs.json", {f.name:_sha(f) for f in out.iterdir() if f.is_file()})
    print(summarized.query("face == '6306' and policy == 'fading' and stage in ['zero','few','mature']").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, epilog="Set DONGTAN_CATALOGUE_DIR if the historical XLS files are in a different directory.")
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
