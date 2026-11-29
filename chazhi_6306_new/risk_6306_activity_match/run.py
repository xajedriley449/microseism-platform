"""Frozen Dongtan 6306 three-day forecasts, matched on pre-issue weak-event density."""
import argparse
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
HIGH = 100_000.0
HISTORY = 10
MAX_DENSITY_RATIO = 1.5
PRIOR_EVENTS = 20.0
FOLDS = {"A": (60, 4), "B": (67, 6)}
METHODS = ("hotspot", "fraction", "model")
VIEWS = {"xy": (0, 1), "xz": (0, 2), "yz": (0, 3),
         "tx": (1, 2), "ty": (1, 3), "tz": (2, 3)}


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_json(stream):
    return json.loads(stream.decode("utf-8-sig"))


def read_csv(archive, name):
    return pd.read_csv(io.BytesIO(archive.read(name)), float_precision="round_trip")


def verified_catalog(project, protocol):
    """Start from original CAD values. The subsequent boundary test proves XY bin equivalence."""
    inputs = protocol["inputs"]
    audit_key, = [k for k in inputs if k.endswith("/coordinate_audit.json")]
    raw_key = "data/6306_all.csv"
    config_key = "input_6306_levels/config.json"
    for key in (raw_key, config_key, audit_key):
        require(digest(project / key) == inputs[key], f"Original input changed: {key}")
    cfg = read_json((project / config_key).read_bytes())
    audit = read_json((project / audit_key).read_bytes())
    meta = audit["match_audit"]
    raw = pd.read_csv(project / raw_key, float_precision="round_trip")
    require(len(raw) == meta["input_rows"], "Raw row count mismatch")
    raw = raw.drop_duplicates().copy()
    require(len(raw) == meta["unique_events"], "Duplicate handling mismatch")
    xmin, xmax, ymin, ymax = cfg["bounds_xy"]
    raw = raw[raw.X.between(xmin, xmax) & raw.Y.between(ymin, ymax)].copy()
    require(len(raw) == audit["grid_audit"]["events_in_same_physical_domain"], "Domain mismatch")
    require(np.isfinite(raw[["X", "Y", "Z", "ENERGIA"]]).all().all() and
            (raw.ENERGIA > 0).all(), "Invalid input event")
    a = np.deg2rad(meta["clockwise_angle_deg"])
    dx, dy = raw.X - meta["origin_cad"][0], raw.Y - meta["origin_cad"][1]
    return pd.DataFrame(dict(raw_row=raw.index + 2, date=pd.to_datetime(raw.Data, format="%Y-%m-%d"),
                             clock=raw.CZAS, energy=raw.ENERGIA,
                             x=dx*np.cos(a) + dy*np.sin(a), y=-dx*np.sin(a) + dy*np.cos(a),
                             z=raw.Z)), float(meta["xy_tolerance_m"])


def bin_catalog(catalog, geometry, tolerance):
    events = catalog.copy()
    edges = [np.asarray(geometry[a+"_edges"], dtype=float) for a in "zyx"]
    for axis, edge in zip("zyx", edges):
        require(np.isfinite(edge).all() and np.all(np.diff(edge) > 0), f"Bad {axis} edges")
        coord = events[axis].to_numpy()
        idx = np.searchsorted(edge, coord, side="right") - 1
        if axis != "z":
            require(np.all((coord >= edge[0]-tolerance) & (coord <= edge[-1]+tolerance)),
                    f"Outside rotated {axis} bounds")
            # Do not rely on a re-rotation if rounding in the frozen CSV could change an interior bin.
            for boundary in edge[1:-1]:
                require(np.all(np.abs(coord-boundary) > tolerance), f"Ambiguous {axis} rounding")
        events[axis+"_bin"] = np.clip(idx, 0, len(edge)-2)
    area = np.asarray(geometry["cell_area_m2"], dtype=float)
    require(area.shape == (len(edges[1])-1, len(edges[2])-1) and
            np.isfinite(area).all() and (area >= 0).all(), "Bad physical area")
    volume = np.diff(edges[0])[:, None, None] * area[None, :, :]
    events["cell"] = np.ravel_multi_index(tuple(events[a+"_bin"] for a in "zyx"), volume.shape)
    require((volume.ravel()[events.cell] > 0).all(), "Event in inactive cell")
    return events, volume


def get_calendar(archive, period, events):
    cal = read_csv(archive, period+"/calendar.csv")
    for name in ("issue", "target_end", "input_start", "input_end"):
        cal[name] = pd.to_datetime(cal[name])
    require((cal.target_end == cal.issue + 2*DAY).all() and
            (cal.input_end == cal.issue-DAY).all() and
            (cal.input_start == cal.issue-HISTORY*DAY).all(), "Unexpected window limits")
    tr = pd.DatetimeIndex(cal.loc[cal.partition == "training", "issue"])
    ev = cal[cal.partition == "evaluation"]
    issues = pd.DatetimeIndex(ev.issue)
    require((np.diff(tr) == np.timedelta64(3, "D")).all() and tr[-1]+2*DAY < issues[0],
            "Overlapping or noncontiguous training windows")
    require((np.diff(issues) == np.timedelta64(1, "D")).all(), "Unexpected issue order")
    np.testing.assert_array_equal(ev.primary, (np.arange(len(ev)) % 3 == 0).astype(int))
    hd = events[events.energy >= HIGH].groupby("date").size()
    counts = sum(hd.reindex(cal.issue + j*DAY, fill_value=0).to_numpy() for j in range(3))
    np.testing.assert_array_equal(counts, cal.events.to_numpy())
    primary = ev.loc[ev.primary == 1]
    require((len(primary), int(primary.events.sum())) == FOLDS[period], "Frozen cohort changed")
    return tr, issues, primary


def training_fields(events, training, volume):
    # Training origins form consecutive, nonoverlapping 3-day windows.
    sample = events[events.date.between(training[0], training[-1]+2*DAY)]
    count = np.bincount(sample.cell, minlength=len(volume))
    high = np.bincount(sample.loc[sample.energy >= HIGH, "cell"], minlength=len(volume))
    require(high.sum() > 0 and count.sum() > high.sum(), "Invalid training energy classes")
    global_fraction = high.sum()/count.sum()
    fraction = (high + PRIOR_EVENTS*global_fraction)/(count + PRIOR_EVENTS)
    prior = high + volume/volume.sum()
    return fraction, prior/prior.sum()


def history_fields(events, issue, volume, prior):
    past = events[(events.date >= issue-HISTORY*DAY) & (events.date < issue)]
    counts = np.bincount(past.cell, minlength=len(volume))
    small = np.bincount(past.loc[past.energy < HIGH, "cell"], minlength=len(volume))
    valid = volume > 0
    small_density = np.divide(small, volume, out=np.zeros_like(volume), where=valid)
    hotspot = np.divide(counts+prior, volume, out=np.zeros_like(volume), where=valid)
    return small, small_density, hotspot


def eligibility(case_cell, other_cell, high_cells, density):
    if case_cell == other_cell:
        return "same_voxel"
    if other_cell in high_cells:
        return "also_high_today"
    a, b = density[case_cell], density[other_cell]
    if a == 0 or b == 0:
        return "no_recent_small"
    if max(a, b)/min(a, b) > MAX_DENSITY_RATIO*(1+1e-12):
        return "outside_density_ratio"
    return "matched"


def credit(case_score, other_score):
    if np.isclose(case_score, other_score, rtol=1e-10, atol=0.0):
        return 0.5
    return float(case_score > other_score)


def compare_case(period, record, events, volume, small, density, scores):
    event_day = pd.Timestamp(record.event_date)
    day = events[events.date == event_day]
    high = day[day.energy >= HIGH]
    case = high[np.isclose(high.energy, record.energy_J, rtol=1e-10, atol=1e-7)]
    for axis in "zyx":
        case = case[case[axis+"_bin"] == getattr(record, axis+"_bin")]
    require(len(case) == 1, f"High-event identity mismatch: {record.event_id}")
    target = case.iloc[0]
    cell = int(target.cell)
    high_cells = set(high.cell)
    low = day[day.energy < HIGH]
    base = dict(period=period, event_id=record.event_id, issue=record.issue,
                event_date=record.event_date, lead_day=int(record.lead_day), energy_J=record.energy_J,
                high_raw_row=int(target.raw_row), high_x=int(target.x_bin),
                high_y=int(target.y_bin), high_z=int(target.z_bin))
    pairs = []
    for other, group in low.groupby("cell", sort=True):
        other = int(other)
        c = group.iloc[0]
        state = eligibility(cell, other, high_cells, density)
        row = dict(base, control_x=int(c.x_bin), control_y=int(c.y_bin), control_z=int(c.z_bin),
                   low_events_here=len(group), control_raw_rows="|".join(group.raw_row.astype(str)),
                   control_clocks="|".join(group.clock.astype(str)), status=state,
                   case_past_small=int(small[cell]), control_past_small=int(small[other]),
                   case_volume_m3=volume[cell], control_volume_m3=volume[other],
                   case_past_small_per_Mm3=density[cell]*1e6,
                   control_past_small_per_Mm3=density[other]*1e6,
                   control_to_case_density=density[other]/density[cell] if density[cell] else np.nan)
        for name, array in scores.items():
            row[name+"_case"] = array[cell]
            row[name+"_control"] = array[other]
            row[name+"_credit"] = credit(array[cell], array[other]) if state == "matched" else np.nan
        pairs.append(row)
    eligible = [p for p in pairs if p["status"] == "matched"]
    summary = dict(base, ordinary_events=len(low), ordinary_voxels=len(pairs),
                   same_voxel_ordinary_events=int((low.cell == cell).sum()), matched_voxels=len(eligible),
                   matched_ordinary_events=sum(p["low_events_here"] for p in eligible),
                   case_past_small=int(small[cell]),
                   status=("matched" if eligible else "no_eligible_control"))
    for name in scores:
        summary[name+"_rank"] = np.mean([p[name+"_credit"] for p in eligible]) if eligible else np.nan
    if "model" in scores:
        for name in ("hotspot", "fraction"):
            summary["model_minus_"+name] = summary["model_rank"]-summary[name+"_rank"]
    return summary, pairs


def verify_maps(field, index, views, shape):
    f = np.asarray(field[index])
    require(f.shape == (3, *shape) and np.isfinite(f).all() and (f >= 0).all(),
            "Invalid saved T,Z,Y,X counts")
    for name, axes in VIEWS.items():
        np.testing.assert_allclose(f.sum(axes, dtype=np.float64), views[name][index],
                                   rtol=2e-5, atol=1e-13, err_msg="Map check failed: "+name)
    return f.sum(axis=0, dtype=np.float64)


def evaluate_period(archive, folder, period, catalog, tolerance, score_model):
    geometry = read_json(archive.read(period+"/geometry.json"))
    events, volume3 = bin_catalog(catalog, geometry, tolerance)
    volume = volume3.ravel()
    training, dates, primary = get_calendar(archive, period, events)
    fraction, prior = training_fields(events, training, volume)
    cases = read_csv(archive, period+"/primary_events.csv")
    cases = cases[cases.model_seed == "ensemble"]
    require(len(cases) == FOLDS[period][1] and cases.event_id.is_unique, "Duplicate or missing case")
    np.testing.assert_array_equal(cases.groupby("issue").size().sort_index().values,
                                  primary.loc[primary.events > 0, "events"].to_numpy())
    expect = set(primary.loc[primary.events > 0, "issue"].dt.strftime("%Y-%m-%d"))
    require(set(cases.issue) == expect, "Case origins do not match primary calendar")
    field = None
    if score_model:
        p = folder/period/"fields_ensemble.npy"
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}. Use the full original output folder, including both ensemble NPY files.")
        field = np.load(p, mmap_mode="r", allow_pickle=False)
        require(field.shape == (len(dates), 3, *volume3.shape), "Field has wrong axis order or shape")
    summaries, pairs = [], []
    with np.load(io.BytesIO(archive.read(period+"/projections.npz")), allow_pickle=False) as proj:
        np.testing.assert_array_equal(proj["issue"].astype(str), dates.strftime("%Y-%m-%d"))
        np.testing.assert_array_equal(proj["lead_day"], [1, 2, 3])
        for name in ("x_edges", "y_edges", "z_edges", "cell_area_m2"):
            np.testing.assert_array_equal(proj[name], geometry[name])
        views = {name: proj[name] for name in VIEWS} if score_model else {}
    for origin, block in cases.groupby("issue", sort=True):
        issue = pd.Timestamp(origin)
        small, density, hotspot = history_fields(events, issue, volume, prior)
        scores = dict(hotspot=hotspot, fraction=fraction)
        if score_model:
            counts = verify_maps(field, dates.get_loc(issue), views, volume3.shape)
            scores["model"] = np.divide(counts.ravel(), volume, out=np.zeros_like(volume), where=volume > 0)
        for row in block.itertuples(index=False):
            lead = (pd.Timestamp(row.event_date)-issue).days + 1
            require(1 <= lead <= 3 and lead == row.lead_day, "Wrong lead day")
            if score_model:
                ix = (int(row.z_bin), int(row.y_bin), int(row.x_bin))
                daily_count = float(field[(dates.get_loc(issue), lead-1, *ix)])
                conditional_nll = -np.log(max(daily_count/max(counts[ix], 1e-30), 1e-12))
                np.testing.assert_allclose(conditional_nll, row.day_nll_given_xyz,
                                           rtol=1e-6, atol=1e-8, err_msg="Archived case voxel disagrees")
            summary, rows = compare_case(period, row, events, volume, small, density, scores)
            summaries.append(summary)
            pairs.extend(rows)
    require(len({r["high_raw_row"] for r in summaries}) == len(cases), "Duplicated raw high event")
    return summaries, pairs


def summarize(events):
    rows = []
    for label, sub in [("A", events[events.period == "A"]), ("B", events[events.period == "B"]),
                       ("all", events)]:
        use = sub[sub.matched_voxels > 0]
        row = dict(period=label, total_high=len(sub), comparable_high=len(use),
                   no_match=len(sub)-len(use), matched_voxel_pairs=int(use.matched_voxels.sum()))
        for m in METHODS:
            if m+"_rank" in events.columns:
                row[m+"_mean_rank"] = use[m+"_rank"].mean()
        for m in ("hotspot", "fraction"):
            key = "model_minus_"+m
            if key in events.columns:
                d = use[key].to_numpy(float)
                row[key+"_mean"] = d.mean() if len(d) else np.nan
                row[key+"_wins"] = int((d > 1e-12).sum())
                row[key+"_losses"] = int((d < -1e-12).sum())
                row[key+"_ties"] = int((np.abs(d) <= 1e-12).sum())
                loo = (d.sum()-d)/(len(d)-1) if len(d)>1 else np.array([np.nan])
                row[key+"_leave_one_out_min"] = loo.min()
                row[key+"_leave_one_out_max"] = loo.max()
        rows.append(row)
    return pd.DataFrame(rows)


def run(project, action):
    folder = project/"output_6306_three_day_v1"
    source = folder/"three_day_results.zip"
    with ZipFile(source) as archive:
        protocol = read_json(archive.read("protocol.json"))
        require((protocol["history_days"], protocol["horizon_days"], protocol["threshold_J"],
                 protocol["primary_stride"]) == (HISTORY, 3, HIGH, 3), "Unexpected upstream task")
        catalog, tolerance = verified_catalog(project, protocol)
        summaries, pairs = [], []
        for period in FOLDS:
            s, p = evaluate_period(archive, folder, period, catalog, tolerance, action == "run")
            summaries.extend(s)
            pairs.extend(p)
    events, candidates = pd.DataFrame(summaries), pd.DataFrame(pairs)
    require(events.event_id.is_unique, "A/B case overlap")
    summary = summarize(events)
    out = project/"output_6306_activity_match_v1"
    out.mkdir(exist_ok=True)
    target = out/("matched_results.zip" if action == "run" else "match_audit.zip")
    settings = dict(action=action, threshold_J=HIGH, density_max_ratio=MAX_DENSITY_RATIO,
                    history_days=HISTORY, fraction_prior_events=PRIOR_EVENTS,
                    three_day_archive_sha256=digest(source), script_sha256=digest(Path(__file__)),
                    model_source="three-day ensemble, T summed; six marginal checks at case origins",
                    comparisons="same-day distinct occupied voxels; one vote per control voxel, then per high event",
                    analysis_status="retrospective exploration of previously examined A/B events")
    if action == "run":
        settings["ensemble_sha256"] = {period: digest(folder/period/"fields_ensemble.npy")
                                        for period in FOLDS}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        bundle = Path(tmp)/"results.zip"
        with ZipFile(bundle, "w", ZIP_DEFLATED) as z:
            for frame, filename in [(summary,"summary.csv"), (events,"events.csv"),
                                    (candidates,"candidate_voxels.csv")]:
                z.writestr(filename, frame.to_csv(index=False).encode("utf-8-sig"))
            z.writestr("protocol.json", json.dumps(settings, ensure_ascii=False, indent=2))
            z.write(Path(__file__).with_name("README.md"), "README.md")
        os.replace(bundle, target)
    print(summary[[k for k in ("period", "total_high", "comparable_high", "matched_voxel_pairs",
                               "model_mean_rank", "hotspot_mean_rank", "fraction_mean_rank")
                   if k in summary]].to_string(index=False))
    print("Saved:", target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["audit", "run"], default="run")
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    run(args.project.resolve(), args.action)


if __name__ == "__main__":
    main()
