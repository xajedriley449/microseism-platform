"""Load the frozen site cohorts and construct issue-time environmental inputs."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INPUTS = HERE / "inputs"
SITES = ("6306", "1208", "7303", "7304")
HIGH_ENERGY = 10_000.0
ORIGIN = np.array([20_400_000, 3_915_000, 0])
SIDES = [f"{side}_{axis}" for side in ("track", "transport") for axis in "xy"]
ROCK_NAMES = ("煤", "中粗砂岩", "细砂岩", "粉砂岩", "泥岩", "其他")
ZHAO_BOUNDS = {"7303": ((700, 2860), (500, 2400), (-1250, -600)),
               "7304": ((-1100, 1500), (-50, 2300), (-1200, -650))}
ZHAO_SPLIT_DATES = {"7303": ("2023-10-23", "2023-11-29"),
                    "7304": ("2025-05-15", "2025-09-02")}


@dataclass
class Site:
    name: str
    events: pd.DataFrame
    days: pd.DataFrame
    bounds: list
    mining: pd.DataFrame
    tau: float
    n_outside_target: int
    threshold_j: float = HIGH_ENERGY


def as_days(series):
    return pd.to_datetime(series).to_numpy(dtype="datetime64[D]").astype("int64")


def read_csv(path, **kw):
    return pd.read_csv(path, low_memory=False, **kw)


def stage_sources(site):
    folder = ROOT / f"chazhi_{site}_new6"
    if site == "6306":
        cfg = json.loads((folder / "config/domain.json").read_text(encoding="utf-8-sig"))
        return folder, [[cfg[f"{axis}_min_m"], cfg[f"{axis}_max_m"]] for axis in "xyz"]
    cfg = json.loads((folder / "config/spatial_pilot.json").read_text(encoding="utf-8-sig"))
    return folder, cfg["grid"]["bounds_xyz_m"]


def snapshot_fronts():
    report = read_csv(INPUTS / "7303_front_snapshots.csv")
    result = report[["observation_date", "cumulative_advance_m"]].copy()
    result.columns = ["day", "cumulative"]
    result["day"] = as_days(result["day"])
    for side in ("track", "transport"):
        for axis, i in (("x", 0), ("y", 1)):
            result[f"{side}_{axis}"] = report[f"{side}_{axis}_m"] - ORIGIN[i]
    return result


def mining_source(site):
    if site == "7303":
        return snapshot_fronts()
    if site == "7304":
        day = read_csv(INPUTS / "7304_front_registration.csv")
        # The original reading is nonmonotone on this day. Drop the entry;
        # never use the correction derived from the following day's record.
        day = day[day.date.ne("2025-03-15")].copy()
        day["day"] = as_days(day["date"])
        day["cumulative"] = day[["track_s_m", "transport_s_m"]].mean(axis=1)
        for column in SIDES:
            day[column] -= ORIGIN[0 if column.endswith("_x") else 1]
        return day[["day", "cumulative", *SIDES]]
    if site == "6306":
        day = read_csv(ROOT / "chazhi_6306_new6/data/reference/production_daily.csv")
        day = day[day.chainage_valid.eq(1)].reset_index(drop=True)
        day["day"] = as_days(day["source_day"])
        day["cumulative"] = day["cumulative_m"]
        # One-sided calibration: acquire each independently dated CAD anchor
        # no sooner than the day to which it is assigned.
        controls = read_csv(ROOT / "chazhi_6306_new4/data/reference/mining_monthly_calibration.csv")
        x0 = dict(zip(as_days(controls["source_day"]), controls["offset_m"], strict=True))
        day["offset"] = day["day"].map(x0).ffill()
        x = day["cumulative"] + day["offset"]
        day["track_x"], day["transport_x"] = x, x
        day["track_y"], day["transport_y"] = 264.0, 3.0
        return day[["day", "cumulative", *SIDES]]
    day = read_csv(ROOT / "chazhi_1208_new6/data/source/daily_catalog.csv")
    day["day"] = as_days(day["date"])
    direct = day["direct_report_cumulative_m"]
    day["cumulative"] = direct.fillna(day["cumulative_advance_m"].where(
        day["advance_step_mismatch"].fillna(0).eq(0)))
    a = read_csv(INPUTS / "1208_front_anchors.csv")
    a["day"] = as_days(a["date"])
    a = a.rename(columns={"cumulative_m": "anchor_cumulative"})
    day = pd.merge_asof(day.sort_values("day"),
                        a[["day", "anchor_cumulative", *SIDES]].sort_values("day"), on="day")
    step = day["cumulative"] - day["anchor_cumulative"]
    for col in ("track_x", "transport_x"):
        day[col] += step.where(step >= -0.01)
    return day[["day", "cumulative", *SIDES]]


def load_site(site, threshold_j=HIGH_ENERGY, *, zhaolou_local=False):
    if not np.isfinite(threshold_j) or threshold_j <= 0:
        raise ValueError("Target energy threshold must be finite and positive")
    if site in ("6306", "1208"):
        folder, bounds = stage_sources(site)
        events = read_csv(folder / "data/source/events_local.csv").rename(
            columns={"local_x_m": "x", "local_y_m": "y", "z_m": "z"})
        time = pd.to_datetime(events.timestamp, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        days = read_csv(INPUTS / f"release_strict_{site}.csv")
        days["day"] = as_days(days["date"])
        phase = {"train": "train", "validation": "validation", "evaluation": "evaluation"}
        days["split"] = days.split.map(phase)
        tau = 7.0 if site == "6306" else 2.0
    else:
        events = read_csv(ROOT / "chazhi_st_cross_workface/zhaolou/events_local_m.csv")
        events = events[events.catalogue.astype(str).eq(site)].copy()
        monitored = as_days(events.timestamp)
        events = events[events.use_for_daily_counts.astype(str).str.lower().eq("true")].copy()
        events["x"] = events["raw_x_m"] - ORIGIN[0]
        events["y"] = events["raw_y_m"] - ORIGIN[1]
        events["z"] = events["raw_z_m"]
        time = pd.to_datetime(events.timestamp)
        bounds = ZHAO_BOUNDS[site]
        coverage = set(monitored)
        # On the target day, directory presence is only a scoring criterion.
        # At issuance the allowed predictors use strictly prior days.
        eligible = sorted(d for d in coverage if all(d - t in coverage for t in range(1, 10)))
        days = pd.DataFrame({"day": eligible, "split": "external"})
        days["date"] = pd.to_datetime(days["day"], unit="D").dt.strftime("%Y-%m-%d")
        if zhaolou_local:
            validation, evaluation = ZHAO_SPLIT_DATES[site]
            days["split"] = np.select([days.date.lt(validation), days.date.lt(evaluation)],
                                      ["train", "validation"], default="evaluation")
        tau = 4.0
    events["day"] = as_days(time)
    events["time"] = time.to_numpy(dtype="datetime64[s]").astype("int64") / 86400
    finite = np.isfinite(events[["x", "y", "z", "energy_j"]]).all(axis=1)
    xyz = events[["x", "y", "z"]].to_numpy()
    box = np.array(bounds)
    inside = ((xyz >= box[:, 0]) & (xyz <= box[:, 1])).all(axis=1)
    n_out = int((~inside & events.energy_j.ge(threshold_j)).sum())
    events = events[inside & finite].sort_values("time").reset_index(drop=True)
    if "n_cd" in days.columns:
        original = events[events.energy_j.ge(HIGH_ENERGY)].groupby("day").size()
        np.testing.assert_array_equal(days.day.map(original).fillna(0).astype(int), days.n_cd)
    target = events[events.energy_j.ge(threshold_j)].groupby("day").size()
    days["n_cd"] = days.day.map(target).fillna(0).astype(int)
    return Site(site, events, days, list(bounds), mining_source(site), tau, n_out, threshold_j)


def rock_index(text):
    value = str(text)
    if "煤" in value or "2-2" in value:
        return 0
    if "泥" in value or "页岩" in value:
        return 4
    if "粉砂" in value:
        return 3
    if "细" in value and "砂" in value:
        return 2
    if "砂岩" in value:
        return 1
    return 5


def rock_channel(site, xyz):
    """Point-column proxies, local support and unknown coverage remain explicit."""
    n = len(xyz)
    location_factor = np.ones(n)
    height = xyz[:, 2]
    offset_delta = 5.0
    if site in ("7303", "7304"):
        p = read_csv(INPUTS / "zhaolou_named_borehole_roof_profiles.csv")
        anchors = read_csv(INPUTS / "zhaolou_borehole_mine_map_anchors.csv")
        p = p[p.workface.astype(str).eq(site)]
        a = anchors[anchors.workface.astype(str).eq(site)].iloc[0]
        collar = np.array([a.nominal_deviated_endpoint_mine_x, a.nominal_deviated_endpoint_mine_y]) - ORIGIN[:2]
        distance = np.linalg.norm(xyz[:, :2] - collar, axis=1)
        location_factor = np.exp(-0.5*(distance/500)**2)
        columns = ["conditional_bottom_z_m", "conditional_top_z_m"]
        lith = p.lithology
        intervals = p[columns].to_numpy()
        roof = p.conditional_coal_roof_z_m.iloc[0]
        intervals = np.vstack([intervals, [roof-a.cao3upper_map_thick_m, roof]])
        lith = [*lith, "煤"]
        offset_delta = 13.28 if site == "7303" else 8.0
    elif site == "6306":
        p = read_csv(ROOT / "chazhi_6306_new4/results/kde_borehole170_diagnostic/layers_170.csv")
        a = read_csv(ROOT / "chazhi_st_geology_graph/artifacts/strata/coal_roof_anchors.csv")
        holes = a[["x_m", "y_m"]].to_numpy()
        delta = xyz[:, None, :2] - holes
        distance = np.sqrt(np.sum(delta**2, axis=-1))
        weights = 1.0/np.maximum(distance, 10.0)**2
        roof = (weights @ a.roof_z_proxy_m.to_numpy()) / weights.sum(axis=1)
        height = height - roof + a.loc[a.borehole_id.eq("170"), "roof_z_proxy_m"].iloc[0]
        location_factor = ((distance.min(axis=1) <= 350)
                           & (Delaunay(holes).find_simplex(xyz[:, :2]) >= 0)).astype(float)
        intervals = p[["bottom_z_m", "top_z_m"]].to_numpy()
        lith = p.lithology
        offset_delta = 10.0
    else:
        p = read_csv(ROOT / "chazhi_1208_new6/data/source/k47_section_layers.csv")
        p = p[p.lithology.notna() | p.coal_seam.notna()]
        intervals = p[["section_bottom_elevation_m", "section_top_elevation_m"]].to_numpy()
        lith = p.lithology.fillna(p.coal_seam)
    output = np.zeros((n, len(ROCK_NAMES)), dtype=np.float32)
    # Symmetric sensitivity average within the chosen static profile; not a
    # measured datum adjustment. Out-of-section support remains zero.
    for offset in (-offset_delta, 0.0, offset_delta):
        nominal = height + offset
        for ((bottom, top), label) in zip(intervals, lith, strict=True):
            indices = (nominal >= bottom) & (nominal < top)
            output[indices, rock_index(label)] += location_factor[indices] / 3.0
    return output
