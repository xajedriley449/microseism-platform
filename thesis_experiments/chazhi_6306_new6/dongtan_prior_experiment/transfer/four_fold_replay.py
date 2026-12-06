"""Fit geometry-to-location models in four whole-face holdouts within Dongtan."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import shape
from scipy.special import expit

from donor_only_transfer import (
    DOMAIN, HISTORICAL, OUTLINE_6303, OUTLINES, PROJECT, ROOT,
    _aligned_archive_targets, _read, _sha, _signed_distance, _write,
)
from four_fold_model import fit_engineering, predict_engineering


FACES = ("6303", "6304", "6305", "6306")
CAD_REGISTRATION = ROOT/"chazhi_6306_new2/input/sources/cad_registration.json"
MINING_ORDER = ("6304", "6305", "6303", "6306")
TRANSPORT_TO_TRACK_V_SIGN = {"6303": -1, "6304": -1, "6305": 1, "6306": 1}
POLYGON_IDS = {
    "6304": "6304_mined_envelope",
    "6305": "6305_mined_reference",
    "6306": "6306_reference",
}
FEATURES = (
    "signed_distance_from_outline_over_width",
    "near_outline",
    "along_advance_fraction",
    "along_advance_distance_from_middle",
    "transport_to_track_fraction",
    "distance_from_crossface_middle",
    "older_goaf_proximity",
)


def load_outlines():
    source = {f["properties"]["id"]: shape(f["geometry"])
              for f in _read(OUTLINES)["features"]}
    target = {face: source[key] for face, key in POLYGON_IDS.items()}
    target["6303"] = shape(_read(OUTLINE_6303)["features"][0]["geometry"])
    assert all(p.is_valid and p.geom_type == "Polygon" for p in target.values())
    return target


def make_geometry(face, polygons, cfg):
    polygon = polygons[face]
    lo_u, lo_v, hi_u, hi_v = polygon.bounds
    length, width = hi_u - lo_u, hi_v - lo_v
    step = cfg["xy_cell_m"]
    if face == "6306":
        bounds = [(cfg[f"{axis}_min_m"], cfg[f"{axis}_max_m"]) for axis in ("x", "y")]
    else:
        buffer_m = 300
        bounds = [(np.floor((low-buffer_m)/step)*step, np.ceil((high+buffer_m)/step)*step)
                  for low, high in ((lo_u, hi_u), (lo_v, hi_v))]
    edge_x, edge_y = [np.arange(lo, hi + step / 2, step) for lo, hi in bounds]
    u, v = np.meshgrid((edge_x[:-1] + edge_x[1:]) / 2, (edge_y[:-1] + edge_y[1:]) / 2)
    centers = np.stack((u, v), axis=-1)
    distance = _signed_distance(polygon, centers)
    area = np.diff(edge_y)[:, None] * np.diff(edge_x)[None, :]
    geometry = area * (expit(-distance / 60) + 0.025)
    geometry /= geometry.sum()
    x_rel = np.clip((u-lo_u)/length, -.3, 1.3)
    transverse_sign = TRANSPORT_TO_TRACK_V_SIGN[face]
    y_rel = np.clip(0.5 + transverse_sign*(v-(lo_v+hi_v)/2)/width, -.6, 1.6)
    older_faces = MINING_ORDER[:MINING_ORDER.index(face)]
    if older_faces:
        older = shapely.union_all([polygons[other] for other in older_faces])
        proximity = np.exp(-shapely.distance(older, shapely.points(centers)) / (0.45 * width))
    else:
        proximity = np.zeros_like(u)
    features = np.stack((
        np.clip(distance/width, -.6, 1.3),
        np.exp(-np.abs(distance)/(0.1*width)),
        x_rel,
        np.abs(x_rel-.5),
        y_rel,
        np.abs(y_rel-.5),
        proximity,
    ), axis=-1)
    assert np.isfinite(features).all()
    return {"face_id": face, "features": features.reshape(-1, len(FEATURES)),
            "log_base": np.log(geometry.ravel()), "edges": (edge_x, edge_y),
            "shape": u.shape, "older_faces": list(older_faces),
            "length_m_in_shared_u": length, "width_m_in_shared_v": width,
            "outline": np.asarray(polygon.exterior.coords)}


def _historical_cases(face, selection, raster_6304):
    registration = _read(CAD_REGISTRATION)["world_to_face_local"]
    angle = np.deg2rad(registration["clockwise_degrees"])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    origin = np.asarray(registration["origin_world_xy_m"])
    cases = []
    if face == "6304" and selection == "threshold_figure":
        if raster_6304 is None:
            raise ValueError("6304 threshold figure was requested without explicit georeferenced points.")
        raster = pd.read_csv(raster_6304)
        assert raster["event_id"].is_unique and raster["source"].str.contains("image18").all()
        return raster[["event_id", "day", "u_m", "v_m", "source"]].copy()
    for row in _read(HISTORICAL)["records"]:
        if row["working_face_during_event"] != face:
            continue
        plot = row.get("figure_reconstruction") or {}
        xy = plot.get("approx_xy_m")
        if not xy:
            continue
        energy = row.get("energy_j")
        if energy is None:
            energy = plot.get("energy_read_from_report_figure_or_prose_j")
        needs_energy = face != "6304" or selection == "verified_threshold"
        if needs_energy and (energy is None or energy <= 100000):
            continue
        u, v = (xy - origin) @ rotation.T
        cases.append({"event_id": row["case_id"], "day": row["date"], "u_m": u, "v_m": v,
                      "energy_j": energy, "source": row["source_table"]})
    return pd.DataFrame(cases)


def get_cases(face, selection, raster_6304):
    if face == "6306":
        catalog, _, _ = _aligned_archive_targets()
        cases = catalog[["event_id", "day", "local_x_m", "local_y_m", "energy_j"]].rename(
            columns={"local_x_m": "u_m", "local_y_m": "v_m"})
        cases["source"] = "6306 canonical in-domain event catalogue"
    else:
        cases = _historical_cases(face, selection, raster_6304)
    cases["day"] = pd.to_datetime(cases["day"], errors="coerce")
    assert len(cases) and cases["event_id"].is_unique
    return cases


def event_cells(cases, face):
    indices = []
    for coordinate, edges in zip(("u_m", "v_m"), face["edges"]):
        values = cases[coordinate].to_numpy()
        if not ((edges[0] <= values) & (values <= edges[-1])).all():
            ids = cases.loc[(values < edges[0]) | (values > edges[-1]), "event_id"].tolist()
            raise ValueError(f"{face['face_id']} cases outside the fixed CAD extent: {ids}")
        indices.append(np.clip(np.searchsorted(edges, values, side="right")-1, 0, len(edges)-2))
    return np.ravel_multi_index((indices[1], indices[0]), face["shape"])


def feature_only(face):
    return {key: face[key] for key in ("face_id", "features", "log_base")}


def _top_hits(scores, event_indices, fraction):
    ordered = np.sort(scores)
    at_event = scores[event_indices]
    a = np.searchsorted(ordered, at_event, side="left")
    b = np.searchsorted(ordered, at_event, side="right")
    return np.clip((fraction*len(scores) - (len(scores)-b))/(b-a), 0, 1)


def _interval(frame):
    if len(frame) < 5 or frame["day"].isna().any():
        return None
    time_block = (frame["day"] - frame["day"].min()).dt.days // 30
    totals = frame.groupby(time_block)["delta_nll_geometry"].agg(["sum","size"]).to_numpy()
    if len(totals) < 3:
        return None
    rng = np.random.default_rng(6306)
    draws = totals[rng.integers(len(totals), size=(3000,len(totals)))].sum(axis=1)
    return np.quantile(draws[:,0]/draws[:,1], (.025,.975)).tolist()


def _fit_fold(held, geometry, cases):
    donors = tuple(face for face in FACES if face != held)
    train = []
    for donor in donors:
        frame = feature_only(geometry[donor])
        frame["event_indices"] = event_cells(cases[donor], geometry[donor])
        train.append(frame)
    assert len(train) == 3 and all(item["face_id"] != held for item in train)
    fitted = fit_engineering(train, "ridge_loglinear")
    unknown = feature_only(geometry[held])
    assert "event_indices" not in unknown
    predicted = predict_engineering(unknown, fitted)
    assert predicted.shape == unknown["log_base"].shape and (predicted > 0).all()
    np.testing.assert_allclose(predicted.sum(),1,atol=1e-12)
    return donors, fitted, predicted


def _make_figure(maps, geometry, all_cases, path, source_caption):
    plt.rcParams.update({"font.family":["Microsoft YaHei","SimHei","DejaVu Sans"],
                         "axes.unicode_minus":False})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.5), layout="constrained")
    max_value = max(value.max() for value in maps.values())
    norm=LogNorm(max_value/500,max_value)
    for ax, face in zip(axes.flat,FACES):
        cells=geometry[face]
        pic=ax.pcolormesh(*cells["edges"],maps[face].reshape(cells["shape"]),cmap="cividis",norm=norm)
        ax.plot(*cells["outline"].T,color="white",linewidth=1.15)
        test=all_cases[face]
        ax.scatter(test["u_m"],test["v_m"],s=16,edgecolor="#E45D62",facecolor="none",linewidth=.9)
        donors="、".join(other for other in FACES if other != face)
        ax.set_title(f"留出 {face}  ·  训练面 {donors}",loc="left")
        ax.set_xlabel("CAD 局部 U（m）")
        ax.set_ylabel("CAD 局部 V（m）")
        ax.set_aspect("equal")
    fig.colorbar(pic,ax=axes,shrink=.76,label="一次已记录目标事件的条件位置质量／5 m 网格")
    fig.suptitle(f"东滩六采区四折整面留出\n红圈为留出面评分震点，{source_caption}",
                 fontsize=16,weight="bold")
    fig.savefig(path,dpi=160,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def run(output, raster_6304):
    output.mkdir(parents=True,exist_ok=False)
    outlines=load_outlines()
    cfg=_read(DOMAIN)
    geometry={face:make_geometry(face,outlines,cfg) for face in FACES}
    results, predictions, fits = [], [], []
    selections = ["mixed_archive", "verified_threshold"]
    if raster_6304 is not None:
        selections.append("threshold_figure")
    for selection in selections:
        cases={face:get_cases(face,selection,raster_6304) for face in FACES}
        frozen={}
        for held in FACES:
            donors, fitted, p = _fit_fold(held,geometry,cases)
            frozen[held]=(donors,fitted,p)
        arrays = {key:val[2].reshape(geometry[key]["shape"]) for key,val in frozen.items()}
        for face, basis in geometry.items():
            arrays[f"{face}_x_edges"], arrays[f"{face}_y_edges"] = basis["edges"]
        np.savez_compressed(output/f"{selection}_frozen_predictions.npz", **arrays)
        for held, (donors,fitted,p) in frozen.items():
            keys = geometry[held]
            observed = cases[held].copy()
            index = event_cells(observed,keys)
            base = np.exp(keys["log_base"])
            uniform = np.full(len(base),1/len(base))
            events = len(observed)
            for label,mass in (("uniform",uniform),("geometry_only",base),("trained_engineering",p)):
                scored=observed.assign(selection=selection,held_face=held,model=label,
                                       cell_mass=mass[index],
                                       nll=-np.log(mass[index]),
                                       delta_nll_geometry=np.log(base[index])-np.log(mass[index]),
                                       top_20pct_hit_credit=_top_hits(mass,index,.2))
                results.append({"selection":selection,"held_out_face":held,"model":label,
                                "training_faces":list(donors),
                                "training_case_counts":[len(cases[face]) for face in donors],
                                "evaluation_cases":events,"nll_per_case":float(scored.nll.mean()),
                                "delta_vs_geometry":float(scored.delta_nll_geometry.mean()),
                                "paired_30day_event_block_95_interval":_interval(scored),
                                "top_20pct_expected_hits":float(scored.top_20pct_hit_credit.sum())})
                predictions.append(scored)
            fits.append({"selection":selection,"held_out_face":held,"train_faces":list(donors),"fit":fitted})
        figure_names = {
            "mixed_archive": ("东滩四折整面留出位置图.png","6304 使用汇报震级筛选选编"),
            "threshold_figure": ("东滩四折整面留出_阈值图件敏感性.png","6304 使用阈值原图可辨点位"),
        }
        if selection in figure_names:
            name, caption = figure_names[selection]
            _make_figure({key:val[2] for key,val in frozen.items()},geometry,cases,output/name,caption)
    prediction_table = pd.concat(predictions,ignore_index=True).astype(object)
    prediction_table.where(prediction_table.notna(), "").to_csv(
        output/"四折逐震评分.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(results).to_csv(output/"四折模型汇总.csv",index=False,encoding="utf-8-sig")
    _write(output/"四折训练记录.json",{
        "features":list(FEATURES),
        "feature_only_at_prediction":True,
        "input_coordinate_frame": "Registered shared CAD U,V; modeling axes include transport-to-track sign.",
        "geometry_only_baseline": "Fixed smooth signed-distance field with 60 m scale and floor.",
        "transfer_model": "Equal-face regularized conditional log-linear placement over the 5 m grid.",
        "test_scope": "Retrospective whole-face spatial comparison. Mixed archive includes magnitude-selected 6304 cases. Verified threshold uses only 6304's one case with traceable energy. Optional threshold figure uses an independent approximate georeference of the report's energy-filtered 6304 plot.",
        "support": "6306 uses the fixed thesis XY extent and scores the XY of events in the fixed thesis XYZ domain. Other sites use a CAD bounding box plus 300 m. Archived donor records are selected positive cases.",
        "cutoff": "Reported event locations only; no recipient chronology is fed at prediction. Earlier recorded goaf geometry is ordered by mining sequence, not by ID. Later faces may be donors in reverse chronological folds.",
        "6304_optional_threshold_source": str(raster_6304) if raster_6304 else None,
        "sha256":{
            str(path):_sha(path) for path in (
                HISTORICAL, OUTLINE_6303, OUTLINES, DOMAIN, CAD_REGISTRATION,
                PROJECT/"data/source/events_local.csv", PROJECT/"data/source/manifest.json",
                Path(__file__), Path(__file__).with_name("donor_only_transfer.py"),
                Path(__file__).with_name("four_fold_model.py"),
                *([raster_6304] if raster_6304 else []),
            )
        },
        "fits":fits,"scores":results,
    })


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=PROJECT/"results/dongtan_four_face_transfer_v1")
    parser.add_argument("--6304-threshold-points-csv",dest="raster",type=Path,
                        help="Optional independent georeference of the threshold-filtered original map.")
    args=parser.parse_args()
    run(args.out,args.raster)


if __name__ == "__main__":
    main()
