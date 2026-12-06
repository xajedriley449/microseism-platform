"""Freeze a D-grade 6307 conditional XY field in its archived design frame."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import CenteredNorm
import numpy as np
import pandas as pd
from scipy.special import expit
import shapely
from shapely.geometry import LineString, Point, Polygon

from donor_only_transfer import DESIGN_6307, _read, _sha, _signed_distance, _write
from four_fold_model import fit_engineering, predict_engineering
from four_fold_replay import (
    CAD_REGISTRATION, DOMAIN, FACES, FEATURES, HISTORICAL, OUTLINE_6303, OUTLINES,
    PROJECT, ROOT, event_cells, feature_only, get_cases, load_outlines, make_geometry,
)


RESULTS = PROJECT / "results/dongtan_d_mark_transfer_v1"
REGISTERED_DRAWING = ROOT / (
    "chazhi_6306_new2/data/raw/materials/1.地质和开采技术资料/1.地质和开采技术资料/"
    "1.矿井基本情况、采掘工程平面图/东滩煤矿2024年4月采掘工程平面图.dxf"
)
RASTER_6304 = ROOT / "lunwen/6306论文修订/东滩数据核查/6304_阈值图件可辨震点.csv"
SELECTIONS = ("threshold_figure", "verified_threshold")

# Matched physical borehole circle centres from the archived DWG copy's DXF
# export and the registered April 2024 DXF. Text positions can differ.



def register_plan(design, registration, outlines):
    """Link the CAD plans and cross-check the opening and roadway axes."""
    controls = json.loads(Path(__file__).with_name("registration_controls.local.json").read_text("utf-8"))
    native = np.asarray(design["vertices_native_xy"])
    plan_matrix = np.asarray(design["local_to_map"]["matrix"])
    plan_origin = np.asarray(design["local_to_map"]["origin"])
    vertices = (native - plan_origin) @ plan_matrix
    np.testing.assert_allclose(plan_matrix.T @ plan_matrix, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(vertices, design["vertices_local_xy_m"], atol=1e-6)
    assert design["source"]["closed_polygon"]["closed"]
    cut = native[design["cutline_vertex_indices"]]
    stop = native[design["stopline_vertex_indices"]]
    np.testing.assert_allclose(cut, design["cutline_native_xy"], atol=1e-6)
    np.testing.assert_allclose(stop, design["stopline_native_xy"], atol=1e-6)
    assert vertices[[1, 2], 0].mean() > vertices[[0, 3], 0].mean()
    assert vertices[[2, 3], 1].mean() > vertices[[0, 1], 1].mean()
    opening_label = Point(design["orientation"]["opening_label"]["insert_xy_rounded"])
    transport_label = Point(design["orientation"]["transport_label"]["insert_xy_rounded"])
    opening_distances = [opening_label.distance(LineString(edge)) for edge in (cut, stop)]
    lane_distances = [transport_label.distance(LineString(native[idx])) for idx in ([0, 1], [3, 2])]
    assert opening_distances[0] < 50 < opening_distances[1]
    assert lane_distances[0] < 60 < lane_distances[1]

    shift = np.mean([np.asarray(plan_xy) - reference_xy
                     for _, role, _, plan_xy, _, reference_xy in controls if role == "fit"], axis=0)
    residuals = [
        {"control": name, "role": role, "plan_handle": plan_id, "plan_xy": list(plan_xy),
         "registered_dxf_handle": reference_id, "registered_dxf_xy": list(reference_xy),
         "residual_m": float(np.linalg.norm(np.asarray(plan_xy) - reference_xy - shift))}
        for name, role, plan_id, plan_xy, reference_id, reference_xy in controls
    ]
    assert max(r["residual_m"] for r in residuals) < 0.01

    reference_to_world = np.asarray(registration["cad_to_world_column_vector_matrix"])
    world_offset = np.asarray(registration["cad_to_world_translation_m"])
    frame = registration["world_to_face_local"]
    angle = np.deg2rad(frame["clockwise_degrees"])
    world_to_common = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    common_origin = np.asarray(frame["origin_world_xy_m"])
    common_vertices = ((native - shift) @ reference_to_world.T + world_offset - common_origin) @ world_to_common.T
    advance = common_vertices[[1, 2]].mean(axis=0) - common_vertices[[0, 3]].mean(axis=0)
    advance_angle = float(np.degrees(np.arctan2(advance[1], advance[0])))
    assert abs(advance_angle) < 2.0

    def common_to_design(xy):
        cad = (np.asarray(xy) @ world_to_common + common_origin - world_offset) @ reference_to_world
        return (cad + shift - plan_origin) @ plan_matrix

    np.testing.assert_allclose(common_to_design(common_vertices), vertices, atol=1e-6)
    plan = Polygon(vertices)
    assert plan.is_valid
    np.testing.assert_allclose(plan.area, design["plan_polygon_area_m2"], rtol=1e-6)
    older = {
        key: Polygon(common_to_design(outline.exterior.coords),
                     [common_to_design(ring.coords) for ring in outline.interiors])
        for key, outline in outlines.items()
    }
    assert all(outline.is_valid for outline in older.values())
    distances = {key: float(plan.distance(poly)) for key, poly in older.items()}
    label_6306 = np.asarray(design["orientation"]["neighbor_label"]["insert_xy_rounded"])
    assert ((label_6306 - plan_origin) @ plan_matrix)[1] > plan.centroid.y
    assert min(distances, key=distances.get) == "6306"
    return plan, older, {
        "translation_plan_minus_reference_cad_m": shift.tolist(),
        "fit": "Unit-scale translation from three borehole circle centres; three centres held out.",
        "controls": residuals,
        "interpretation": "CAD-to-CAD consistency. Field survey and microseismic accuracy remain unverified.",
        "advance_degrees_from_common_u": advance_angle,
        "design_axes": "U: opening to planned stop. V: transport toward rail. Origin: opening midpoint.",
        "opening_label_edge_distances_m": opening_distances,
        "transport_label_lane_distances_m": lane_distances,
        "plan_vertices_common_uv_m": common_vertices.tolist(),
        "neighbor_polygon_distance_m": distances,
        "neighbor_overlap_m2": {key: float(plan.intersection(poly).area) for key, poly in older.items()},
    }


def receiver_grid(polygon, older, step, face_id="6307"):
    """Generate the same seven transfer covariates in a cut-oriented design frame."""
    lo_u, lo_v, hi_u, hi_v = polygon.bounds
    length, width = hi_u - lo_u, hi_v - lo_v
    edge_u, edge_v = [
        np.arange(np.floor((lo - 300) / step) * step, np.ceil((hi + 300) / step) * step + step / 2, step)
        for lo, hi in ((lo_u, hi_u), (lo_v, hi_v))
    ]
    u, v = np.meshgrid((edge_u[:-1] + edge_u[1:]) / 2, (edge_v[:-1] + edge_v[1:]) / 2)
    centers = np.stack((u, v), axis=-1)
    distance = _signed_distance(polygon, centers)
    area = np.diff(edge_v)[:, None] * np.diff(edge_u)[None, :]
    base = area * (expit(-distance / 60) + 0.025)
    base /= base.sum()
    u_rel = np.clip((u - lo_u) / length, -.3, 1.3)
    v_rel = np.clip(0.5 + (v - (lo_v + hi_v) / 2) / width, -.6, 1.6)
    proximity = np.exp(-shapely.distance(shapely.union_all(older), shapely.points(centers)) / (.45 * width))
    features = np.stack((
        np.clip(distance / width, -.6, 1.3), np.exp(-np.abs(distance) / (.1 * width)),
        u_rel, np.abs(u_rel - .5), v_rel, np.abs(v_rel - .5), proximity,
    ), axis=-1)
    return {
        "face_id": face_id, "features": features.reshape(-1, len(FEATURES)), "log_base": np.log(base.ravel()),
        "edges": (edge_u, edge_v), "centers": (u, v), "shape": u.shape, "distance": distance,
    }


def _validate_receiver_features(reference_geometry, outlines, step):
    # 6305 also uses transport-to-rail +V and the same buffered map support.
    reference = reference_geometry["6305"]
    replica = receiver_grid(outlines["6305"], [outlines[f] for f in reference["older_faces"]], step, "6305")
    for name in ("features", "log_base"):
        np.testing.assert_allclose(replica[name], reference[name], rtol=0, atol=1e-12)
    for observed, expected in zip(replica["edges"], reference["edges"], strict=True):
        np.testing.assert_array_equal(observed, expected)


def _fit_donors(selection, geometry, plan_date):
    training, provenance = [], []
    for donor in FACES:
        cases = get_cases(donor, selection, RASTER_6304)
        dates = cases["day"].dropna()
        assert (dates < plan_date).all()
        if donor == "6304" and selection == "threshold_figure":
            assert cases["day"].isna().all()
        else:
            assert len(dates) == len(cases) and cases["energy_j"].gt(100_000).all()
        training.append({**feature_only(geometry[donor]), "event_indices": event_cells(cases, geometry[donor])})
        provenance.append({
            "donor": donor, "events": len(cases), "events_with_dates": len(dates),
            "first_dated_event": str(dates.min().date()) if len(dates) else None,
            "last_dated_event": str(dates.max().date()) if len(dates) else None,
            "event_ids": cases["event_id"].tolist(), "sources": sorted(cases["source"].unique()),
        })
    assert [train["face_id"] for train in training] == ["6303", "6304", "6305", "6306"]
    return fit_engineering(training, "ridge_loglinear"), provenance


def _mixture(base, prior, weight):
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError(f"Invalid frozen convex-pooling weight {weight}")
    for values in (base, prior):
        assert np.isfinite(values).all() and (values > 0).all()
        np.testing.assert_allclose(values.sum(), 1, rtol=0, atol=1e-12)
    mixed = (1 - weight) * base + weight * prior
    np.testing.assert_allclose(mixed.sum(), 1, rtol=0, atol=1e-12)
    return mixed


def _area_stats(mass, base, cells, step):
    ranked = np.sort(mass.ravel())[::-1]
    n80 = np.searchsorted(ranked.cumsum(), .8) + 1
    return {
        "conditional_mass_sum": float(mass.sum()),
        "total_variation_from_geometry": float(.5 * np.abs(mass - base).sum()),
        "inside_planned_outline_probability": float(mass[cells["distance"] <= 0].sum()),
        "mass_centroid_uv_m": [float((mass * c).sum()) for c in cells["centers"]],
        "top_ranked_80_percent_area_ha": float(n80 * step ** 2 / 10_000),
        "peak_probability_density_percent_per_ha": float(ranked[0] * 1_000_000 / step ** 2),
    }


def _plot(path, plan, older, cells, base, final, weight, step):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.8), layout="constrained")
    factor = 1_000_000 / step ** 2
    values = (base * factor, final * factor, (final - base) * factor)
    max_density = max(values[0].max(), values[1].max())
    max_shift = max(abs(values[2]).max(), .01)
    titles = ("6307 规划几何基线", f"跨面先验图（冻结权重 {weight:g}）", "跨面先验图减几何基线")
    for idx, ax in enumerate(axes):
        if idx == 2:
            shift_pic = ax.pcolormesh(*cells["edges"], values[idx], cmap="RdBu_r",
                                     norm=CenteredNorm(halfrange=max_shift), shading="flat")
        else:
            density_pic = ax.pcolormesh(*cells["edges"], values[idx], cmap="cividis",
                                       vmin=0, vmax=max_density, shading="flat")
        for polygon in older.values():
            ax.plot(*np.asarray(polygon.exterior.coords).T, color="0.58", linestyle="--", linewidth=1)
        ax.plot(*np.asarray(plan.exterior.coords).T, color="0.18" if idx == 2 else "white", linewidth=1.3)
        ax.set(xlim=[cells["edges"][0][0], cells["edges"][0][-1]],
               ylim=[cells["edges"][1][0], cells["edges"][1][-1]],
               xlabel="设计局部 U（m，沿推进方向）", title=titles[idx])
        ax.set_aspect("equal")
    axes[0].set_ylabel("设计局部 V（m，运顺至轨顺）")
    fig.colorbar(density_pic, ax=axes[:2], orientation="horizontal", shrink=.76,
                 label="条件位置密度（%/ha）", pad=.08)
    fig.colorbar(shift_pic, ax=axes[2], orientation="horizontal", shrink=.78,
                 label="条件位置密度差（百分点/ha）", pad=.08)
    fig.suptitle("6307 采前 D 级矿震条件位置场\n"
                 "给定制图域内有一次达到 100 kJ 的记录事件，规划轮廓外扩 300 m，虚线为邻面 CAD 参照",
                 fontsize=17)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def run(output, cold_receipt):
    design, registration = _read(DESIGN_6307), _read(CAD_REGISTRATION)
    raw_plan = ROOT / design["source"]["file"]
    assert _sha(raw_plan) == design["source"]["sha256"]
    assert _sha(REGISTERED_DRAWING) == registration["original_dxf_sha256"]
    plan_date = pd.Timestamp(design["source"]["native_last_save_local"]).tz_localize(None).normalize()
    cfg, outlines = _read(DOMAIN), load_outlines()
    step = cfg["xy_cell_m"]
    geometry = {face: make_geometry(face, outlines, cfg) for face in FACES}
    _validate_receiver_features(geometry, outlines, step)
    plan, older, cad = register_plan(design, registration, outlines)
    cells = receiver_grid(plan, list(older.values()), step)
    without_6306 = receiver_grid(plan, [polygon for key, polygon in older.items() if key != "6306"], step)
    base = np.exp(cells["log_base"]).reshape(cells["shape"])
    policy = _read(cold_receipt)
    assert policy["primary_selection"] == "threshold_figure"
    weights = {route: float(policy["routes"][route]["selected_weight"]) for route in SELECTIONS}
    assert float(policy["primary_weight"]) == weights["threshold_figure"]

    trials, arrays = {}, {"geometry_only": base}
    for selection in SELECTIONS:
        fitted, provenance = _fit_donors(selection, geometry, plan_date)
        direct = predict_engineering(feature_only(cells), fitted).reshape(cells["shape"])
        sensitivity = predict_engineering(feature_only(without_6306), fitted).reshape(cells["shape"])
        final = _mixture(base, direct, weights[selection])
        final_without = _mixture(base, sensitivity, weights[selection])
        arrays.update({f"{selection}_candidate": direct, f"{selection}_selected": final,
                       f"{selection}_change_from_geometry": final - base,
                       f"{selection}_without_6306_goaf_reference": final_without})
        trials[selection] = {
            "selected_weight": weights[selection], "donor_data": provenance, "fit": fitted,
            "selected": _area_stats(final, base, cells, step),
            "without_6306_goaf_reference": _area_stats(final_without, base, cells, step),
            "goaf_sensitivity_total_variation": float(.5 * np.abs(final_without - final).sum()),
        }

    arrays.update({"u_edges_m": cells["edges"][0], "v_edges_m": cells["edges"][1],
                   "planned_outline_uv_m": np.asarray(plan.exterior.coords)})
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "6307_D_级采前条件位置场.npz"
    figure = output / "6307_D_级采前条件位置图.png"
    np.savez_compressed(frozen, **arrays)
    _plot(figure, plan, older, cells, base, arrays["threshold_figure_selected"], weights["threshold_figure"], step)
    _write(output / "6307_D_级采前出图记录.json", {
        "recipient": "6307", "recipient_input": "2024 archived premining CAD only",
        "recipient_event_records_used": 0,
        "output": "Conditional grid mass of one D-grade event given occurrence in the design map extent.",
        "scope": "Post-catalog design application. No occurrence frequency, day probability, or observed 6307 accuracy.",
        "grid": {"step_m": step, "shape_v_u": list(cells["shape"]), "buffer_m": 300,
                 "support_uv_m": [[float(axis[0]), float(axis[-1])] for axis in cells["edges"]]},
        "threshold": "Nominal D grade ≥ 100 kJ. Exact-energy donor selection uses historical >100 kJ; "
                     "no threshold ties in the canonical 6306 XYZ analysis cohort. The 6304 map route has 36 "
                     "legible figure marks without individual dates or energy. The strict route uses its one verified case.",
        "reference_time": str(plan_date.date()), "fit_recipient_data_used": False,
        "reference_time_scope": "The date is the saved design snapshot and a cutoff on dated donor events. "
                                "The April 2024 supporting CAD is later and is used retrospectively. "
                                "The full input bundle is not asserted to have been available on the snapshot date.",
        "design_source": design["source"], "cad_alignment": cad,
        "geometry_size_context": {
            "design_nominal_length_m": design["length_m"], "design_nominal_width_m": design["nominal_width_m"],
            "donors_cad_bounding_box_width_length_m": {
                face: {"width_m": geo["width_m_in_shared_v"], "length_m": geo["length_m_in_shared_u"]}
                for face, geo in geometry.items()
            },
            "interpretation": "Covariates use normalized along-face coordinates; differences in face size and mining "
                              "context are still transfer uncertainties.",
        },
        "goaf_covariate": "Archived adjacent CAD outlines are plan-view proxy geometry, including the 6306 reference "
                          "extent with provisional closure. Both routes provide maps omitting this 6306 goaf proxy.",
        "weight_policy": {"source": str(cold_receipt), "sha256": _sha(cold_receipt),
                          "source_validation": "Donor-only 6303–6305 leave-one-workface-out selection. "
                                               "No blend weight selected on 6306 initial replay or 6307.",
                          "application": "With weight frozen, refit the conditional position correction using 6303–6306."},
        "geometry_only": _area_stats(base, base, cells, step), "routes": trials,
        "threshold_route_total_variation": float(.5 * np.abs(arrays["threshold_figure_selected"]
                                                            - arrays["verified_threshold_selected"]).sum()),
        "inputs_sha256": {str(path): _sha(path) for path in (
            raw_plan, DESIGN_6307, REGISTERED_DRAWING, CAD_REGISTRATION, DOMAIN, OUTLINES, OUTLINE_6303,
            HISTORICAL, RASTER_6304, PROJECT / "data/source/events_local.csv",
            PROJECT / "data/source/manifest.json", Path(__file__),
            Path(__file__).with_name("donor_only_transfer.py"), Path(__file__).with_name("four_fold_replay.py"),
            Path(__file__).with_name("four_fold_model.py"),
        )},
        "outputs_sha256": {path.name: _sha(path) for path in (frozen, figure)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RESULTS / "6307")
    parser.add_argument("--cold-receipt", type=Path, default=RESULTS / "cold_start/selection.json")
    args = parser.parse_args()
    run(args.out, args.cold_receipt)
