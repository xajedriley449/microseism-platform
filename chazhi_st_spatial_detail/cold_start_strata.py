"""Audit prelaunch geology separately from the catalogues used for scoring."""

from datetime import date
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, cKDTree

from cold_start_plan import make_target_spec


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE / "next_experiments/cold_start_extension/strata"
STRATA_6306 = ROOT / "chazhi_st_geology_graph/artifacts/strata"
CHRONOLOGY_6306 = ROOT / "chazhi_st_geology_graph/v2_dated_geometry/geo_chronology_evidence.json"
STRATA_1208 = ROOT / "chazhi_6306_new6/data/external/shilawusu_1208/geology"
REGISTRATION_1208 = ROOT / "chazhi_1208_new6/data/source/cad_registration.json"
ZHAOLOU_FILES = ROOT / "chazhi_environment_contribution/inputs"
ZHAOLOU_FRAMES = ROOT / "chazhi_st_four_face_engineering/zhaolou_frames.json"
ZHAOLOU_MAP = ROOT / "chazhi_7303-llm/data/赵楼/赵楼煤矿7月份3煤采工图（5000）23.7.31(1).dwg"
ZHAOLOU_REPORTS = Path("D:/workspace/python/zhaolou_vae_lstm/input/7304_data/7304资料/评价设计")
AVAILABILITY_2023_MAP = "2023-08-02"
POINT_RADIUS_M = 350.


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def core_dates(path):
    with ZipFile(path) as document:
        core = ElementTree.fromstring(document.read("docProps/core.xml"))
    tags = {entry.tag.split("}")[-1]: entry.text for entry in core}
    return {key: tags.get(key) for key in ("created", "modified")}


def local_points(points, origin, axes):
    return (points - np.asarray(origin)) @ np.asarray(axes)


def point_frame_audit(name, points):
    spec = make_target_spec(SimpleNamespace(name=name, dates=np.array(["2026-01-01"])))
    x, y = ((edges[:-1] + edges[1:]) / 2 for edges in spec.edges)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    x0, x1, y0, y1 = spec.panel_bounds
    panel = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
    centers = np.column_stack((xx.ravel(), yy.ravel()))
    nearby = cKDTree(points).query(centers)[0] <= POINT_RADIUS_M
    if len(points) >= 3:
        hull = Delaunay(points).find_simplex(centers) >= 0
    else:
        hull = np.zeros(len(centers), dtype=bool)
    support = (nearby & hull).reshape(panel.shape)
    in_panel = ((points[:, 0] >= x0) & (points[:, 0] <= x1) &
                (points[:, 1] >= y0) & (points[:, 1] <= y1))
    return {"design_grid_xy_cells": len(centers), "design_panel_xy_cells": int(panel.sum()),
            "anchor_planar_points": len(points), "anchors_inside_design_panel": int(in_panel.sum()),
            "design_grid_convex_hull_within_350m_xy_share": float(support.mean()),
            "design_panel_convex_hull_within_350m_xy_share": float(support[panel].mean()),
            "geometric_support_only": True}


def evidence_6306():
    anchors = pd.read_csv(STRATA_6306 / "coal_roof_anchors.csv")
    summary = read_json(STRATA_6306 / "roof_summary.json")
    return {"face": "6306", **point_frame_audit("6306", anchors[["x_m", "y_m"]].to_numpy()),
            "target_kind": "3上煤钻孔记录的煤层厚度，附条件煤顶高程",
            "known_time_evidence": [str(anchors.completion_date_bjt.min()), str(anchors.completion_date_bjt.max())],
            "point_coal_thickness_m": [float(anchors.coal_thickness_m.min()), float(anchors.coal_thickness_m.max())],
            "point_conditional_roof_elevation_m": summary["anchor_roof_range_m"],
            "coal_roof_unmasked_leave_one_hole_out_rmse_m": summary["holdout_idw_rmse_m_unmasked"],
            "coal_roof_loo_passing_hull_and_radius": summary["holdout_passing_hull_and_radius"],
            "lithology": "8 份原始柱状，7 孔达 3上煤。2019 年 6D2 岩芯重度/岩性与局部埋深另有原件。",
            "burial": "煤顶孔深是直孔近似。6D2 独立报告记录孔口 +48.7 m 和煤顶埋深 723.82 m。",
            "spatial_admission": "已知点位、但发放时间与井下共用高程基准待核对。横向覆盖和层位误差不足以把未约束区当作已观测地层。",
            "sources": [str(CHRONOLOGY_6306), str(STRATA_6306 / 'coal_roof_anchors.csv'),
                        str(STRATA_6306 / "roof_leave_one_hole_out.csv"),
                        str(ROOT / "chazhi_environment_contribution/results_z_qt/overburden/覆岩资料与敏感性.md")]}


def evidence_1208():
    inventory = read_json(STRATA_1208 / "geology_inventory.json")
    archive = inventory["borehole_archive"]
    candidate = archive["near_face_candidates"]["map_and_report_candidate"]
    sample = pd.read_csv(STRATA_1208 / "1208_candidate_boreholes.csv")
    frame = read_json(REGISTRATION_1208)["cad_to_workface"]
    other_xy = local_points(sample[["map_wcs_easting_m", "map_wcs_northing_m"]].to_numpy(),
                            frame["origin_xy_m"], np.asarray(frame["column_vector_matrix"]).T)
    points = np.vstack((other_xy, candidate["face_local_xy_m"]))
    return {"face": "1208", **point_frame_audit("1208", points),
            "target_kind": "工作面综合柱状和局部 2-2上/2-2中煤钻孔剖面",
            "known_time_evidence": "2019-12 回采。四孔平面复核用 2020-04 图，K47 分层剖面后期图件和 2023 报告；原孔的精确分发日期未核。",
            "typical_panel_column_layers": inventory["verified_workface_column"]["rows"],
            "native_archive_named_holes": archive["named_holes"],
            "K47_local_xy_m": candidate["face_local_xy_m"],
            "K47_2_2_upper_coal_thickness_m": candidate["report_tables_3_7_1_and_3_7_2"]["2-2上"]["coal_thickness_m"],
            "K47_drawn_lithology_intervals": candidate["section_lithology_profile"]["extraction"]["outline_intervals"],
            "lithology": "23 层代表性工作面柱状图。K47 的 68 层位区间来自单条剖面，采前验证和同基准 Z 未闭合。",
            "burial": "局部柱状和报告地质层位有据，缺一面全域的同基准地面与煤顶高程差面。",
            "spatial_admission": "4 个近面孔均位于勘查临时走廊同侧。合计 5 个图面点位的几何范围只表示定位，无法当作 5 份已经统一解译的地层剖面。",
            "sources": [str(STRATA_1208 / "geology_inventory.json"),
                        str(STRATA_1208 / "1208_candidate_boreholes.csv"), str(REGISTRATION_1208)]}


def evidence_zhaolou(name):
    boreholes = pd.read_csv(ZHAOLOU_FILES / "zhaolou_borehole_mine_map_anchors.csv", dtype={"workface": str})
    row = boreholes.loc[boreholes.workface.eq(name)].iloc[0]
    report = ZHAOLOU_REPORTS / f"赵楼煤矿{name}工作面冲击危险性评价（修编）.docx"
    dates = core_dates(report)
    basis = read_json(ZHAOLOU_FRAMES)[name]
    points = local_points(np.array([[row.nominal_collar_mine_x, row.nominal_collar_mine_y]]),
                          basis["origin_cad_xy"], basis["local_axes_cad_columns"])
    published_prelaunch = name == "7304" and date.fromisoformat(dates["modified"][:10]) < date(2024, 6, 19)
    return {"face": name, **point_frame_audit(name, points),
            "target_kind": "单孔煤厚和顶板岩性剖面，另有矿图底板等高线",
            "known_time_evidence": {"native_mine_map_saved_day": AVAILABILITY_2023_MAP,
                                    "assessment_saved_file_core_metadata": dates,
                                    "saved_assessment_prelaunch_for_this_face": published_prelaunch},
            "point_borehole": row.borehole, "point_local_xy_m": points[0].tolist(),
            "point_3upper_coal_thickness_m": float(row.cao3upper_map_thick_m),
            "point_cao3upper_map_elevation_label_m": float(row.cao3upper_map_elev_m),
            "point_collared_elevation_label_m": float(row.collar_elev_text_m),
            "lithology": "报告列有 ZS-8 分层柱和顶板关键层。采面煤层存在分岔、夹矸和局部变薄。" if name == "7303" else
            "报告列有 9-5 分层柱和两条顶板关键层。采面煤层存在分岔、夹矸和局部变薄。",
            "burial": "矿图底板（煤层物理面）和孔口高程各有标注。二者之差不是已验证的煤顶覆岩厚度。",
            "spatial_admission": "同一煤层名称附近的矿图底板线需逐条核对标注。顶板和煤厚目前各一处标准孔，无法跨全域插值。",
            "sources": [str(report), str(ZHAOLOU_MAP), str(ZHAOLOU_FRAMES),
                        str(ZHAOLOU_FILES / "zhaolou_borehole_mine_map_anchors.csv"),
                        str(ZHAOLOU_FILES / "zhaolou_named_borehole_roof_profiles.csv")]}


def audit():
    rows = [evidence_6306(), evidence_1208(), *(evidence_zhaolou(name) for name in ("7303", "7304"))]
    fields = ["face", "anchor_planar_points", "anchors_inside_design_panel", "design_grid_xy_cells", "design_panel_xy_cells",
              "design_grid_convex_hull_within_350m_xy_share", "design_panel_convex_hull_within_350m_xy_share", "target_kind"]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=fields).to_csv(OUTPUT / "anchor_geometric_coverage.csv", index=False)
    metadata = {"target_roles": "Layer inventory only. No earthquake catalogue is read to choose or evaluate geologic coverage.",
                "coverage_definition": "Fixed independent nominal 5 m grid. Counts check only XY anchor convex hull and <=350 m nearest distance. These are geometry limits rather than proof of interpolated layer quality.",
                "full_four_face_layer_eligible": False,
                "strict_spatial_roof_lithology_seam_or_burial_ablation_eligible": False,
                "reason": "No common spatially validated, chronologically compatible target/donor roof, seam thickness, lithology or burial layer. Floor contour sensitivity must be identified separately.",
                "faces": rows}
    (OUTPUT / "prelaunch_strata_availability.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows, columns=fields[:3] + fields[-2:-1]).to_string(index=False))


if __name__ == "__main__":
    audit()
