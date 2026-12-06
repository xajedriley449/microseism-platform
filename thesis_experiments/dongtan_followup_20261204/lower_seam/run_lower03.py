"""Frozen upper-seam transfer into the 63下03 design corridor."""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import ezdxf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from shapely import union_all
from shapely.geometry import LineString, Point, Polygon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRANSFER = HERE.parent / "transfer"
sys.path.insert(0, str(TRANSFER))
from run_transfer import (event_cells, front_factors, normalized_mixture,
                          receiver_grid, receiver_maps, summarize)
from four_fold_replay import CAD_REGISTRATION, load_outlines, _top_hits
from donor_only_transfer import DESIGN_6307, _read, _sha, _write

FITS = TRANSFER / "results/frozen_chronological_fits.json"
PREMINING = TRANSFER / "results/6307_stage_maps.json"
INPUTS = ROOT / "all_data/东滩"
REPORT = Path(
    "D:/Backup/xwechat_files/wxid_6ulvwxffy86j22_a347/msg/file/2026-11/"
    "东滩煤矿63下03工作面采空区微震事件情况统计(2026.10.14).xlsx"
)
CATALOG = INPUTS / "63下03工作面2025-11-05至2026-12-04.xls"
APRIL = ROOT / ("chazhi_6306_new2/data/raw/materials/1.地质和开采技术资料/"
                "1.地质和开采技术资料/1.矿井基本情况、采掘工程平面图/"
                "东滩煤矿2024年4月采掘工程平面图.dxf")
PLAN_POLYGONS = ("2ED47", "3CED3", "2ED5A", "3C432")
CAD_LANES = {"track": "2ED5A", "transport": "2ED7A"}
CAD_CONSOLE = Path("E:/Program Files/Autodesk/AutoCAD 2026/accoreconsole.exe")


def chain(text):
    match = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*m", str(text))
    return float(match.group(1)) if match else np.nan


def matched_events():
    with CATALOG.open("rb") as stream:
        catalogue = pd.read_excel(stream, engine="openpyxl")
    catalogue["catalogue_row"] = np.arange(len(catalogue)) + 2
    catalogue["event_time"] = pd.to_datetime(
        catalogue["Data"].dt.strftime("%Y-%m-%d") + " " + catalogue["CZAS"].astype(str))
    catalogue = catalogue[catalogue["ENERGIA"].ge(100_000)].rename(
        columns={"X": "world_x_m", "Y": "world_y_m", "Z": "catalogue_z_m", "ENERGIA": "energy_j"})
    assert catalogue["event_time"].is_unique and len(catalogue) == 36
    sheet = load_workbook(REPORT, read_only=True, data_only=True).active
    rows = []
    for excel_row, record in enumerate(sheet.iter_rows(min_row=4, values_only=True), start=4):
        row_id, day, hour, behind, side, vertical, energy, advance = record[:8]
        if not isinstance(day, pd.Timestamp) and not hasattr(day, "strftime"):
            continue
        rows.append({
            "event_id": f"lower03:{int(row_id)}",
            "report_row": excel_row,
            "report_time": pd.Timestamp(f"{day:%Y-%m-%d} {hour}"),
            "report_front_text": behind,
            "report_lane_text": side,
            "report_top_text": vertical,
            "report_energy_j": float(energy),
            "event_day_advance_m": float(advance),
            "report_behind_front_m": chain(behind) * (-1 if "前" in str(behind) else 1),
            "report_lane_distance_m": chain(side),
            "report_above_roof_m": chain(vertical) * (-1 if "下" in str(vertical) else 1),
        })
    joined = pd.DataFrame(rows).merge(catalogue, how="cross")
    joined["time_delta_s"] = (joined["event_time"] - joined["report_time"]).dt.total_seconds()
    joined["energy_delta_fraction"] = (joined["energy_j"] - joined["report_energy_j"]) / joined["energy_j"]
    matched = joined[joined["time_delta_s"].abs().le(90) &
                     joined["energy_delta_fraction"].abs().le(0.01)].copy()
    assert len(matched) == matched["event_id"].nunique() == matched["event_time"].nunique() == len(rows) == 36
    assert matched[["report_behind_front_m", "report_lane_distance_m", "report_above_roof_m"]].notna().all().all()
    matched["day"] = matched["event_time"].dt.normalize()
    return matched.sort_values("day")


def establish_geometry(plan_path):
    reg = _read(CAD_REGISTRATION)
    assert _sha(APRIL) == reg["original_dxf_sha256"]
    plan_info = _read(DESIGN_6307)
    archived_dwg = ROOT / plan_info["source"]["file"]
    assert _sha(archived_dwg) == plan_info["source"]["sha256"]
    archived = ezdxf.readfile(plan_path)
    april = ezdxf.readfile(APRIL)
    alignment = _read(PREMINING)["alignment"]
    shift = np.asarray(alignment["translation_plan_minus_reference_cad_m"])
    for row in alignment["controls"]:
        saved = archived.entitydb[row["plan_handle"]]
        reference = april.entitydb[row["registered_dxf_handle"]]
        delta = np.asarray(saved.dxf.center)[:2] - np.asarray(reference.dxf.center)[:2]
        np.testing.assert_allclose(delta, shift, atol=1e-5, rtol=0)
    common_origin = np.asarray(reg["world_to_face_local"]["origin_world_xy_m"])
    angle = np.deg2rad(reg["world_to_face_local"]["clockwise_degrees"])
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    cad_to_world = np.asarray(reg["cad_to_world_column_vector_matrix"])
    translation = np.asarray(reg["cad_to_world_translation_m"])

    def local_world(xy):
        return (np.asarray(xy) - common_origin) @ rotation

    def local_cad(xy, plan_shift=0):
        return local_world((np.asarray(xy) - plan_shift) @ cad_to_world.T + translation)

    def local_of_entity(entity):
        return local_cad(entity.get_points("xy"))

    closure = {}
    pieces = {}
    for ident in PLAN_POLYGONS:
        entity = archived.entitydb[ident]
        assert entity.dxftype() == "LWPOLYLINE" and entity.closed
        polygon = Polygon(local_cad(entity.get_points("xy"), shift))
        assert polygon.is_valid and polygon.area > 25_000
        pieces[ident] = polygon
        closure[ident] = list(polygon.exterior.coords)
    primary_label = archived.entitydb["3C341"]
    label = local_cad(np.asarray(primary_label.dxf.insert)[:2], shift)
    assert "63下03工作面" in primary_label.plain_text() and pieces["2ED5A"].covers(Point(label))

    lane_u, lane_v = {}, {}
    for name, handle in CAD_LANES.items():
        entity = april.entitydb[handle]
        assert entity.dxf.layer == "3下煤巷"
        lane_u[name] = local_of_entity(entity)
        lane_v[name] = float(lane_u[name][:, 1].mean())
    assert 300 < lane_v["track"] - lane_v["transport"] < 360
    label_proof = {}
    for name, handles in {"track": ("20221", "20222", "20223"),
                          "transport": ("1FB55", "1FB56", "1FB57"),
                          "cut": ("2058A", "2058B", "2058C")}.items():
        texts = [april.entitydb[h].dxf.text for h in handles]
        assert texts[0:2] == ["63", "下"] and "03" in texts[2]
        label_proof[name] = {"handles": handles, "text": "".join(texts)}
    cut_points = np.asarray(pieces["2ED47"].exterior.coords)[:-1]
    cut_endpoint_midpoint = float(np.sort(cut_points[:, 0])[:2].mean())
    lane_extent = {key: float(v[:, 0].max()) for key, v in lane_u.items()}
    main = union_all(list(pieces.values())).convex_hull
    assert .85 < sum(p.area for p in pieces.values()) / main.area < 1
    scenario_polygons = {
        "design_envelope": main,
        "short_design_envelope": union_all(list(pieces.values())[:3]).convex_hull,
    }
    return scenario_polygons, lane_v, cut_endpoint_midpoint, local_world, {
        "design_source": str(archived_dwg), "plan_dxf": str(plan_path), "plan_dxf_sha256": _sha(plan_path),
        "design_plan_label_handle": primary_label.dxf.handle,
        "design_plan_label": primary_label.plain_text(),
        "design_component_vertices_common_uv_m": closure, "label_common_uv_m": label.tolist(),
        "april_lower_lane_handles": CAD_LANES,
        "april_lower_lane_common_uv_m": {k: v.tolist() for k, v in lane_u.items()},
        "april_lower_label_checks": label_proof, "april_lane_u_end_m": lane_extent,
        "cut_origin_common_u_m": cut_endpoint_midpoint,
        "alignment_controls": alignment["controls"],
        "geometry_scope": "The 2ED5A phase contains the 63下03 label. Four adjacent closed design phases bounded by independently labelled April corridors provide a design envelope. Their outer edges are not surveyed as-built stope limits.",
    }


def score_rows(events, geometry, fit, weights, lane_v, front_m, scope):
    indices = event_cells(events, geometry)
    maps = receiver_maps(geometry, fit)
    rows = []
    for mode in ("static", "matched_front"):
        caches = {}
        for location, (row, cell) in enumerate(zip(events.to_dict("records"), indices, strict=True)):
            front = None if mode == "static" else float(front_m[location])
            if front not in caches:
                factor = (None if front is None else
                          front_factors(geometry, front, front, lane_v["transport"], lane_v["track"]))
                variants = {"geometry": ("D", 0.0)}
                for arm in ("D", "D_plus_C"):
                    variants[f"{arm}_selected"] = (arm, weights[mode][arm])
                    variants[f"{arm}_full"] = (arm, 1.0)
                caches[front] = {
                    key: normalized_mixture(maps, arm, weight, factor)
                    for key, (arm, weight) in variants.items()
                }
            result = {"scope": scope, "face": "63下03", "family": mode,
                      "event_id": row["event_id"], "day": row["day"],
                      "advance_at_event_m": row["event_day_advance_m"], "front_common_u_m": front,
                      "event_u_m": row["u_m"], "event_v_m": row["v_m"]}
            for key, mass in caches[front].items():
                result[f"{key}_nll"] = -np.log(mass[cell])
                result[f"{key}_hit"] = _top_hits(mass, np.array([cell]), .2)[0]
            rows.append(result)
    return pd.DataFrame(rows)


def plot_audit(path, events, polygon, lane_v, cut_u):
    plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    _, ax = plt.subplots(figsize=(11, 4.3))
    ax.plot(*np.asarray(polygon.exterior.coords).T, lw=1.8, color="#27274B", label="接续图设计包络")
    for i, v in enumerate(lane_v.values()):
        ax.axhline(v, lw=1, color="#6D7B93", linestyle="--", label="4 月采掘图巷道" if i == 0 else None)
    ax.axvline(cut_u, color="#6D7B93", lw=1, linestyle=":")
    scatter = ax.scatter(events["u_m"], events["v_m"], c=events["event_day_advance_m"],
                         cmap="viridis", s=29, label="目录中的 36 起 D 级事件", zorder=3)
    ax.figure.colorbar(scatter, ax=ax, label="事件日台账累计进尺（m）")
    ax.legend(frameon=False, loc="upper left")
    ax.set(xlabel="已统一的推进向 U（m）", ylabel="横向 V（m）", title="63下03 设计几何与冻结评价事件",
           aspect="equal", ylim=(350, 940))
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=170)
    plt.close(ax.figure)


def run(plan_dxf, output):
    output.mkdir(parents=True, exist_ok=True)
    polygons, lanes, cut, transform, geometry_audit = establish_geometry(plan_dxf)
    matched = matched_events()
    matched[["u_m", "v_m"]] = transform(matched[["world_x_m", "world_y_m"]])
    front = cut + matched["event_day_advance_m"].to_numpy()
    matched["geometric_behind_front_m"] = front - matched["u_m"]
    matched["behind_residual_m"] = matched["geometric_behind_front_m"] - matched["report_behind_front_m"]
    lane_values = np.where(matched["report_lane_text"].str.contains("轨顺"), lanes["track"], lanes["transport"])
    assert matched["report_lane_text"].str.contains("轨顺|运顺").all()
    matched["geometric_lane_distance_m"] = np.abs(matched["v_m"] - lane_values)
    matched["lane_residual_m"] = matched["geometric_lane_distance_m"] - matched["report_lane_distance_m"]
    matched["in_primary_design_envelope"] = [polygons["design_envelope"].covers(Point(*point))
                                             for point in matched[["u_m", "v_m"]].to_numpy()]
    matched.to_csv(output / "matched_events.csv", index=False, encoding="utf-8-sig")
    weight = _read(FITS)["all_donors"]["weights"]
    upper4 = _read(PREMINING)["training"]
    upper3 = _read(FITS)["all_donors"]["fit"]
    assert [x["face_id"] for x in upper4["D"]["donors"]] == ["6303", "6304", "6305", "6306"]
    scores = []
    for outline_name, polygon in polygons.items():
        for old_mode in ("same_seam_empty", "upper_goaf_projection"):
            upper = list(load_outlines().values())
            geometry = receiver_grid(polygon, upper, 5, "63下03")
            if old_mode == "same_seam_empty":
                geometry["features"][:, -1] = 0
            for donor_name, fitted in (("upper4", upper4), ("upper3", upper3)):
                scope = f"{outline_name}:{old_mode}:{donor_name}"
                scores.append(score_rows(matched, geometry, fitted, weight, lanes, front, scope))
    detail = pd.concat(scores, ignore_index=True)
    errors = matched.set_index("event_id")["behind_residual_m"]
    checked = detail.loc[detail["scope"].eq("design_envelope:same_seam_empty:upper4") &
                         detail["event_id"].map(errors).abs().le(30)].copy()
    assert checked["event_id"].nunique() == 35
    checked["scope"] += ":behind_error_le30"
    detail = pd.concat([detail, checked], ignore_index=True)
    detail.to_csv(output / "paired_events.csv", index=False, encoding="utf-8-sig")
    summary = summarize(detail)
    summary.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    plot_audit(output / "63下03_设计与事件.png", matched, polygons["design_envelope"], lanes, cut)
    after = np.abs(matched["behind_residual_m"])
    lane_after = np.abs(matched["lane_residual_m"])
    _write(output / "audit.json", {
        "scope": "External frozen conditional XY location scoring for the selected 36 D-grade goaf cases (采空区) at realized, reported event-day advance. This is a conditional case replay in a design corridor; continuous monitoring coverage and as-built geometry are unknown.",
        "fitting_during_run": False, "held_out_face": "63下03", "onset_control": "April 2024 CAD design, never outcome-calibrated",
        "primary_variant": "design_envelope:same_seam_empty:upper4",
        "reference_frame": geometry_audit,
        "phase_variants": "First three slice hull checks uncertain eastern end; keep event coordinate, lane and cut origin identical",
        "goaf_variants": "Designated 3下 first panel; zero same-seam older-goaf proximity in main run. Upper-seam mapped polygons are a sensitivity proxy only.",
        "events": len(matched), "event_days": int(matched["day"].nunique()),
        "absolute_time_difference_median_s": float(matched["time_delta_s"].abs().median()),
        "absolute_time_difference_max_s": float(matched["time_delta_s"].abs().max()),
        "absolute_energy_difference_max_fraction": float(matched["energy_delta_fraction"].abs().max()),
        "event_day_advance_range_m": [float(matched["event_day_advance_m"].min()), float(matched["event_day_advance_m"].max())],
        "absolute_behind_residual_median_m": float(after.median()),
        "absolute_behind_residual_maximum_m": float(after.max()),
        "outlier_sensitivity_scope": "Primary results retain every case. Separate quality recheck restricts the absolute CAD-versus-reported behind-front discrepancy to 30 m.",
        "absolute_lane_residual_median_m": float(lane_after.median()),
        "absolute_lane_residual_maximum_m": float(lane_after.max()),
        "within_primary_design_envelope": int(matched["in_primary_design_envelope"].sum()),
        "source_sha256": {str(x): _sha(x) for x in (CATALOG, REPORT, APRIL, FITS, PREMINING, CAD_REGISTRATION)},
    })
    print(summary.query("scope=='design_envelope:same_seam_empty:upper4'").to_string(index=False))


def run_from_archived_dwg(console, output):
    receipt = _read(DESIGN_6307)["source"]
    source = ROOT / receipt["file"]
    assert _sha(source) == receipt["sha256"]
    with TemporaryDirectory(prefix="dongtan-lower03-plan-") as raw_dir:
        directory = Path(raw_dir)
        working_dwg = directory / "plan.dwg"
        exported_dxf = directory / "plan.dxf"
        script = directory / "extract.scr"
        shutil.copyfile(source, working_dwg)
        commands = ('(setvar "FILEDIA" 0)\n_.DXFOUT\n'
                    f'"{exported_dxf.as_posix()}"\n\n_.QUIT\n_N\n\n')
        script.write_text(commands, encoding="ascii")
        result = subprocess.run(
            [str(console), "/i", str(working_dwg), "/s", str(script), "/l", "en-US"],
            cwd=directory, capture_output=True, timeout=180, check=False
        )
        if result.returncode or not exported_dxf.is_file():
            raise RuntimeError(f"AutoCAD could not export the archived plan, exit {result.returncode}: "
                               f"{result.stdout.decode('utf-16le', errors='replace')[-1000:]}")
        run(exported_dxf, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan-dxf", type=Path, help="Use an existing verified DXF instead of exporting the archived DWG.")
    cli.add_argument("--cad-console", type=Path, default=CAD_CONSOLE)
    cli.add_argument("--output", type=Path, default=HERE / "results")
    args = cli.parse_args()
    if args.plan_dxf is None:
        run_from_archived_dwg(args.cad_console, args.output.resolve())
    else:
        run(args.plan_dxf.resolve(), args.output.resolve())
