import argparse
import datetime as dt
import html
import json
from pathlib import Path
import traceback
import zipfile

import numpy as np
import pandas as pd

from . import __version__
from .catalog import load_catalog, add_bands
from .geology import prepare_geology
from .geometry import to_local, to_world, validate_polygon, polygon_contains, define_grid, assign_voxels, sparse_daily_fields
from .io import read_table, template_table, sha256, write_json
from .plots import make_plots


def old_rotation_check(events, path, config, output):
    if not path.exists():
        return {"status": "MISSING_OPTIONAL_REFERENCE"}
    old, _ = read_table(path)
    old.columns = [str(c).strip().lower() for c in old.columns]
    if not set(["x", "y", "z", "e", "t"]).issubset(old.columns):
        return {"status": "UNSUPPORTED_REFERENCE_COLUMNS", "columns": list(old.columns)}
    old = old[["x", "y", "z", "e", "t"]].apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(old.to_numpy()).all(axis=1)
    invalid_rows = int(invalid.sum())
    duplicate_rows = int(old.loc[~invalid].duplicated().sum())
    old = old.loc[~invalid].drop_duplicates().reset_index(drop=True)
    # Historical t is integer elapsed seconds from the earliest event, not Unix time.
    elapsed = np.floor((events.timestamp - events.timestamp.min()).dt.total_seconds()).astype(np.int64)
    expected = events[["local_x_m", "local_y_m", "z_m"]].to_numpy().copy()
    expected[:, :2] += config["transform"]["origin_world_xy_m"]
    buckets = {t: g.index.to_numpy() for t, g in old.groupby("t")}
    used, records = set(), []
    for i, row in events.iterrows():
        options = [j for j in buckets.get(elapsed.iloc[i], []) if j not in used and np.isclose(old.at[j, "e"], row.energy_j, rtol=1e-9, atol=1e-8)]
        if not options:
            records.append({"event_id": row.event_id, "status": "NO_MATCH", "max_abs_error_m": np.nan})
            continue
        errors = np.max(np.abs(old.loc[options, ["x", "y", "z"]].to_numpy() - expected[i]), axis=1)
        k = int(np.argmin(errors)); j = options[k]; used.add(j)
        err = float(errors[k])
        records.append({"event_id": row.event_id, "status": "MATCH" if err <= config["geometry"]["old_rotated_tolerance_m"] else "COORDINATE_MISMATCH", "max_abs_error_m": err})
    frame = pd.DataFrame(records)
    frame.to_csv(output / "old_rotation_comparison.csv", index=False, encoding="utf-8-sig")
    maximum = frame.max_abs_error_m.max()
    bad = int((frame.status != "MATCH").sum())
    return {"status": "CONSISTENT_WITH_LEGACY" if bad == 0 and len(used) == len(old) and invalid_rows == 0 else "REVIEW_REQUIRED",
            "matched": int((frame.status == "MATCH").sum()), "unmatched_or_mismatched_new": bad,
            "unused_old_unique_rows": len(old) - len(used), "old_invalid_rows": invalid_rows, "old_duplicate_rows": duplicate_rows,
            "max_abs_error_m": float(maximum) if pd.notna(maximum) else None,
            "note": "仅验证新旧变换一致，不证明其与真实CAD坐标一致"}


def control_and_face(root, config, events, output):
    cfg = config["geometry"]
    control = template_table(root, cfg["control_points"], ["point_id", "world_x_m", "world_y_m", "expected_local_x_m", "expected_local_y_m", "source"])
    if len(control):
        coords = control[["world_x_m", "world_y_m", "expected_local_x_m", "expected_local_y_m"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.isfinite(coords).all() or control.source.isna().any() or control.point_id.duplicated().any():
            raise ValueError("控制点坐标、编号或来源非法")
        residual = to_local(coords[:, :2], config["transform"]) - coords[:, 2:]
        control["residual_x_m"], control["residual_y_m"] = residual[:, 0], residual[:, 1]
        control["residual_distance_m"] = np.linalg.norm(residual, axis=1)
        noncollinear = len(control) >= 3 and np.linalg.matrix_rank(coords[:, :2] - coords[0, :2], tol=1e-5) == 2
        cp_ok = bool(noncollinear and control.residual_distance_m.max() <= cfg["control_tolerance_m"])
        max_error = float(control.residual_distance_m.max())
    else:
        cp_ok, max_error = False, None
    control.to_csv(output / "control_point_residuals.csv", index=False, encoding="utf-8-sig")
    face = template_table(root, cfg["face_polygon"], ["vertex_order", "world_x_m", "world_y_m", "source"])
    polygon = None
    report = {"control_point_count": len(control), "control_points_pass": cp_ok, "max_residual_m": max_error,
              "face_polygon_supplied": bool(len(face)), "face_survey_verified": cfg["face_survey_verified"],
              "outside_supplied_face_xy": None, "high_energy_outside_supplied_face_xy": None}
    if len(face):
        face["vertex_order"] = pd.to_numeric(face.vertex_order, errors="raise")
        if face.vertex_order.duplicated().any() or face.source.isna().any():
            raise ValueError("工作面多边形顶点序号重复或缺少来源")
        face = face.sort_values("vertex_order")
        polygon = validate_polygon(to_local(face[["world_x_m", "world_y_m"]].to_numpy(float), config["transform"]))
        inside = polygon_contains(events[["local_x_m", "local_y_m"]].to_numpy(), polygon)
        events["inside_supplied_face_xy"] = inside
        report.update(outside_supplied_face_xy=int((~inside).sum()), high_energy_outside_supplied_face_xy=int(((~inside) & (events.energy_band == 3)).sum()))
        pd.DataFrame(polygon, columns=["local_x_m", "local_y_m"]).to_csv(output / "face_polygon_local.csv", index=False, encoding="utf-8-sig")
    else:
        events["inside_supplied_face_xy"] = pd.NA
    return report, polygon


def write_report(output, summary):
    c, d, g = summary["catalog"], summary["domain"], summary["geology"]
    rows = [("目录原始行数", c["source_rows"]), ("有效唯一事件", c["valid_unique_events"]), ("隔离的异常行", c["rejected_rows"]),
            ("完全重复行（另存待核）", c["exact_duplicate_rows"]), ("E≥10⁵ J事件", summary["high_energy_events"]),
            ("研究网格外事件", d["outside_events"]), ("研究网格外高能事件", d["outside_high_energy"]),
            ("工作面多边形外事件", summary["alignment"]["outside_supplied_face_xy"]),
            ("三维网格规模X/Y/Z", summary["grid"]["shape_xyz"]), ("三维网格边长（米）", summary["grid"]["cell_size_xyz_m"]),
            ("同日同体素同能级合并组数", summary["aggregation"]["multiple_event_groups"]),
            ("其中高能组合并组数", summary["aggregation"]["high_energy_multiple_event_groups"]),
            ("地质接入状态", g["status"]), ("地质未知体积比例", f"{g['unknown_volume_fraction']:.2%}")]
    table = "".join(f"<tr><td>{html.escape(k)}</td><td>{html.escape(str(v) if v is not None else '未知：未提供已配准边界')}</td></tr>" for k, v in rows)
    pending = "".join(f"<li>{html.escape(x)}</li>" for x in summary["pending"])
    links = "".join(f'<li><a href="{p.name}">{p.name}</a></li>' for p in sorted(output.iterdir()) if p.suffix in {".csv", ".json"})
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>6306 新项目空间基础审计</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1150px;margin:32px auto;padding:0 20px;color:#213547;line-height:1.7}}table{{border-collapse:collapse;width:100%}}td{{border-bottom:1px solid #dde3e8;padding:8px}}td:first-child{{width:55%}}img{{max-width:100%}}.notice{{background:#fff4d6;padding:18px;border-radius:8px}}a{{color:#1769aa}}</style>
<h1>6306 新项目：空间基础审计</h1><p>版本 {__version__} · {html.escape(summary['created_at'])}</p>
<div class="notice">当前阶段为几何和数据审计。网格为 {summary['grid']['status']}。尚未训练模型；图中变换先沿用旧参数，不能把“能画出来”当作“测量已配准”。所有有效事件均保留在主表。</div>
<h2>核对结果</h2><table>{table}</table><h2>下一步需要落实的资料</h2><ul>{pending}</ul>
<h2>空间位置</h2><p>蓝色虚线为研究网格；底图只在其原配准范围内显示。未提供实测顶点时不绘制推测的工作面边界。红圈为高能事件。</p>
<img src="geometry_views.png" alt="四视图空间核对"><img src="events_3d.png" alt="三维事件位置">
<h2>如何理解范围外事件</h2><p>工作面轮廓不是微震震源的天然边界。超出工作面、超出底图与超出研究网格是三个不同问题。研究域不按未来事件自动扩张，网格外事件也不夹入边界格；详情见 outside_study_domain.csv。</p>
<h2>能量与频次</h2><p>daily_voxel_band_fields.csv 保留四个能级分别的计数、能量和、最大单事件能量。它是聚合数据，不是模型预测。不存在“低于10³ J就没有能量”的设定。未列出的组合仅表示该目录中无记录，监测是否完整仍待核实。</p>
<h2>数据文件</h2><ul>{links}</ul><p>请将本目录的 feedback.zip 发回用于下一步核对；不需要回传全部原始资料包。</p></html>'''
    (output / "REPORT.html").write_text(page, encoding="utf-8")


def feedback_zip(output):
    archive = output / "feedback.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path != archive:
                z.write(path, "stage01/" + path.relative_to(output).as_posix())
    return archive


def run(config_path, root=None, plots=True):
    config_path = Path(config_path).resolve()
    root = Path(root).resolve() if root else config_path.parent.parent
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = root / "outputs" / f"stage01_{stamp}"
    output.mkdir(parents=True)
    write_json(output / "config_snapshot.json", config)
    write_json(root / "outputs/latest.json", {"run_directory": str(output), "report": str(output / "REPORT.html"), "feedback": str(output / "feedback.zip"), "status": "RUNNING"})
    try:
        if config.get("schema_version") != 1:
            raise ValueError("不支持的配置 schema_version")
        path = root / config["catalog"]["path"]
        events, rejected, duplicates, catalog_meta = load_catalog(path, config["catalog"])
        rejected.to_csv(output / "rejected_rows.csv", index=False, encoding="utf-8-sig")
        duplicates.to_csv(output / "duplicates.csv", index=False, encoding="utf-8-sig")
        if events.empty:
            raise ValueError("没有可审计的有效事件；请检查 rejected_rows.csv 和列映射")
        events = add_bands(events, config["energy_band_edges_j"])
        xy = to_local(events[["world_x_m", "world_y_m"]].to_numpy(), config["transform"])
        events["local_x_m"], events["local_y_m"] = xy[:, 0], xy[:, 1]
        roundtrip = float(np.max(np.abs(to_world(xy, config["transform"]) - events[["world_x_m", "world_y_m"]].to_numpy())))
        alignment, polygon = control_and_face(root, config, events, output)
        alignment["inverse_roundtrip_max_abs_m"] = roundtrip
        legacy = old_rotation_check(events, root / config["geometry"]["old_rotated_path"], config, output)
        frame = {k: config["transform"][k] for k in ["origin_world_xy_m", "clockwise_degrees", "z_datum"]}
        grid = define_grid(events, config["grid"], frame)
        inside, indices, ids = assign_voxels(events[["local_x_m", "local_y_m", "z_m"]].to_numpy(), grid)
        events["in_study_domain"] = inside
        events[["ix", "iy", "iz"]] = indices
        events["voxel_id"] = ids
        fields, collisions = sparse_daily_fields(events)
        for name, frame in [("events_local.csv", events), ("outside_study_domain.csv", events.loc[~inside]), ("daily_voxel_band_fields.csv", fields), ("voxel_collisions.csv", collisions)]:
            frame.to_csv(output / name, index=False, encoding="utf-8-sig")
        write_json(output / "grid.json", grid)
        geology, intervals = prepare_geology(root, config, grid, output)
        inventory = []
        for asset in sorted((root / "data/raw/materials").rglob("*")):
            if asset.is_file():
                inventory.append({"path": str(asset.relative_to(root)), "extension": asset.suffix.lower(), "size_bytes": asset.stat().st_size})
        pd.DataFrame(inventory, columns=["path", "extension", "size_bytes"]).to_csv(output / "materials_inventory.csv", index=False, encoding="utf-8-sig")
        pending = []
        if not alignment["control_points_pass"] or not config["transform"]["survey_verified"]:
            pending.append("核对至少3个不共线CAD控制点、旋转中心与角度；当前旧参数只作为待核初值。")
        if not config["transform"]["x_positive_advance_verified"]:
            pending.append("用开切眼、停采线和生产推进记录核对局部X轴正方向；不得仅凭图像朝向判断推进。")
        if not alignment["face_polygon_supplied"] or not alignment["face_survey_verified"]:
            pending.append("从CAD导出工作面真实顶点；未提供前无法给出可靠的工作面外事件数量。")
        if not config["geometry"]["background_registration_verified"]:
            pending.append("底图是显示参考，需用控制点核对配准；若底图覆盖不足，从原CAD扩大导出范围并更新extent。")
        if not config["transform"]["z_datum_verified"]:
            pending.append("确认微震Z、煤层高程及钻孔孔口标高使用同一高程基准。")
        if grid["status"] != "VERIFIED":
            pending.append("当前网格边界/分辨率是草案；结合定位误差、煤层与关键层厚度、邻近采区和监测覆盖确定正式范围。")
        if geology["unknown_volume_fraction"] > 0:
            pending.append("填入有坐标与孔口标高的钻孔、分层区间和参数，再建立有支持范围的岩层模型；未知区域保持未知。")
        if len(rejected):
            pending.append(f"复核 {len(rejected)} 条隔离记录；未补零时刻，未把无效能量当作低能事件。")
        if not catalog_meta["reference_hash_matches"]:
            pending.append("原始目录SHA256与本次核对的旧目录不同；可能是合法更新，需确认数据版本。")
        if legacy["status"] == "REVIEW_REQUIRED":
            pending.append("新旧旋转目录存在差异；检查old_rotation_comparison.csv，不自动沿用旧坐标。")
        pending.append("核对监测完整性、定位误差与爆破等事件类型后再确定建模样本；当前未训练任何预测模型。")
        summary = {"project": config["project"], "version": __version__, "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                   "training_started": False, "catalog": catalog_meta, "timestamp_min": events.timestamp.min().isoformat(), "timestamp_max": events.timestamp.max().isoformat(),
                   "high_energy_events": int((events.energy_band == 3).sum()), "alignment": alignment, "legacy_rotation": legacy,
                   "all_catalog_local_extent_descriptive_only": {k: [float(events[k].min()), float(events[k].max())] for k in ["local_x_m", "local_y_m", "z_m"]},
                   "grid": grid, "domain": {"inside_events": int(inside.sum()), "outside_events": int((~inside).sum()), "outside_high_energy": int(((~inside) & (events.energy_band == 3)).sum())},
                   "aggregation": {"input_in_domain_count": int(inside.sum()), "aggregated_count": int(fields["count"].sum()), "aggregated_energy_j": float(fields.energy_sum_j.sum()),
                                   "multiple_event_groups": len(collisions), "high_energy_multiple_event_groups": int((collisions.energy_band == 3).sum())},
                   "geology": geology, "material_files": len(inventory), "pending": pending}
        write_json(output / "summary.json", summary)
        fingerprints = {str(p.relative_to(root)): sha256(p) for folder in ["config", "src6306", "data/geometry", "data/geology"] for p in sorted((root / folder).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}
        fingerprints[config["catalog"]["path"]] = catalog_meta["sha256"]
        for key in ["background_path", "old_rotated_path"]:
            p = root / config["geometry"][key]
            if p.exists():
                fingerprints[str(p.relative_to(root))] = sha256(p)
        write_json(output / "input_fingerprints.json", fingerprints)
        if plots:
            make_plots(events, grid, config, root, output, polygon, intervals)
            write_report(output, summary)
        else:
            (output / "REPORT.html").write_text("<meta charset='utf-8'>绘图关闭的测试运行；请查看 summary.json。", encoding="utf-8")
        feedback_zip(output)
        write_json(root / "outputs/latest.json", {"run_directory": str(output), "report": str(output / "REPORT.html"), "feedback": str(output / "feedback.zip"), "status": "AUDITED_PENDING_REVIEW"})
        return output, summary
    except Exception as exc:
        write_json(output / "ERROR.json", {"error": str(exc), "traceback": traceback.format_exc()})
        feedback_zip(output)
        write_json(root / "outputs/latest.json", {"run_directory": str(output), "feedback": str(output / "feedback.zip"), "status": "FAILED"})
        raise


def main():
    parser = argparse.ArgumentParser(description="6306新项目：坐标、研究域、体素与地质资料审计")
    parser.add_argument("--config", default="config/project.json")
    args = parser.parse_args()
    output, summary = run(args.config)
    print("Report:", output / "REPORT.html")
    print("Feedback:", output / "feedback.zip")
    print("Events:", summary["catalog"]["valid_unique_events"], "outside draft grid:", summary["domain"]["outside_events"])
    print("Geology:", summary["geology"]["status"], "| Training: NOT STARTED")


if __name__ == "__main__":
    main()
