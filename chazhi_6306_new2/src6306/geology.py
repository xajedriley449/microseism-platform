import numpy as np
import pandas as pd

from .geometry import to_local
from .io import template_table


def truth(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def nonempty(value):
    return not pd.isna(value) and bool(str(value).strip())


def prepare_geology(root, config, grid, output):
    cfg = config["geology"]
    holes = template_table(root, cfg["boreholes"], ["borehole_id", "world_x_m", "world_y_m", "collar_z_m", "is_vertical", "xy_frame_verified", "z_datum_verified", "source"])
    intervals = template_table(root, cfg["intervals"], ["borehole_id", "from_depth_m", "to_depth_m", "layer_id", "lithology", "source"])
    fractions = template_table(root, cfg["voxel_fractions"], ["grid_id", "ix", "iy", "iz", "layer_id", "lithology", "volume_fraction", "confidence", "source"])
    if holes.borehole_id.duplicated().any():
        raise ValueError("钻孔编号重复")
    issues, local_intervals, usable = [], [], {}
    for _, h in holes.iterrows():
        values = pd.to_numeric(h[["world_x_m", "world_y_m", "collar_z_m"]], errors="coerce").to_numpy(float)
        reason = []
        if not np.isfinite(values).all():
            reason.append("missing_or_invalid_coordinates")
        for flag in ("is_vertical", "xy_frame_verified", "z_datum_verified"):
            if not truth(h[flag]):
                reason.append(flag + "_not_verified")
        if not nonempty(h.source) or not nonempty(h.borehole_id):
            reason.append("missing_id_or_source")
        if reason:
            issues.append({"borehole_id": h.borehole_id, "reason": ";".join(reason)})
            continue
        xy = to_local(values[:2][None, :], config["transform"])[0]
        usable[h.borehole_id] = (xy, values[2])
    for bid, group in intervals.groupby("borehole_id", dropna=False):
        bounds = group[["from_depth_m", "to_depth_m"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.isfinite(bounds).all() or (bounds[:, 0] < 0).any() or (bounds[:, 1] <= bounds[:, 0]).any():
            raise ValueError(f"钻孔 {bid} 深度区间非法")
        order = np.argsort(bounds[:, 0]); ordered = bounds[order]
        if len(ordered) > 1 and (ordered[1:, 0] < ordered[:-1, 1]).any():
            raise ValueError(f"钻孔 {bid} 区间重叠")
        if bid not in usable:
            issues.append({"borehole_id": bid, "reason": "intervals_not_spatialized_unverified_or_missing_hole"})
            continue
        xy, collar = usable[bid]
        for (_, row), (start, end) in zip(group.iterrows(), bounds):
            if not all(nonempty(row[k]) for k in ("layer_id", "lithology", "source")):
                raise ValueError(f"钻孔 {bid} 岩层记录缺少名称或来源")
            record = row.to_dict()
            record.update(local_x_m=float(xy[0]), local_y_m=float(xy[1]), z_top_m=float(collar - start), z_bottom_m=float(collar - end))
            for field in ("ucs_mpa", "elastic_modulus_gpa"):
                if field in row and nonempty(row[field]):
                    v = float(row[field])
                    if not np.isfinite(v) or v <= 0:
                        raise ValueError(f"钻孔 {bid} 的 {field} 必须为正值或留空")
            local_intervals.append(record)
    localized = pd.DataFrame(local_intervals, columns=[*intervals.columns, "local_x_m", "local_y_m", "z_top_m", "z_bottom_m"])
    localized.to_csv(output / "borehole_intervals_local.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(issues, columns=["borehole_id", "reason"]).to_csv(output / "geology_issues.csv", index=False, encoding="utf-8-sig")
    coverage = pd.DataFrame(columns=["ix", "iy", "iz", "known_fraction", "unknown_fraction"])
    if not fractions.empty:
        if not (fractions.grid_id == grid["grid_id"]).all():
            raise ValueError("地质体素表 grid_id 与当前网格不同，必须重新配准，不能复用旧索引")
        ix = fractions[["ix", "iy", "iz"]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        if not np.isfinite(ix).all() or not (ix == np.floor(ix)).all() or (ix < 0).any() or (ix >= np.asarray(grid["shape_xyz"])).any():
            raise ValueError("地质体素索引必须为网格内的非负整数")
        for col, allow_zero in (("volume_fraction", False), ("confidence", True)):
            fractions[col] = pd.to_numeric(fractions[col], errors="coerce")
            arr = fractions[col].to_numpy(float)
            if not np.isfinite(arr).all() or (arr > 1).any() or (arr < 0 if allow_zero else arr <= 0).any():
                raise ValueError(f"{col} 数值非法")
        if fractions.duplicated(["ix", "iy", "iz", "layer_id"]).any():
            raise ValueError("同一体素同一岩层重复")
        for col in ("layer_id", "lithology", "source"):
            if not fractions[col].map(nonempty).all():
                raise ValueError(f"地质体素记录缺少 {col}")
        coverage = fractions.groupby(["ix", "iy", "iz"], as_index=False).agg(known_fraction=("volume_fraction", "sum"))
        if (coverage.known_fraction > 1 + 1e-8).any():
            raise ValueError("一个体素的岩性体积分数之和超过1")
        coverage["unknown_fraction"] = (1 - coverage.known_fraction).clip(lower=0)
    fractions.to_csv(output / "geology_voxel_fractions.csv", index=False, encoding="utf-8-sig")
    coverage.to_csv(output / "geology_voxel_coverage.csv", index=False, encoding="utf-8-sig")
    known_volume = float(coverage.known_fraction.sum()) * grid["voxel_volume_m3"]
    total_volume = grid["voxel_count"] * grid["voxel_volume_m3"]
    return {"status": "PARTIAL_OR_USER_SUPPLIED_VOXEL_GEOLOGY" if len(fractions) else "BOREHOLES_ONLY" if len(localized) else "NOT_INTEGRATED",
            "borehole_records": len(holes), "spatially_verified_vertical_holes": len(usable), "localized_intervals": len(localized),
            "issue_records": len(issues), "annotated_voxels": len(coverage), "known_volume_m3": known_volume,
            "unknown_volume_fraction": 1 - known_volume / total_volume,
            "note": "未列出的体素全部未知；钻孔不自动外推为三维地层；confidence为填写者提供的可信度而非程序标定概率"}, localized
