"""Freeze a Dongtan donor-only planar prior, then score the wholly held-out 6306 face."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon, shape
from scipy.special import expit


PROJECT = Path(__file__).resolve().parents[2]
ROOT = PROJECT.parent
ARCHIVE = ROOT / "lunwen/6306论文修订/东滩数据核查"
HISTORICAL = ARCHIVE / "6303-6305历史矿震_汇报表逐震摘录.json"
OUTLINE_6303 = ARCHIVE / "6303_2020-02-11回采轮廓.geojson"
OUTLINES = ROOT / "chazhi_6306_new2/input/sources/engineering_polygons.geojson"
DESIGN_6307 = ROOT / "chazhi_st_multiworkface_relative/6307_plan_geometry.json"
DOMAIN = PROJECT / "config/domain.json"
THRESHOLD = 100_000
BAND_M = 25.0
GEOMETRY_SCALE_M = 60.0
TRANSFER_WEIGHT = 0.50
DONOR_PSEUDOCOUNT = 0.50
MODELS = {
    "geometry": "只用 6306 或 6307 自身轮廓",
    "confirmed_high_donors": "6303＋6305 可核实 >100 kJ 震例",
    "add_6304_selected_cases": "另纳入 6304 震级筛选案例（敏感性）",
}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _signed_distance(poly, xy):
    points = shapely.points(xy)
    distance = shapely.distance(poly.boundary, points)
    return np.where(shapely.covers(poly, points), -distance, distance)


def _sector(distance):
    return np.select((distance < -BAND_M, distance > BAND_M), (0, 2), default=1)


def _donor_fit(historical, polygons, registration):
    results = {}
    labels = ("interior", "boundary_band", "exterior")
    frame = registration["world_to_face_local"]
    alpha = np.deg2rad(frame["clockwise_degrees"])
    rotation = np.array([[np.cos(alpha), np.sin(alpha)], [-np.sin(alpha), np.cos(alpha)]])
    origin = np.asarray(frame["origin_world_xy_m"])
    for face in ("6303", "6304", "6305"):
        eligible = []
        for row in historical["records"]:
            if row["working_face_during_event"] != face:
                continue
            position = (row.get("figure_reconstruction") or {}).get("approx_xy_m")
            if position is None:
                continue
            energy = row.get("energy_j")
            if face != "6304" and (energy is None or energy <= THRESHOLD):
                continue
            eligible.append((row["case_id"], position, row["date"]))
        stop_limit = pd.Timestamp("2020-02-11")
        assert all(pd.Timestamp(row[2]) < stop_limit for row in eligible)
        world = np.asarray([row[1] for row in eligible])
        local = (world - origin) @ rotation.T
        counts = np.bincount(_sector(_signed_distance(polygons[face], local)), minlength=3)
        assert int(counts.sum()) == {"6303": 11, "6304": 34, "6305": 54}[face]
        q = (counts + DONOR_PSEUDOCOUNT) / (counts.sum() + 3 * DONOR_PSEUDOCOUNT)
        results[face] = {
            "count": int(counts.sum()),
            "training_event_ids": [row[0] for row in eligible],
            "last_reported_date": max(row[2] for row in eligible),
            "observed_region_counts": dict(zip(labels, counts.tolist())),
            "smoothed_fraction": q.tolist(),
            "event_scope": "magnitude-selected entries" if face == "6304" else "report cases with energy >100000 J",
        }
    return results


def _make_map(polygon, edges, probabilities):
    x_edges, y_edges = edges
    centers = [(edge[1:] + edge[:-1]) / 2 for edge in edges]
    u, v = np.meshgrid(*centers)
    distance = _signed_distance(polygon, np.stack((u, v), axis=-1))
    sector = _sector(distance)
    area = np.diff(y_edges)[:, None] * np.diff(x_edges)[None, :]
    geometry = (expit(-distance / GEOMETRY_SCALE_M) + 0.025) * area
    geometry /= geometry.sum()
    baseline_share = np.bincount(sector.ravel(), weights=geometry.ravel(), minlength=3)
    assert np.all(baseline_share > 0)
    arrays = {"geometry": geometry}
    for name, q in probabilities.items():
        mixed = (1 - TRANSFER_WEIGHT) * baseline_share + TRANSFER_WEIGHT * q
        arrays[name] = geometry * (mixed / baseline_share)[sector]
    for name, matrix in arrays.items():
        np.testing.assert_allclose(matrix.sum(), 1, atol=1e-12)
        np.testing.assert_allclose(matrix, matrix.clip(min=0))
        if name != "geometry":
            expected = (1 - TRANSFER_WEIGHT) * baseline_share + TRANSFER_WEIGHT * probabilities[name]
            np.testing.assert_allclose(np.bincount(sector.ravel(), weights=matrix.ravel()), expected)
    return {"x_edges": x_edges, "y_edges": y_edges,
            "outline_uv": np.asarray(polygon.exterior.coords), "sector": sector, **arrays}


def _plan_polygon(plan):
    world = np.asarray(plan["vertices_native_xy"])
    cut = np.asarray(plan["cutline_native_xy"])
    terminal = np.asarray(plan["stopline_native_xy"])
    u = terminal.mean(0) - cut.mean(0)
    u /= np.linalg.norm(u)
    v = np.array([-u[1], u[0]])
    if (cut[1] - cut[0]) @ v < 0:
        v = -v
    return Polygon((world - cut.mean(0)) @ np.stack((u, v), axis=1))


def freeze(output):
    """Read donor labels and CAD only. Target 6306 labels are opened by score(), later."""
    if output.exists():
        raise FileExistsError(f"Choose an unused freeze path: {output}")
    output.mkdir(parents=True)
    source = _read(OUTLINES)
    outlines = {f["properties"]["id"]: shape(f["geometry"]) for f in source["features"]}
    donors = {
        "6303": shape(_read(OUTLINE_6303)["features"][0]["geometry"]),
        "6304": outlines["6304_mined_envelope"],
        "6305": outlines["6305_mined_reference"],
    }
    registration = ROOT / "chazhi_6306_new2/input/sources/cad_registration.json"
    fitted = _donor_fit(_read(HISTORICAL), donors, _read(registration))
    q = {name: np.asarray(entry["smoothed_fraction"]) for name, entry in fitted.items()}
    probabilities = {
        "confirmed_high_donors": (q["6303"] + q["6305"]) / 2,
        "add_6304_selected_cases": (q["6303"] + q["6304"] + q["6305"]) / 3,
    }
    cfg = _read(DOMAIN)
    step = cfg["xy_cell_m"]
    domain_edges = tuple(
        np.arange(cfg[f"{d}_min_m"], cfg[f"{d}_max_m"] + step / 2, step) for d in ("x", "y")
    )
    observed_face = outlines["6306_reference"]
    assert observed_face.is_valid
    maps_6306 = _make_map(observed_face, domain_edges, probabilities)
    planned_face = _plan_polygon(_read(DESIGN_6307))
    assert planned_face.is_valid
    bx, by, tx, ty = planned_face.bounds
    extent = 300
    design_edges = tuple(
        np.arange(np.floor((lo - extent) / step) * step, np.ceil((hi + extent) / step) * step + step, step)
        for lo, hi in ((bx, tx), (by, ty))
    )
    maps_6307 = _make_map(planned_face, design_edges, probabilities)
    for face, fields in (("6306", maps_6306), ("6307", maps_6307)):
        np.savez_compressed(output / f"{face}_frozen_fields.npz", **fields)
    _write(output / "freeze.json", {
        "target_data_opened_in_freeze": False,
        "scope": "Static conditional XY distribution for one threshold event within the specified map. Engineering drawn from retrospectively archived CAD.",
        "threshold_j_strict_gt": THRESHOLD,
        "boundary_band_m": BAND_M,
        "geometry_distance_scale_m": GEOMETRY_SCALE_M,
        "fixed_donor_blend_weight": TRANSFER_WEIGHT,
        "per_sector_pseudocount": DONOR_PSEUDOCOUNT,
        "6307_plot_support_buffer_m": extent,
        "input_sha256": {str(path): _sha(path) for path in (
            HISTORICAL, OUTLINE_6303, OUTLINES, registration, DESIGN_6307, DOMAIN
        )},
        "code_sha256": _sha(Path(__file__)),
        "frozen_maps_sha256": {face: _sha(output / f"{face}_frozen_fields.npz") for face in ("6306", "6307")},
        "donors": fitted,
        "donor_region_probability": {name: prob.tolist() for name, prob in probabilities.items()},
    })


def _aligned_archive_targets():
    source = PROJECT / "data/source/events_local.csv"
    manifest = _read(PROJECT / "data/source/manifest.json")
    expected = next(row["snapshot_sha256"] for row in manifest if row["file"] == "events_local.csv")
    assert _sha(source) == expected
    cfg = _read(DOMAIN)
    rows = pd.read_csv(source, dtype={"event_id": str})
    columns = {"x": "local_x_m", "y": "local_y_m", "z": "z_m"}
    eligible = rows["energy_j"].gt(THRESHOLD)
    for dimension, col in columns.items():
        eligible &= rows[col].between(cfg[f"{dimension}_min_m"], cfg[f"{dimension}_max_m"])
    rows = rows[eligible].copy()
    rows["day"] = pd.to_datetime(rows["timestamp"], utc=True).dt.tz_convert(cfg["timezone"]).dt.normalize().dt.tz_localize(None)
    rows = rows[rows["day"].between(*cfg["calendar"])]
    assert len(rows) == 54 and rows["event_id"].is_unique
    return rows, source, expected


def _area_hit_credit(mass, actual_mass, budget):
    values = np.sort(mass.ravel())
    lo = np.searchsorted(values, actual_mass, side="left")
    hi = np.searchsorted(values, actual_mass, side="right")
    return np.clip((budget * len(values) - (len(values) - hi)) / (hi-lo), 0, 1)


def _interval(rows):
    if np.ptp(rows["delta_nll"].to_numpy()) <= 1e-12:
        return None
    blocks = ((rows["day"] - rows["day"].min()).dt.days // 30).rename("block")
    totals = rows.groupby(blocks)["delta_nll"].agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(6306)
    sample = totals[rng.integers(0, len(totals), size=(4000, len(totals)))].sum(axis=1)
    return np.quantile(sample[:, 0] / sample[:, 1], (0.025, 0.975)).tolist()


def _figures(output, predicted_6306, predicted_6307, events):
    plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.7), layout="constrained")
    components = [
        (predicted_6306, "geometry", "6306  仅本面轮廓", True),
        (predicted_6306, "confirmed_high_donors", "6306  历史供体迁移", True),
        (predicted_6307, "confirmed_high_donors", "6307  采前候选图", False),
    ]
    densities = [maps[model] * 100 / 25 for maps, model, _, _ in components]
    max_density = max(density.max() for density in densities)
    norm = LogNorm(max_density / 250, max_density, clip=True)
    for ax, (maps, model, title, show_points), density in zip(axes, components, densities):
        chart = ax.pcolormesh(maps["x_edges"], maps["y_edges"], density,
                              cmap="cividis", norm=norm)
        ax.plot(*maps["outline_uv"].T, color="white", linewidth=1.15)
        if show_points:
            ax.scatter(events["local_x_m"], events["local_y_m"], facecolor="none",
                       edgecolor="#D05868", linewidth=1.15, s=18)
        ax.set_title(title, loc="left")
        ax.set_xlabel("走向局部坐标（m）")
        ax.set_ylabel("横向局部坐标（m）")
        ax.set_aspect("equal")
    fig.colorbar(chart, ax=axes, label="制图域内给定一次 >100 kJ 事件的位置密度（%／m²）", shrink=.84)
    fig.suptitle("东滩六采区整面留出与采前出图\n6306 橙圈仅用于评分，6307 采用设计坐标",
                 fontsize=15, weight="bold")
    fig.savefig(output / "东滩整面留出与6307采前位置图.png", dpi=170, facecolor="white")
    plt.close(fig)


def score(output):
    record = _read(output / "freeze.json")
    assert not record["target_data_opened_in_freeze"]
    assert _sha(Path(__file__)) == record["code_sha256"]
    assert all(_sha(Path(p)) == checksum for p, checksum in record["input_sha256"].items())
    freeze_sha = _sha(output / "freeze.json")
    frozen = {}
    for face, expected in record["frozen_maps_sha256"].items():
        path = output / f"{face}_frozen_fields.npz"
        assert _sha(path) == expected
        with np.load(path, allow_pickle=False) as npz:
            frozen[face] = {name: npz[name] for name in npz.files}
    targets, catalog, catalog_hash = _aligned_archive_targets()
    maps_6306 = frozen["6306"]
    x_index, y_index = (
        np.clip(np.searchsorted(maps_6306[f"{d}_edges"], targets[col], side="right") - 1,
                0, len(maps_6306[f"{d}_edges"]) - 2)
        for d, col in (("x", "local_x_m"), ("y", "local_y_m"))
    )
    seen = targets[["event_id", "source_row", "day", "energy_j", "local_x_m", "local_y_m"]].copy()
    seen["sector"] = maps_6306["sector"][y_index, x_index]
    outputs, summarized = [], []
    for model in MODELS:
        cells = maps_6306[model]
        result = seen.assign(model=model)
        observed_mass = cells[y_index, x_index]
        result["xy_mass"] = observed_mass
        result["nll"] = -np.log(observed_mass)
        result["delta_nll"] = result["nll"] + np.log(maps_6306["geometry"][y_index, x_index])
        result["top_5pct_area_hit_credit"] = _area_hit_credit(cells, observed_mass, .05)
        result["top_20pct_area_hit_credit"] = _area_hit_credit(cells, observed_mass, .20)
        outputs.append(result)
        for scope, cohort in (("whole_face_within_thesis_domain", result),
                              ("late_time_slice_sensitivity", result[result["day"].ge("2023-01-01")])):
            summarized.append({
                "model": model, "scope": scope, "events": len(cohort),
                "nll_per_event": float(cohort["nll"].mean()),
                "delta_vs_geometry": float(cohort["delta_nll"].mean()),
                "paired_30day_event_block_95_interval": _interval(cohort),
                "top_5pct_area_expected_hits_with_ties": float(cohort["top_5pct_area_hit_credit"].sum()),
                "top_20pct_area_expected_hits_with_ties": float(cohort["top_20pct_area_hit_credit"].sum()),
            })
    pd.concat(outputs, ignore_index=True).to_csv(output / "6306_逐震留出评分.csv", index=False, encoding="utf-8-sig")
    _figures(output, maps_6306, frozen["6307"], targets)
    assert _sha(output / "freeze.json") == freeze_sha
    _write(output / "score_summary.json", {
        "freeze_sha256": freeze_sha,
        "target_catalogue_first_opened_for_scoring": str(catalog),
        "target_catalogue_sha256": catalog_hash,
        "6306_observed_sector_counts": dict(Counter(map(int, seen["sector"]))),
        "models": summarized,
        "interval_note": "A null interval indicates a constant per-event difference in this cohort; resampling cannot estimate variation there.",
        "validation_scope": "One retrospective whole-receiver check within the fixed original 6306 thesis calculation domain. Donor events predate the 6306 catalogue, while the case summaries and CAD geometry were archived later. 6306 labels never tune this static model.",
        "6307_scope": "Conditional position map in the design-local frame. No event rate, date-specific probability, or target accuracy claimed.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / "results/dongtan_whole_face_transfer_v1")
    parser.add_argument("--stage", choices=("freeze", "score", "all"), default="all")
    args = parser.parse_args()
    if args.stage in {"freeze", "all"}:
        freeze(args.out)
    if args.stage in {"score", "all"}:
        score(args.out)


if __name__ == "__main__":
    main()
