"""Convert the 1208 catalog to CAD and workface XY, then draw it on the mine map.

Run from new6: python scripts/register_shilawusu_1208.py
Requires numpy, matplotlib and ezdxf. A verified CAD export ships with the site.
Add --continuation for a comparison PNG from the supplemental workbook (requires openpyxl).
"""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np


SITE = Path(__file__).resolve().parents[1] / "data/external/shilawusu_1208"
CONTINUATION = SITE / "raw/1208工作面2023-03-01至2023-11-22.xls"
CAD_MEMBER = "mine_map.dxf"
CSV_NAME = "events_local.csv"
AUDIT_NAME = "cad_registration.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_catalog(path, expected_count):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or ())
        rows = list(reader)
    row_ids = [int(row["merged_csv_row"]) for row in rows]
    if len(rows) != expected_count or len(set(row_ids)) != len(rows):
        raise ValueError("Catalog length or source row identifiers differ from the intake manifest")
    columns = ("source_x_m", "source_y_m", "source_z_m", "energy_j")
    data = np.array([[float(row[key]) for key in columns] for row in rows])
    if not np.isfinite(data).all():
        raise ValueError("Catalog contains a non-finite coordinate or energy")
    return fields, rows, data


def workface_frame(frame, geometry):
    origin = np.array(frame["origin_cad_wcs_xy_m"], dtype=float)
    rotation = np.array(frame["cad_wcs_to_face_column_matrix"], dtype=float)
    theta = np.deg2rad(frame["clockwise_degrees"])
    expected = [[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]]
    np.testing.assert_allclose(rotation, expected, rtol=0, atol=1e-12)
    candidates = geometry["map_cad_entities"]["face_and_recovery_extent_candidates"]
    cut = np.array(next(item["vertices_xy"] for item in candidates
                        if item["handle"] == frame["origin_entity_handle"]))
    np.testing.assert_allclose(origin, cut[cut[:, 0].argmax()], rtol=0, atol=1e-8)
    cut_local = (cut - origin) @ rotation.T
    np.testing.assert_allclose(cut_local, frame["south_cut_candidate_local_endpoints_m"], rtol=0, atol=1e-8)
    return origin, rotation, cut_local


def verify_monitoring_controls(rows, cad, local, checks_2022, check_2023):
    row_indices = {int(row["merged_csv_row"]): index for index, row in enumerate(rows)}
    controls = {}
    for day, check in checks_2022.items():
        index = row_indices[check["intake_row"]]
        if (rows[index]["date"], rows[index]["time"]) != (day, check["event_time"]):
            raise ValueError(f"Catalog row for the {day} SOS control has a different timestamp")
        np.testing.assert_allclose(cad[index], check["prefix_estimated_cad_wcs_m"], rtol=0, atol=1e-8)
        fits = check["shared_belt_notch"]["fits"]
        fit = fits[0] if day == "2022-03-07" else next(
            item for item in fits if item["method_for_pixel_scale"] == "same_day_sos_event_marker_fit")
        controls[day] = {
            "source_row": check["intake_row"], "time": check["event_time"],
            "cad_xy_m": cad[index].tolist(), "local_xy_m": local[index].tolist(),
            "raster_minus_catalog_cad_m": (np.array(fit["event_cad_wcs_m"]) - cad[index]).tolist(),
        }

    pixel = check_2023["pixel_fit"]
    matches = pixel["matches"]
    indices = [row_indices[match["merged_csv_row"]] for match in matches]
    actual_keys = [(rows[i]["date"], rows[i]["time"], rows[i]["late_xlsx_rows"]) for i in indices]
    expected_keys = [(check_2023["date"], match["time"], match["late_xlsx_rows"]) for match in matches]
    if actual_keys != expected_keys:
        raise ValueError("The 2023 SOS controls no longer match the intake row lineage")
    short_xy = cad[indices] - check_2023["cad_control"]["nominal_en_offset_m"]
    predicted_px = short_xy * [pixel["u_x_slope"], pixel["v_y_slope"]] + [pixel["u_intercept"], pixel["v_intercept"]]
    np.testing.assert_allclose(predicted_px, [match["pred_uv_px"] for match in matches], rtol=0, atol=1e-7)
    return {"event_checks_2022": controls,
            "2023_02_18_sos_event_matches": len(matches),
            "2023_02_18_sos_event_fit_rmse_px": pixel["event_residual_px"]["rmse"]}


def write_catalog(path, fields, rows, cad, local):
    added = ["event_id", "source_row", "cad_x_m", "cad_y_m", "local_x_m", "local_y_m"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=added + fields)
        writer.writeheader()
        for row, cad_xy, local_xy in zip(rows, cad, local):
            number = int(row["merged_csv_row"])
            coordinates = [*(f"{value:.2f}" for value in cad_xy), *(f"{value:.9f}" for value in local_xy)]
            converted = dict(zip(added[2:], coordinates))
            writer.writerow({**row, **converted, "event_id": f"1208-{number:05d}", "source_row": number})


def read_continuation(path, original_rows, original_data):
    from openpyxl import load_workbook

    original_energies = defaultdict(list)
    for row, (x, y, z, energy) in zip(original_rows, original_data):
        original_energies[(row["date"], row["time"], x, y, z)].append(energy)
    end = max(row["date"] for row in original_rows)
    later = []
    overlap_count = 0
    # The original filename ends in .xls, but the workbook has an OOXML header.
    with path.open("rb") as stream:
        workbook = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = workbook["Sheet1"].iter_rows(max_col=6, values_only=True)
            if next(rows) != ("Data", "CZAS", "X", "Y", "Z", "ENERGIA"):
                raise ValueError("Supplemental workbook has unexpected columns")
            for number, (day, time, x, y, z, energy) in enumerate(rows, start=2):
                if day is None and time is None and x is None and y is None and z is None and energy is None:
                    continue
                numeric = tuple(float(value) for value in (x, y, z, energy))
                if not all(map(math.isfinite, numeric)) or numeric[-1] < 0:
                    raise ValueError(f"Invalid coordinate or energy on continuation workbook row {number}")
                event = (day.date().isoformat(), time.isoformat(), *numeric)
                if event[0] > end:
                    later.append(event)
                else:
                    prior = original_energies.get(event[:-1], ())
                    if not any(math.isclose(energy, event[-1], rel_tol=1e-10, abs_tol=1e-9) for energy in prior):
                        raise ValueError(f"Continuation workbook row {number} could not be matched in the earlier catalog")
                    overlap_count += 1
        finally:
            workbook.close()
    if not later:
        raise ValueError("The supplemental workbook has no events after the original catalog")
    return list(dict.fromkeys(later)), overlap_count, len(later)


def write_continuation_plot_input(path, original_rows, cad, local, later, offset, origin, rotation):
    later_xy = np.array([(x, y) for _, _, x, y, _, _ in later])
    later_cad = later_xy + offset
    later_local = (later_cad - origin) @ rotation.T
    np.testing.assert_allclose(later_local @ rotation + origin - offset, later_xy, rtol=0, atol=1e-8)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["catalog_period", "date", "time", "energy_j", "cad_x_m", "cad_y_m", "local_x_m", "local_y_m"])
        writer.writerows(("original", row["date"], row["time"], row["energy_j"], *cad_xy, *local_xy)
                         for row, cad_xy, local_xy in zip(original_rows, cad, local))
        writer.writerows(("continuation", day, time, energy, *cad_xy, *local_xy)
                         for (day, time, _, _, _, energy), cad_xy, local_xy in zip(later, later_cad, later_local))


def register(output, dxf_override=None, continuation=None):
    from plot_shilawusu_1208_overlay import plot_overlay

    project = read_json(SITE / "project.json")
    geometry = project["geometry"]
    source = SITE / project["catalog"]["path"]
    frame_path = SITE / geometry["cad_local_frame_candidate"]
    coordinate_path = SITE / geometry["monitoring_coordinate_evidence_path"]
    map_path = SITE / geometry["cad_grid_frame_audit_path"]
    geometry_path = SITE / geometry["cad_review_path"]
    frame, evidence, map_audit = (read_json(path) for path in (frame_path, coordinate_path, map_path))
    map_source = map_audit["map_source"]
    if evidence["status"] != "horizontal_translation_supported_by_daily_images":
        raise ValueError("A catalog-to-CAD translation supported by SOS reports is required")
    if sha256(source) != frame["source_sha256"][source.name]:
        raise ValueError("The intake file differs from the catalog used in the coordinate audit")
    if sha256(SITE / map_source["drawing"]) != map_source["dwg_sha256"]:
        raise ValueError("The February 2023 DWG differs from the audited drawing")
    fields, rows, data = read_catalog(source, project["catalog"]["source_records"])
    mapping = evidence["coordinate_findings"]["mapping"]
    offset = np.array([mapping["source_x_m_to_cad_easting_add_m"], mapping["source_y_m_to_cad_northing_add_m"]])
    np.testing.assert_array_equal(offset, geometry["catalog_to_cad_transform"]["translation_xy_m"])
    origin, rotation, cut_local = workface_frame(frame, read_json(geometry_path))
    cad = data[:, :2] + offset
    local = (cad - origin) @ rotation.T
    roundtrip = local @ rotation + origin - offset
    np.testing.assert_allclose(roundtrip, data[:, :2], rtol=0, atol=1e-8)
    daily = evidence["daily_image_checks"]
    checks = verify_monitoring_controls(rows, cad, local, {day: daily[day] for day in ("2022-03-07", "2022-08-06")},
                                        daily["2023-02-18"])

    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="1208-", dir=output) as directory:
        staging = Path(directory)
        dxf = dxf_override
        if dxf is None:
            dxf = staging / CAD_MEMBER
            archive_path = SITE / geometry["cad_export_archive"]
            with ZipFile(archive_path) as archive, archive.open(CAD_MEMBER) as exported, dxf.open("wb") as stream:
                shutil.copyfileobj(exported, stream)
        map_hash = sha256(dxf)
        if map_hash != map_source["exported_dxf_sha256"]:
            raise ValueError("The DXF does not match the verified February 2023 CAD export")
        table = staging / CSV_NAME
        if continuation is not None:
            from plot_shilawusu_1208_overlay import plot_continuation_overlay

            later, overlap, raw_later = read_continuation(continuation, rows, data)
            write_continuation_plot_input(table, rows, cad, local, later, offset, origin, rotation)
            overlay = plot_continuation_overlay(dxf, table, frame_path, staging)
            overlay.replace(output / overlay.name)
            print(f"Plotted {len(rows):,} original and {len(later):,} continuation records.")
            print(f"Matched {overlap:,} overlap rows; removed {raw_later - len(later):,} identical continuation rows.")
            print(f"Overlay: {output / overlay.name}")
            return
        write_catalog(table, fields, rows, cad, local)
        overlay = plot_overlay(dxf, table, frame_path, staging)
        payload = {
            "status": "horizontal_registration_from_sos_daily_report_and_cad",
            "inputs_sha256": {path.relative_to(SITE).as_posix(): sha256(path)
                              for path in (source, frame_path, coordinate_path, map_path, geometry_path)},
            "source_dwg": map_source["drawing"],
            "source_dwg_sha256": map_source["dwg_sha256"],
            "cad_export_sha256": map_hash,
            "catalog_to_cad": {"translation_xy_m": offset.tolist(), "unit": "m"},
            "cad_to_workface": {"origin_xy_m": origin.tolist(),
                                 "origin_entity_handle": frame["origin_entity_handle"],
                                 "clockwise_degrees": frame["clockwise_degrees"],
                                 "column_vector_matrix": rotation.tolist(),
                                 "south_cut_local_endpoints_m": cut_local.tolist(),
                                 "formula": frame["formula"], "local_x_positive": "north along advance",
                                 "local_y_positive": "west across the face"},
            "event_count": len(rows), "coverage_dates": [min(row["date"] for row in rows), max(row["date"] for row in rows)],
            "local_xy_min_m": local.min(axis=0).tolist(), "local_xy_max_m": local.max(axis=0).tolist(),
            "source_z_min_max_m": [float(data[:, 2].min()), float(data[:, 2].max())],
            "roundtrip_max_abs_error_m": float(np.max(np.abs(roundtrip - data[:, :2]))),
            "z_policy": "Original source_z_m is retained; vertical datum is pending.",
            "selection_policy": "Every intake row is retained; no energy, event type, or spatial filter.",
            "analysis_domain": None, "mapped_advance_origin": None,
            "control_checks": checks,
            "outputs_sha256": {table.name: sha256(table), overlay.name: sha256(overlay)},
        }
        audit = staging / AUDIT_NAME
        audit.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for artifact in (table, overlay, audit):
            artifact.replace(output / artifact.name)
    print(f"Registered {len(rows):,} events in {output}")
    print(f"Overlay: {output / overlay.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=SITE / "registration")
    parser.add_argument("--dxf", type=Path, help="Use an unpacked copy of the verified CAD export")
    parser.add_argument("--continuation", nargs="?", type=Path, const=CONTINUATION,
                        help="Make a comparison PNG from the supplemental workbook, with optional path")
    args = parser.parse_args()
    register(args.output_dir.resolve(), args.dxf, args.continuation)


if __name__ == "__main__":
    main()
