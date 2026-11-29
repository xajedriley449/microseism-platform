"""Source lineage, catalogue reconciliation, and the verified 1208 planar transform."""

from collections import defaultdict
import csv
from datetime import date, timedelta
from hashlib import file_digest
import json
from math import isclose, isfinite
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
EARLY_CATALOG = "data/raw/events/events_intake.csv"
SUPPLEMENT = "data/raw/events/1208工作面2023-03-01至2023-11-22.xls"
CANONICAL_FIELDS = (
    "event_id", "source_row", "timestamp", "world_x_m", "world_y_m", "z_m", "energy_j", "energy_band",
    "local_x_m", "local_y_m", "inside_supplied_face_xy", "in_study_domain", "ix", "iy", "iz", "voxel_id",
    "source_catalog", "source_catalog_rows", "early_xls_rows", "late_xlsx_rows", "source_x_m", "source_y_m",
    "location_note", "roadway_note", "seam_note", "remark", "event_type_hint",
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def days_between(first, last):
    start = date.fromisoformat(first)
    end = date.fromisoformat(last)
    return [(start + timedelta(days=index)).isoformat() for index in range((end - start).days + 1)]


def read_sources(early_path, later_path):
    original = read_csv(early_path)
    by_event = defaultdict(list)
    for row in original:
        xyz = tuple(float(row[key]) for key in ("source_x_m", "source_y_m", "source_z_m"))
        by_event[(row["date"], row["time"], *xyz)].append(float(row["energy_j"]))
    last = max(row["date"] for row in original)
    later = {}
    overlap = 0
    extra_duplicates = 0
    # The archive retains a .xls suffix on an OOXML workbook.
    with later_path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=True)
        try:
            rows = book["Sheet1"].iter_rows(max_col=6, values_only=True)
            if next(rows) != ("Data", "CZAS", "X", "Y", "Z", "ENERGIA"):
                raise ValueError("Unexpected continuation workbook columns")
            for number, (day, when, x, y, z, e) in enumerate(rows, 2):
                values = tuple(float(item) for item in (x, y, z, e))
                record = (day.date().isoformat(), when.isoformat(), *values)
                if record[0] <= last:
                    if not any(isclose(e, prior, rel_tol=1e-10, abs_tol=1e-9) for prior in by_event.get(record[:-1], ())):
                        raise ValueError(f"Continuation row {number} fails overlap verification")
                    overlap += 1
                elif record in later:
                    later[record].append(number)
                    extra_duplicates += 1
                else:
                    later[record] = [number]
        finally:
            book.close()
    return original, later, {"original_rows": len(original), "continued_rows": len(later),
                             "verified_overlap_rows": overlap, "identical_continuation_rows_merged": extra_duplicates}


def registered_events(original, later, transform, energy_edges):
    east_add, north_add = transform["catalog_to_cad"]["translation_xy_m"]
    origin_east, origin_north = transform["cad_to_workface"]["origin_xy_m"]
    if transform["cad_to_workface"]["column_vector_matrix"] != [[0, 1], [-1, 0]]:
        raise ValueError("The staged frame is not the verified 1208 clockwise 90-degree frame")

    def event(day, time, x, y, z, energy, event_id, number, source, lineage):
        if not all(map(isfinite, (x, y, z, energy))) or energy < 0:
            raise ValueError(f"Invalid event values at source row {number}")
        easting, northing = x + east_add, y + north_add
        return {"event_id": event_id, "source_row": number, "timestamp": f"{day} {time}+08:00",
                "world_x_m": f"{easting:.2f}", "world_y_m": f"{northing:.2f}", "z_m": z, "energy_j": energy,
                "energy_band": sum(energy >= edge for edge in energy_edges),
                "local_x_m": f"{northing - origin_north:.9f}", "local_y_m": f"{origin_east - easting:.9f}",
                "source_x_m": x, "source_y_m": y, "source_catalog": source,
                "source_catalog_rows": "|".join(str(value) for value in lineage)}

    data = []
    for row in original:
        number = int(row["merged_csv_row"])
        assert number == len(data) + 2
        values = [float(row[key]) for key in ("source_x_m", "source_y_m", "source_z_m", "energy_j")]
        point = event(row["date"], row["time"], *values, f"1208-{number:05d}", number, EARLY_CATALOG, [number])
        for field in ("early_xls_rows", "late_xlsx_rows", "location_note", "roadway_note", "seam_note", "remark", "event_type_hint"):
            point[field] = row[field]
        data.append(point)
    for record, lineage in later.items():
        point = event(*record, f"1208-c-{lineage[0]:05d}", len(data) + 2, SUPPLEMENT, lineage)
        data.append(point)
    unique = {(row["source_row"], row["event_id"]) for row in data}
    assert len(unique) == len({row["event_id"] for row in data}) == len(data)
    return data
