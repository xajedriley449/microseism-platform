"""Audited engineering geometry and scoring labels for workface XY transfer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
CATALOG_MODULE = WORKSPACE / "chazhi_st_event_process/catalog.py"
spec = spec_from_file_location("_relative_transfer_catalog", CATALOG_MODULE)
catalog = module_from_spec(spec)
sys.modules[spec.name] = catalog
spec.loader.exec_module(catalog)

ENERGY_THRESHOLD_J = 10_000.0
REPORT_LAG = timedelta(days=2)
START_1208 = "2019-12"
RULES_1208 = WORKSPACE / "all_data/石拉乌素/生产资料/1208综放工作面作业规程10.1.docx"
CAD_FRAME_1208 = (WORKSPACE / "chazhi_6306_new6/data/external/shilawusu_1208/geometry/"
                  "cad_local_frame_candidate.json")
ROAD_AUDIT_1208 = WORKSPACE / "chazhi_st_etas_challenge/engineering_remediation_6306/road/1208_geometry_audit.json"


@dataclass(frozen=True)
class Site:
    name: str
    dates: np.ndarray
    edges: tuple[np.ndarray, np.ndarray]
    split: np.ndarray
    eligible: np.ndarray
    strict: np.ndarray
    face_x: np.ndarray
    y_center: np.ndarray
    y_width: np.ndarray
    advance: np.ndarray
    event_day: np.ndarray
    event_id: np.ndarray
    event_xy: np.ndarray
    event_cells: np.ndarray
    event_energy: np.ndarray
    event_explicit_blast: np.ndarray
    provenance: dict


def source_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified_1208_roadway_width():
    with ZipFile(RULES_1208) as archive:
        document = ElementTree.fromstring(archive.read("word/document.xml"))
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = ("".join(child.text or "" for child in paragraph.iter(w + "t"))
                  for paragraph in document.iter(w + "p"))
    for text in paragraphs:
        if "1208工作面位于矿井" in text and "工作面于2019年12月正式回采" in text:
            if "工作面面长289m" not in text or "推进长度胶运巷3240m" not in text:
                raise ValueError("The documented 1208 dimensions changed")
            return 289.0
    raise ValueError("Cannot verify the opening month from the engineering regulations")


def engineering_1208(site, project):
    """Place the face by reported chainage from the CAD cut, with no event anchors."""
    engineering_width = verified_1208_roadway_width()
    cad = json.loads(CAD_FRAME_1208.read_text(encoding="utf-8-sig"))
    road = json.loads(ROAD_AUDIT_1208.read_text(encoding="utf-8-sig"))
    ends = np.asarray(cad["south_cut_candidate_local_endpoints_m"], dtype=float)
    if ends.shape != (2, 2) or cad["formula"] != "X_local=Y_cad-Y_origin; Y_local=X_origin-X_cad":
        raise ValueError("The 1208 CAD workface axes changed")
    if abs(np.linalg.norm(ends[1] - ends[0]) - engineering_width) > 1:
        raise ValueError("The CAD cut width no longer agrees with the engineering regulations")
    edge_low, edge_high = sorted(ends[:, 1])
    left_extent = road["outer_road_extents_m"]["1208胶运巷"][1::2]
    right_extent = road["outer_road_extents_m"]["1208辅运巷"][1::2]
    if max(*(abs(value - edge_low) for value in left_extent),
           *(abs(value - edge_high) for value in right_extent)) > 3:
        raise ValueError("CAD roadways no longer support a near-constant Y baseline")
    ledger_path = project / "data/source/daily_catalog.csv"
    engineering = {}
    source_counts = {"direct_report": 0, "consistent_workbook": 0, "missing": 0}
    for row in catalog.read_csv(ledger_path):
        position = row["direct_report_cumulative_m"]
        source = "direct_report"
        if not position and row["advance_step_mismatch"] != "1":
            position = row["cumulative_advance_m"]
            source = "consistent_workbook"
        if position:
            chainage = float(position)
            if not np.isfinite(chainage) or chainage < 0:
                raise ValueError(f"Invalid engineering chainage {row['date']}")
            engineering[row["date"]] = (float(ends[:, 0].mean() + chainage), source, chainage)
    face_x, width, center = (np.full(len(site.dates), np.nan) for _ in range(3))
    for i, day in enumerate(site.dates):
        line = engineering.get((day - REPORT_LAG).isoformat())
        if line is None:
            source_counts["missing"] += 1
            continue
        face_x[i], source, _chainage = line
        source_counts[source] += 1
        center[i] = (edge_low + edge_high) / 2
        width[i] = edge_high - edge_low
    first_recorded = next(iter(engineering))
    return face_x, center, width, {
        "official_opening_month": START_1208,
        "earliest_available_chainage_date": first_recorded,
        "earliest_available_chainage_m": engineering[first_recorded][2],
        "face_position": "D-2 reported cumulative chainage plus mean X of the CAD cut endpoints. "
                         "Direct report takes precedence; consistency-screened workbook is fallback. "
                         "No seismic-registered daily front anchors or target event counts are used.",
        "cross_track": "Midpoint and Y span of CAD cut ends, checked against the engineering road audit and the regulation width. "
                       "CAD local +Y west; +X north in the direction of retreat.",
        "cad_cut_x_mid_m": float(ends[:, 0].mean()),
        "cad_y_center_m": (edge_low + edge_high) / 2,
        "cad_width_y_m": edge_high - edge_low,
        "document_width_m": engineering_width,
        "chainage_source_counts": source_counts,
        "sources_sha256": {path.relative_to(WORKSPACE).as_posix(): source_hash(path)
                           for path in (RULES_1208, CAD_FRAME_1208, ROAD_AUDIT_1208, ledger_path)},
        "qualification": "Chainage zero inferred at the design cut and not independently surveyed; "
                         "report delivery times unverified. Retrospective scoring locations retain the frozen registered catalogue coordinates.",
    }


def engineering_6306(site, project):
    positions_path = project / "data/reference/mining_positions_calibrated.csv"
    calibration_path = project / "data/reference/mining_calibration.json"
    table = {row["source_day"]: row for row in catalog.read_csv(positions_path)}
    face_x, width, center = (np.full(len(site.dates), np.nan) for _ in range(3))
    for i, day in enumerate(site.dates):
        row = table.get((day - REPORT_LAG).isoformat())
        if row is None or row["chainage_status"] != "reported_valid":
            continue
        low, high = float(row["v_min_m"]), float(row["v_max_m"])
        if not np.isfinite(low + high) or high <= low:
            raise ValueError(f"Invalid 6306 line endpoints on {row['source_day']}")
        face_x[i] = float(row["face_u_m"])
        center[i] = (low + high) / 2
        width[i] = high - low
    np.testing.assert_allclose(site.face_x_m, face_x, rtol=0, atol=1e-10, equal_nan=True)
    return face_x, center, width, {
        "face_position": "D-2 CAD-calibrated cumulative advance on reported-valid days. "
                         "+X follows increasing chainage in its local chart.",
        "cross_track": "Use min and max v on the same dated CAD-based front; "
                       "cross-track origin and width are engineering quantities, independent of events.",
        "width_y_m_range": [float(np.nanmin(width)), float(np.nanmax(width))],
        "sources_sha256": {path.relative_to(WORKSPACE).as_posix(): source_hash(path)
                           for path in (positions_path, calibration_path)},
        "qualification": "Engineering geometry is reconstructed retrospectively from CAD and production figures. "
                         "Absolute survey registration and D-2 report availability are not independently proven.",
    }


def load_site(name):
    """Load fixed region, engineering inputs as of D−2, and separate scoring labels."""
    source = catalog.load_site(name)
    project = WORKSPACE / f"chazhi_{name}_new6"
    dates = np.asarray([day.isoformat() for day in source.dates])
    face_x, center, width, geometry = (engineering_6306 if name == "6306" else engineering_1208)(source, project)
    energy = source.energy_j
    event_day = np.floor(source.times).astype(np.int64)
    counts = np.bincount(event_day[energy >= ENERGY_THRESHOLD_J], minlength=len(dates))
    eligible = source.target_ok.copy()
    if name == "1208":
        ledger = {row["date"]: row for row in catalog.read_csv(project / "data/source/daily_catalog.csv")}
        for i in np.flatnonzero(eligible):
            row = ledger[dates[i]]
            if (int(row["sos_full_day_report_count"]) < 1 or row["sos_matches_cd"] != "True"
                    or not row["sos_report_cd_events"] or int(row["sos_report_cd_events"]) != counts[i]):
                raise ValueError(f"1208 eligibility omitted its target-date SOS reconciliation for {dates[i]}")
    geometry_known = np.isfinite(face_x)
    if not np.array_equal(geometry_known, np.isfinite(center) & np.isfinite(width)):
        raise ValueError("A known face in X requires its cross-track midpoint and width")
    if np.any(width[geometry_known] <= 0):
        raise ValueError("Every modeled issue geometry needs positive width")
    strict_count = {str(split): {"days": int(mask.sum()), "cd_events": int(counts[mask].sum())}
                    for split in np.unique(source.split)
                    for mask in [source.strict & (source.split == split)]}
    return Site(name, dates, source.edges[:2], source.split, eligible, source.strict, face_x, center, width,
                source.mining, event_day, source.event_ids, source.xyz[:, :2], source.voxels[:, :2],
                energy, source.explicit_blast, {
                    "geometry": geometry,
                    "seismic_input": "None at inference. Event positions/energies are training labels on the source only"
                                     " and scoring labels on the target. Target outcome, coverage and split do not"
                                     " enter the forecast geometry.",
                    "y_transform": "Use centered Y divided by engineering face width; preserve coordinates outside the corridors.",
                    "eligibility": source.meta["target_ok_rule"],
                    "strict_archival_counts": strict_count,
                    "vertical": "Transfer only projected XY. Retain the previously defined catalog inclusion region;"
                                " no Z features or seam-relative height are fitted because common vertical ties remain unresolved.",
                    "catalog_region": "Inherited from the frozen 5 m XYZ research definition and projected to XY."
                                      " No grid bounds were fitted to target outcomes in this transfer run.",
                    "advance_columns": list(catalog.MINING_COLUMNS),
                    "advancement_lag_days": REPORT_LAG.days,
                    "catalog_dates": [dates[0], dates[-1]],
                    "sources_sha256": {**source.source_hashes, CATALOG_MODULE.relative_to(WORKSPACE).as_posix(): source_hash(CATALOG_MODULE)},
                })


def main():
    for name in ("6306", "1208"):
        site = load_site(name)
        labels = np.bincount(site.event_day[site.event_energy >= ENERGY_THRESHOLD_J], minlength=len(site.dates))
        mask = site.eligible & np.isfinite(site.face_x)
        print(json.dumps({"site": name, "provenance": site.provenance, "target_days": int(mask.sum()),
                          "target_events": int(labels[mask].sum())}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
