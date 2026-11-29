"""D−2 work-face X in the canonical local XYZ grid, with dated input traces."""

from collections import Counter
import csv
from datetime import date, timedelta
import hashlib
import json
import math
from pathlib import Path

import numpy as np


PROJECTS = Path(__file__).resolve().parents[3]
LAG = timedelta(days=2)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dated_rows(path, date_column):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        source = list(csv.DictReader(stream))
    rows = {date.fromisoformat(row[date_column]): row for row in source}
    if len(rows) != len(source):
        raise ValueError(f"Duplicate dates in {path}")
    return rows


def finite_chainage(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"Invalid cumulative advance {value!r}")
    return number


def face_6306(site):
    production = PROJECTS / "chazhi_6306_new6/data/reference/production_daily.csv"
    monthly = PROJECTS / "chazhi_6306_new4/data/reference/mining_monthly_calibration.csv"
    ledger = dated_rows(production, "source_day")
    anchor_day = date(2020, 2, 29)
    anchor = dated_rows(monthly, "source_day")[anchor_day]
    anchor_chainage = finite_chainage(anchor["cumulative_m"])
    anchor_x = float(anchor["cad_mid_x_m"])
    report = ledger[anchor_day]
    if report["chainage_valid"] != "1" or not math.isclose(
        finite_chainage(report["cumulative_m"]), anchor_chainage, rel_tol=0, abs_tol=1e-7
    ):
        raise ValueError("6306 first monthly CAD pair disagrees with the production ledger")

    for target in site.dates:
        source_day = target - LAG
        row = ledger.get(source_day)
        current = None
        if source_day < anchor_day:
            state = "before_first_CAD_anchor"
        elif row is None or row["chainage_valid"] != "1" or not row["cumulative_m"]:
            state = "missing_valid_Dminus2_chainage"
        else:
            current = finite_chainage(row["cumulative_m"])
            state = "used" if current >= anchor_chainage - 1e-7 else "below_anchor_chainage"
        x = anchor_x + current - anchor_chainage if state == "used" else None
        yield {
            "date": target.isoformat(), "Dminus2": source_day.isoformat(), "state": state,
            "face_x_m": x, "chainage_m": current,
            "anchor_date": anchor_day.isoformat() if source_day >= anchor_day else None,
            "anchor_chainage_m": anchor_chainage if source_day >= anchor_day else None,
            "anchor_x_m": anchor_x if source_day >= anchor_day else None,
            "source_rows": row["source_rows"] if row is not None else None,
        }


def local_1208_anchors(ledger, path, registration):
    transform = registration["cad_to_workface"]
    if (transform["column_vector_matrix"] != [[0, 1], [-1, 0]]
            or transform["local_x_positive"] != "north along advance"):
        raise ValueError("Unexpected 1208 coordinate convention")
    north_offset = (registration["catalog_to_cad"]["translation_xy_m"][1]
                    - transform["origin_xy_m"][1])
    anchors = {}
    for row in read_json(path)["anchors"]:
        anchor_day = date.fromisoformat(row["date"])
        catalog_row = ledger[anchor_day]
        chainage = finite_chainage(row["cumulative_m"])
        reported = catalog_row["direct_report_cumulative_m"] or catalog_row["cumulative_advance_m"]
        if anchor_day in anchors or not math.isclose(
            finite_chainage(reported), chainage, rel_tol=0, abs_tol=1e-6
        ):
            raise ValueError(f"1208 report and mapped control disagree on {anchor_day}")
        slope, intercept = row["sos_y_from_v"]
        x = sum(slope * v + intercept + north_offset for _, v in row["front_pixels"]) / len(row["front_pixels"])
        anchors[anchor_day] = (chainage, x, row["report"], row["image_sha256"])
    return anchors


def face_1208(site):
    project = PROJECTS / "chazhi_1208_new6"
    ledger = dated_rows(project / "data/source/daily_catalog.csv", "date")
    anchors = local_1208_anchors(
        ledger, project / "config/sixviews_face_anchors.json",
        read_json(project / "data/source/cad_registration.json"),
    )
    anchor_days = sorted(anchors)
    for target in site.dates:
        source_day = target - LAG
        earlier = [day for day in anchor_days if day <= source_day]
        anchor_day = earlier[-1] if earlier else None
        anchor_chainage, anchor_x, anchor_report, image_sha = anchors.get(anchor_day, (None,) * 4)
        row = ledger.get(source_day)
        current = None
        if anchor_day is None:
            state = "before_first_SOS_anchor"
        elif row is None or not row["direct_report_cumulative_m"]:
            state = "missing_direct_Dminus2_chainage"
        else:
            current = finite_chainage(row["direct_report_cumulative_m"])
            state = "used" if current >= anchor_chainage - 1e-6 else "below_anchor_chainage"
        x = anchor_x + current - anchor_chainage if state == "used" else None
        yield {
            "date": target.isoformat(), "Dminus2": source_day.isoformat(), "state": state,
            "face_x_m": x, "chainage_m": current,
            "anchor_date": anchor_day.isoformat() if anchor_day is not None else None,
            "anchor_chainage_m": anchor_chainage, "anchor_x_m": anchor_x,
            "anchor_report": anchor_report, "anchor_image_sha256": image_sha,
            "source_report": row["sos_report_source"] or None if row is not None else None,
        }


def load_face(site):
    """Return work-face X aligned to ``site.dates`` and a JSON-serializable audit."""
    if site.name == "6306":
        trace = list(face_6306(site))
        sources = (
            "chazhi_6306_new6/data/reference/production_daily.csv",
            "chazhi_6306_new4/data/reference/mining_monthly_calibration.csv",
            "chazhi_6306_new6/data/reference/mining_calibration.json",
        )
        mapping = ("The first dated CAD pair (2020-02-29) defines the static local-X offset. "
                   "Uses exact D−2 cumulatives with chainage_valid=1. The CAD date association is inferred, "
                   "and D−2 availability and survey accuracy are unverified.")
    elif site.name == "1208":
        trace = list(face_1208(site))
        sources = (
            "chazhi_1208_new6/data/source/daily_catalog.csv",
            "chazhi_1208_new6/config/sixviews_face_anchors.json",
            "chazhi_1208_new6/data/source/cad_registration.json",
            "chazhi_spatiotemporal_exploration/run_kde_external_1208.py",
            "chazhi_st_cross_workface/cd_transfer/catalog.py",
        )
        mapping = ("Route 1 direct-cumulative ± 1 m/m local X mapping and SOS-to-CAD image midpoint formula. "
                   "For an absolute X, translate the latest mapped SOS anchor dated at or before D−2 by "
                   "the same direct cumulative difference. Missing direct D−2 values and regressions below "
                   "the anchor stay missing. D−2 availability and survey accuracy are unverified.")
    else:
        raise ValueError(f"Unknown workface {site.name}")

    positions = np.array([row["face_x_m"] if row["face_x_m"] is not None else np.nan for row in trace])
    finite = np.isfinite(positions)
    for row, target, used in zip(trace, site.dates, finite, strict=True):
        if (row["date"] != target.isoformat() or date.fromisoformat(row["Dminus2"]) != target - LAG
                or (row["anchor_date"] is not None and row["anchor_date"] > row["Dminus2"])
                or (row["state"] == "used") != used):
            raise ValueError(f"Invalid D−2 date, future anchor, or invalid coordinate for {row['date']}")
        if used and not site.edges[0][0] <= row["face_x_m"] <= site.edges[0][-1]:
            raise ValueError(f"Workface position outside the frozen X domain on {row['date']}")
    coverage = {}
    for cohort, mask in (("primary", site.primary), ("strict", site.strict)):
        coverage[cohort] = {}
        for split in ("train", "validation", "evaluation"):
            selected = mask & (site.split == split)
            coverage[cohort][split] = {"dates": int(selected.sum()), "known": int((selected & finite).sum())}
    audit = {
        "site": site.name, "mapping": mapping, "lag_days": LAG.days, "missing_policy": "NaN, no imputation",
        "relative_offset_rule": "X_D = X_anchor + cumulative_Dminus2 - cumulative_anchor",
        "date_status_counts": dict(Counter(row["state"] for row in trace)),
        "sources_sha256": {rel: hashlib.sha256((PROJECTS / rel).read_bytes()).hexdigest() for rel in sources},
        "coverage": coverage, "dates": trace,
    }
    return positions, audit
