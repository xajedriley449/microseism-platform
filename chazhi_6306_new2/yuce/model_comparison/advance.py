"""Daily advance features using only reports available at the forecast origin."""
import json
import math
from datetime import date, datetime, time, timedelta, timezone

import numpy as np

from dataset import ROOT

FACE = ROOT / "data" / "face_2022H1.json"
DAY = timedelta(days=1)
BEIJING = timezone(timedelta(hours=8))
WINDOW = 3


def load_reports(path):
    reports = []
    content = json.loads(path.read_text(encoding="utf-8-sig"))
    for key, row in content["positions"].items():
        if row["chainage_status"] != "reported_valid":
            continue
        report_day = date.fromisoformat(key)
        chainage = float(row["cumulative_m"])
        if not math.isfinite(chainage):
            raise ValueError(f"Invalid chainage on {report_day}")
        released = row.get("available_at")
        if released:
            released = datetime.fromisoformat(released)
            if released.tzinfo is None:
                released = released.replace(tzinfo=BEIJING)
        reports.append((report_day, chainage, released))
    if not reports:
        raise ValueError("No valid production reports")
    return sorted(reports)


def advance_features(reports, origins, lag, max_gap=3):
    """Average advance in a trailing three-report-day window, in m/day.

    Adjacent available endpoints measure interval displacement. After both
    endpoints arrive, a short interval's mean contributes in proportion to its
    overlap with the requested window. Full coverage is required. NaN means
    unobserved, including a negative chainage correction.
    """
    speeds, available_days, gaps = [], [], []
    for origin in origins:
        as_of = datetime.combine(origin, time.min, BEIJING)
        end = origin - lag * DAY
        start = end - WINDOW * DAY
        known = [(d, m) for d, m, released in reports
                 if d <= end and (released is None or released <= as_of)]
        displacement, covered, gap_used = 0.0, 0, False
        for (left, x0), (right, x1) in zip(known, known[1:]):
            overlap = (min(end, right) - max(start, left)).days
            span = (right - left).days
            if overlap <= 0 or span > max_gap or x1 < x0:
                continue
            covered += overlap
            displacement += (x1 - x0) * overlap / span
            gap_used |= span > 1
        speeds.append(displacement / WINDOW if covered == WINDOW else np.nan)
        available_days.append(covered)
        gaps.append(gap_used)
    return np.array(speeds), np.array(available_days), np.array(gaps)
