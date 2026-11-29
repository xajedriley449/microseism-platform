"""Register dated SOS map fronts and prepare estimated daily display lines."""

import json
import math


def read_anchors(root, registration, production):
    path = root / "config/sixviews_face_anchors.json"
    entries = json.loads(path.read_text(encoding="utf-8"))["anchors"]
    east_shift, north_shift = registration["catalog_to_cad"]["translation_xy_m"]
    local_east, local_north = registration["cad_to_workface"]["origin_xy_m"]
    if registration["cad_to_workface"]["column_vector_matrix"] != [[0, 1], [-1, 0]]:
        raise ValueError("1208 face-line construction expects the registered north-up local frame")
    anchors = []
    for entry in entries:
        day = entry["date"]
        cumulative = entry["cumulative_m"]
        if not math.isclose(cumulative, production[day]["cumulative"], abs_tol=1e-6):
            raise ValueError(f"Advance source differs from the control on {day}")
        eu, e0 = entry["sos_x_from_u"]
        nv, n0 = entry["sos_y_from_v"]
        endpoints = [
            [nv * v + n0 + north_shift - local_north, local_east - (eu * u + e0 + east_shift)]
            for u, v in entry["front_pixels"]
        ]
        if not 250 < endpoints[0][1] - endpoints[1][1] < 330:
            raise ValueError(f"Unexpected face width or endpoint order on {day}")
        anchors.append({
            "date": day, "cumulative": cumulative, "endpoints": endpoints,
            "x": sum(p[0] for p in endpoints) / 2, "source": entry["report"],
        })
    for previous, current in zip(anchors, anchors[1:]):
        if any(current[key] <= previous[key] for key in ("date", "cumulative", "x")):
            raise ValueError("The dated map controls are not ordered along the advancing face")
    return anchors


def project_front(cumulative, lower, upper):
    if lower is None or upper is None:
        nearest = lower or upper
        delta = cumulative - nearest["cumulative"]
        endpoints = [[x + delta, y] for x, y in nearest["endpoints"]]
        if abs(delta) < 1e-6:
            return endpoints, "unchanged_chainage", "累计进尺同控制日"
        return endpoints, "extrapolated", "进尺外推"
    fraction = (cumulative - lower["cumulative"]) / (upper["cumulative"] - lower["cumulative"])
    endpoints = [
        [a + fraction * (b - a) for a, b in zip(p, q)]
        for p, q in zip(lower["endpoints"], upper["endpoints"])
    ]
    return endpoints, "interpolated", "进尺内插"


def load_positions(root, registration, production, calendar):
    anchors = read_anchors(root, registration, production)
    pending = iter(anchors)
    lower, upper = None, next(pending)
    positions = {}
    gaps = {}
    previous = None
    for row in calendar:
        day = row["day"]
        cumulative = production.get(day, {}).get("cumulative")
        if upper is not None and day == upper["date"]:
            endpoints, kind, label = upper["endpoints"], "mapped", "SOS 日图读线"
            lower, upper = upper, next(pending, None)
        else:
            if cumulative is None:
                gaps[day] = "缺累计进尺"
                continue
            if (
                (lower is not None and cumulative < lower["cumulative"] - 1e-6)
                or (upper is not None and cumulative > upper["cumulative"] + 1e-6)
            ):
                gaps[day] = "累计进尺超出日期控制点的顺序"
                continue
            endpoints, kind, label = project_front(cumulative, lower, upper)
        x = sum(point[0] for point in endpoints) / 2
        if previous is not None and x < previous - 1e-6 and kind != "mapped":
            gaps[day] = "累计进尺回退"
            continue
        position = {
            "endpoints": [[round(v, 4) for v in point] for point in endpoints],
            "x": round(x, 4),
            "kind": kind,
            "label": label,
        }
        if kind == "mapped":
            position["source"] = lower["source"]
        positions[day] = position
        previous = x
    return positions, gaps, anchors
