"""Use fault traces from the archived 2023-09 GNSS drawing after its archive date."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import ezdxf
from ezdxf.path import make_path
import numpy as np
from shapely.geometry import LineString, box

from run_geology import (
    CACHE, HERE, ROOT, SHIFTS_YX, choose, delta, digest, load_source,
    read_json, prepare, precise_score, rbf, save_table, score_model, verify_reference, write_json,
)

GNSS = HERE.parent / "gnss"
DRAWING = GNSS / "station_layout.dxf"
REGISTRATION = GNSS / "station_registration.json"
CHECKS = GNSS / "control_points.csv"
FRAME = ROOT / "chazhi_6306_new2/input/sources/cad_registration.json"


LATEST_IMAGE_DAY = "2023-09-15"
FIRST_TARGET_DAY = "2023-09-18"
END_FIT = "2023-10-31"
LAST_TEST = "2024-01-18"
PREFERRED = "精细解释断层"
GENERAL = ("断层", "物探断层")


def image_features(xy, bounds):
    controls = read_json(Path(__file__).with_name("dated_fault_controls.local.json"))
    registration = read_json(REGISTRATION)
    assert registration["native_archive_times"]["TDUPDATE"][:10] == LATEST_IMAGE_DAY
    assert registration["max_independent_control_error_m"] < 1e-5
    assert digest(DRAWING) == registration["dxf_sha256"]
    frame = read_json(FRAME)["world_to_face_local"]
    rotation = np.exp(1j * np.deg2rad(registration["rotation_dwg_to_world_deg"])) * registration["scale"]
    local_rotation = np.exp(-1j * np.deg2rad(frame["clockwise_degrees"]))
    origin = complex(*frame["origin_world_xy_m"])
    domain = box(*bounds)
    traces, inventory = [], []
    for entity in ezdxf.readfile(DRAWING).modelspace():
        layer = entity.dxf.layer
        if layer not in (PREFERRED, *GENERAL) or entity.dxftype() not in (
            "LINE", "LWPOLYLINE", "POLYLINE", "SPLINE", "ARC"
        ):
            continue
        raw = np.array([complex(point.x, point.y) for point in make_path(entity).flattening(0.5)])
        if len(raw) < 2:
            continue
        absolute = (rotation * (raw - complex(*controls["TIE_DWG"])) + complex(*controls["TIE_WORLD"]) - origin) * local_rotation
        line = LineString(np.column_stack((absolute.real, absolute.imag)))
        offset = line.distance(domain)
        if line.length < 12. or offset > 150.:
            continue
        vertices = np.asarray(line.coords)
        traces.append((layer, vertices))
        inventory.append({"handle": entity.dxf.handle, "layer": layer, "length_m": float(line.length),
                          "distance_to_grid_m": float(offset), "cells_in_grid": bool(line.intersects(domain))})
    assert any(layer == PREFERRED for layer, _ in traces)
    features = []
    names = []
    for label, layers in (("interpreted", (PREFERRED,)), ("other", GENERAL)):
        near, signed, tip = layer_metrics(xy, [v for layer, v in traces if layer in layers])
        features.extend((rbf(near, 60.), rbf(near, 150.), np.tanh(signed / 40.) * rbf(near, 120.), rbf(tip, 80.)))
        names.extend(f"{label}_{suffix}" for suffix in ("near60", "near150", "side", "terminal"))
    return np.column_stack(features), tuple(names), inventory, traces


def layer_metrics(xy, traces):
    distance = np.full(len(xy), np.inf)
    signed = np.zeros(len(xy))
    tip = np.full(len(xy), np.inf)
    for line in traces:
        axis = line[-1] - line[0]
        if np.linalg.norm(axis) < 1e-6:
            continue
        if axis[np.argmax(np.abs(axis))] < 0:
            axis *= -1
        for endpoint in (line[0], line[-1]):
            tip = np.minimum(tip, np.linalg.norm(xy - endpoint, axis=1))
        for start, end in zip(line[:-1], line[1:], strict=True):
            vector = end - start
            if vector @ axis < 0:
                start, end, vector = end, start, -vector
            length = np.linalg.norm(vector)
            if length < 1e-4:
                continue
            relative = xy - start
            step = np.clip((relative @ vector) / length**2, 0., 1.)
            dist = np.linalg.norm(relative - step[:, None] * vector, axis=1)
            closer = dist < distance
            distance[closer] = dist[closer]
            signed[closer] = ((vector[0] * relative[:, 1] - vector[1] * relative[:, 0]) / length)[closer]
    assert np.isfinite(distance).all()
    return distance, signed, tip


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as axes:
        edges = tuple(axes[f"{axis}_edges"] for axis in "xyz")
    xx, yy = np.meshgrid(*((values[:-1] + values[1:]) / 2 for values in edges[:2]))
    xy = np.column_stack((xx.ravel(), yy.ravel()))
    x_e, y_e = edges[:2]
    values, names, inventory, traces = image_features(xy, (x_e[0], y_e[0], x_e[-1], y_e[-1]))
    source = load_source(edges)
    baseline = precise_score(source, np.zeros(xx.shape))
    verify_reference(source, baseline)
    selections = {
        "first_post_archive": np.array([FIRST_TARGET_DAY <= item["date"] <= END_FIT for item in source.events]),
        "later_post_archive": np.array([END_FIT < item["date"] <= LAST_TEST for item in source.events]),
        "extension": np.array([item["split"] == "extension" for item in source.events]),
    }
    # choose() reads only events tagged as validation; where they sit in the
    # original experiment, and all other scores, do not enter this fit.
    for event, early in zip(source.events, selections["first_post_archive"], strict=True):
        event["split"] = "validation" if early else "untouched"

    protocol = {
        "analysis": "Chronological check on a 2023-09-15 archived engineering/GNSS map.",
        "evidence": "Drawing archive timestamp and five independent plan-point checks. Historic distribution to the mine operator and physical 3-D fault planes are unverified.",
        "last_image_day": LATEST_IMAGE_DAY,
        "first_eligible_target_day": FIRST_TARGET_DAY,
        "train_end": END_FIT, "study_end": LAST_TEST,
        "selection": "Predefined calendar split and leave-one-calendar-month-out 0.05,0.2,1,4 or disabled, before evaluating dates after 2023-10-31.",
        "eligibility": "Generic planar fault/interpretation layers, excluding explicitly other seam layers; entity length ≥12m and distance to frozen grid ≤150m. Age and exact fault identity of traces are not independently surveyed.",
        "sources": {str(path): digest(path) for path in
                    (DRAWING, REGISTRATION, CHECKS, FRAME, CACHE / "cohort.json", CACHE / "inference_receipt.json")},
        "input_hashes": {"probability_cache_sha256": digest(CACHE / "mass_cache.npy")},
        "training_events": int(selections["first_post_archive"].sum()),
        "post_train_main_events": int(selections["later_post_archive"].sum()),
        "extension_events": int(selections["extension"].sum()),
        "layers_included": dict(Counter(item["layer"] for item in inventory)),
    }
    write_json(out / "protocol.json", protocol)
    save_table(out / "map_entities.csv", inventory)
    scores, models = [], {}
    proposed = {"pretrained_baseline": None, "fault_distance": [0, 1, 4, 5],
                "fault_sides_ends": list(range(8))}
    for name, indices in proposed.items():
        if indices is None:
            scored = baseline
        else:
            model = prepare(source, values[:, indices], tuple(names[i] for i in indices))
            selected, active, reg = choose(model, source)
            scored = score_model(model, source, selected)
            models[name] = {**reg, "coefficients": selected.tolist()}
            if not selected.any():
                models[name]["active_diagnostic"] = {
                    selection: float(delta(model, source, active)[mask].mean()) for selection, mask in selections.items()
                }
        for label, mask in selections.items():
            individual = scored[mask]
            for j in np.flatnonzero(mask):
                item = source.events[j]
                scores.append({"model": name, "cohort": label, "date": item["date"],
                               "event_id": item["event_id"], "band": item["band"],
                               "nll": float(scored[j, 0]), "baseline_nll": float(baseline[j, 0]),
                               "hit_1pct": int(scored[j, 1]), "hit_5pct": int(scored[j, 2])})
        print(name, models.get(name, "baseline"), flush=True)
    save_table(out / "event_scores.csv", scores)
    result = []
    for name in proposed:
        for group in selections:
            rows = [r for r in scores if r["model"] == name and r["cohort"] == group]
            result.append({"model": name, "cohort": group, "events": len(rows),
                           "event_dates": len({r["date"] for r in rows}),
                           "nll": float(np.mean([r["nll"] for r in rows])),
                           "delta_vs_baseline": float(np.mean([r["nll"] - r["baseline_nll"] for r in rows])),
                           "hit_1pct": sum(r["hit_1pct"] for r in rows),
                           "hit_5pct": sum(r["hit_5pct"] for r in rows)})
    save_table(out / "summary.csv", result)
    write_json(out / "selection.json", models)

    shifts = []
    for dy, dx in ((0, 0),) + SHIFTS_YX:
        shifted = np.roll(values.reshape(*xx.shape, -1), (dy, dx), axis=(0, 1)).reshape(values.shape)
        candidate = prepare(source, shifted, names)
        selected, active, lock = choose(candidate, source)
        changes = delta(candidate, source, selected)
        shifts.append({"shift_y": dy, "shift_x": dx, "enabled": lock["enabled"],
                       "early_cv_delta": lock["calendar_cv_delta"],
                       "later_delta": float(changes[selections["later_post_archive"]].mean()),
                       "extension_delta": float(changes[selections["extension"]].mean())})
    save_table(out / "placebos.csv", shifts)
    np.savez_compressed(out / "maps.npz", x=xx[0], y=yy[:, 0],
                        **{n: values[:, i].reshape(xx.shape) for i, n in enumerate(names)},
                        **{f"{'preferred' if layer == PREFERRED else 'generic'}_trace_{i}": geometry
                           for i, (layer, geometry) in enumerate(traces)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=HERE / "dated_2023")
    run(cli.parse_args().out)

