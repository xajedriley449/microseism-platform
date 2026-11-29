"""Freeze 6306 source parameters and evaluate an engineering-only transfer to 1208."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import load_site
from evaluate import Scorer
from model import EngineeringCount, RelativeGaussian, Workface, physical_uniform


HERE = Path(__file__).resolve().parent
ENERGY_THRESHOLD = 10_000.0
SOURCE_CUTOFF = "2021-12-31"
CASE_DATE = "2023-04-01"
ADVANCE_COLUMNS = ("advance_d2_m", "advance_d4_d2_m", "advance_d8_d2_m")


def frame_on(site, day):
    front, center, width = site.face_x[day], site.y_center[day], site.y_width[day]
    if not np.isfinite([front, center, width]).all() or width <= 0:
        return None
    return Workface(float(front), float(center), float(width), int(getattr(site, "advance_sign", 1)),
                    int(getattr(site, "cross_sign", 1)))


def fit_source(source):
    training = source.eligible & source.strict & (source.dates <= SOURCE_CUTOFF)
    if np.count_nonzero(training) == 0:
        raise ValueError("No eligible source days before the locked cutoff")
    is_cd = np.asarray(source.event_energy) >= ENERGY_THRESHOLD
    cd_total = np.bincount(source.event_day[is_cd], minlength=len(source.dates))
    usable = np.flatnonzero(training[source.event_day] & is_cd)
    locations = {"relative_m": [], "relative_width": []}
    for day in np.unique(source.event_day[usable]):
        frame = frame_on(source, day)
        if frame is None:
            continue
        points = source.event_xy[usable[source.event_day[usable] == day]]
        locations["relative_m"].append(frame.transform(points, "centered_m"))
        locations["relative_width"].append(frame.transform(points, "width_fraction"))
    relative_models = {
        "relative_m": RelativeGaussian.fit(np.concatenate(locations["relative_m"]), "centered_m"),
        "relative_width": RelativeGaussian.fit(np.concatenate(locations["relative_width"]), "width_fraction"),
    }
    count = EngineeringCount.fit(source.advance[training], cd_total[training])
    source_rate = float(cd_total[training].mean())
    if source_rate <= 0:
        raise ValueError("The source baseline needs at least one qualifying training event")
    packet = {
        "schema": "workface_relative_gaussian_v1", "source": source.name, "source_cutoff_inclusive": SOURCE_CUTOFF,
        "energy_threshold_j": ENERGY_THRESHOLD, "training_days": int(training.sum()),
        "training_coverage_policy": "Prior frozen 6306 strict catalog coverage proxy",
        "training_first": str(source.dates[training][0]), "training_last": str(source.dates[training][-1]),
        "training_cd_records": int(cd_total[training].sum()),
        "training_cd_with_frame": sum(len(values) for values in locations["relative_width"]),
        "source_geometry_and_catalog": source.provenance,
        "spatial": {key: asdict(model) for key, model in relative_models.items()},
        "count_constant": source_rate, "count_engineering": asdict(count), "advance_columns": ADVANCE_COLUMNS,
        "dimensions": "XY; longitudinal m from front, transverse signed fraction of full face width",
    }
    return relative_models, count, source_rate, packet


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def evaluate_target(target, output, relative, count, source_rate):
    if np.any(target.dates[target.eligible] <= SOURCE_CUTOFF):
        raise ValueError("The target scoring period intersects the source fit cutoff")
    uniform = physical_uniform(target.edges)
    scores = Scorer(target, output)
    with_front = Scorer(target, output / "with_front")
    prediction_records = []
    engineering_rates = count.forecast(target.advance)
    case = {"x_edges": target.edges[0], "y_edges": target.edges[1], "date": np.asarray(CASE_DATE)}
    for day in range(len(target.dates)):
        frame = frame_on(target, day)
        daily_fields = {
            "uniform": uniform,
            **{arm: model.field(target.edges, frame) if frame is not None else uniform for arm, model in relative.items()},
        }
        daily_fields["relative_width_engineering"] = daily_fields["relative_width"]
        for arm, field in daily_fields.items():
            forecast_rate = float(engineering_rates[day]) if arm == "relative_width_engineering" else source_rate
            if target.eligible[day]:
                scores.add(arm, day, field, forecast_rate)
                if frame is not None:
                    with_front.add(arm, day, field, forecast_rate)
            prediction_records.append({"date": target.dates[day], "arm": arm, "has_engineering_frame": frame is not None,
                                       "front_x": np.nan if frame is None else frame.front_x,
                                       "center_y": np.nan if frame is None else frame.center_y,
                                       "width": np.nan if frame is None else frame.width, "expected_count": forecast_rate})
            if target.dates[day] == CASE_DATE:
                case[f"{arm}_xy"] = field
        if target.dates[day] == CASE_DATE:
            marks = (target.event_day == day) & (target.event_energy >= ENERGY_THRESHOLD)
            case["observed_xy"] = target.event_xy[marks]
            case["face_x"] = np.asarray(np.nan if frame is None else frame.front_x)
            case["face_y_bounds"] = np.asarray([np.nan, np.nan] if frame is None else
                                              [frame.center_y - frame.width / 2, frame.center_y + frame.width / 2])
    pd.DataFrame(prediction_records).to_csv(output / "forecast_rates.csv", index=False)
    summary = scores.finish(reference="uniform")
    if with_front.daily:
        with_front.finish(reference="uniform")
    print(summary.to_string(index=False), flush=True)
    if "uniform_xy" in case:
        np.savez_compressed(output / "example_maps.npz", **case)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = load_site("6306")
    relative, count, rate, packet = fit_source(source)
    write_json(args.output / "source_model.json", packet)
    target = load_site("1208")
    geometry_ready = np.isfinite(target.face_x) & np.isfinite(target.y_center) & np.isfinite(target.y_width)
    scope = {
        "target": target.name, "target_geometry_and_catalog": target.provenance,
        "target_actual_first_extraction": "December 2019, according to the 1208 operating rules",
        "retrospective_scope": "Source fit freezes before this target archive starts, after actual 1208 extraction had begun",
        "target_event_use": "Outcomes used by the scoring and map overlay only, no input, calibration or target-based arm selection",
        "target_geometry": "CAD cut reference and archived D-2 cumulative advance proxy; no matched target event front anchors",
        "target_archive_start": str(target.dates[0]), "target_archive_end": str(target.dates[-1]),
        "scored_days": int(target.eligible.sum()), "scored_days_with_front": int((geometry_ready & target.eligible).sum()),
        "missing_target_frame": "Use physical-area uniform probability; report anchored-only subsection separately",
        "vertical_scope": "XY real replay; seam-relative XYZ projection requires a verified absolute-Z tie and a roof surface",
    }
    write_json(args.output / "protocol.json", scope)
    print(f"6306 frozen at {SOURCE_CUTOFF}: {packet['training_days']} days and {packet['training_cd_with_frame']} positioned C+D", flush=True)
    print(f"1208: {scope['scored_days']} confirmed target dates ({scope['scored_days_with_front']} with engineering front)", flush=True)
    evaluate_target(target, args.output, relative, count, rate)


if __name__ == "__main__":
    main()
