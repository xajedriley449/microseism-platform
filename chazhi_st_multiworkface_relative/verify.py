"""Check transfer invariances, face exclusion, and the plan entry on an archived 1208 day."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from data import load_site
from fit_tables import fit_tables
from model import RelativeGaussian, Workface
from predict_plan import run_plan
from run_transfer import CASE_DATE, HERE, frame_on


def verify_coordinate_transfer():
    model = RelativeGaussian((-6.0, 0.18, 65.0), (80.0, 0.4, 31.0))
    x = np.array([-100, -40, 5, 30, 100, 130])
    y = np.array([-80, -35, 0, 20, 73])
    z = np.array([-140, -90, -38, -25, 40])
    roof = np.array([[-115 + row / 4 + col / 2 for col in range(len(y) - 1)] for row in range(len(x) - 1)])
    source_frame = Workface(5, 0, 100)
    target_frame = Workface(1005, 300, 150)
    mass_a = model.field((x, y, z), source_frame, roof_z_xy=roof)
    mass_b = model.field((x + 1000, y * 1.5 + 300, z + 220), target_frame, roof_z_xy=roof + 220)
    np.testing.assert_allclose(mass_a, mass_b, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(mass_a.sum(), 1, rtol=0, atol=1e-14)
    mirrored = model.field((x, -y[::-1], z), Workface(5, 0, 100, cross_sign=-1), roof_z_xy=roof[:, ::-1])
    np.testing.assert_allclose(mass_a, mirrored[:, ::-1], atol=1e-15, rtol=1e-12)


def verify_training_scope(folder):
    columns = ["face_id", "date", "observed_day", "front_x", "center_y", "width"]
    days = pd.DataFrame([
        ("6303", "2020-01-01", 1, 100, 50, 100), ("6304", "2020-01-01", 1, 200, 100, 200),
        ("6304", "2020-01-02", 1, 210, 100, 200), ("6307", "2020-01-01", 1, 5000, 300, 500),
        ("6303", "2030-01-01", 1, 6000, 500, 1000),
    ], columns=columns)
    events = pd.DataFrame([
        ("6303", "2020-01-01", "one", 150, 52, 15000, -560, -660),
        ("6304", "2020-01-01", "two", 180, 140, 20000, -460, -590),
        ("6307", "2020-01-01", "target", 9000, 150, 900000, -500, -506),
        ("6303", "2030-01-01", "future", 9100, 610, 500000, -337, -522),
    ], columns=["face_id", "date", "event_id", "x_m", "y_m", "energy_j", "z_m", "roof_z_m"])
    days_path, events_path = folder / "days.csv", folder / "events.csv"
    days.to_csv(days_path, index=False)
    events.to_csv(events_path, index=False)
    xyz = fit_tables(days_path, events_path, "6307", "2021-12-31", "xyz")
    assert xyz["source_faces"] == ["6303", "6304"] and xyz["training_cd_records"] == 2
    np.testing.assert_allclose(xyz["spatial"]["relative_width"]["means"], [15, 0.11, 115])
    np.testing.assert_allclose(xyz["count_constant"], 2 / 3)


def verify_archived_plan(folder):
    archive = HERE / "results"
    target = load_site("1208")
    day = int(np.flatnonzero(target.dates == CASE_DATE)[0])
    workface = frame_on(target, day)
    packet = json.loads((archive / "source_model.json").read_text(encoding="utf-8"))
    grid = folder / "grid.json"
    grid.write_text(json.dumps({"x_edges": target.edges[0].tolist(), "y_edges": target.edges[1].tolist(),
                                "local_to_map": {"origin": [20_000_000, 4_000_000],
                                                 "matrix": [[0, -1], [1, 0]]}}), encoding="utf-8")
    plan = folder / "plan.csv"
    row = {"date": CASE_DATE, "front_x": workface.front_x, "center_y": workface.center_y, "width": workface.width,
           "advance_sign": workface.advance_sign, "cross_sign": workface.cross_sign}
    row.update(zip(packet["advance_columns"], target.advance[day], strict=True))
    pd.DataFrame([row]).to_csv(plan, index=False)
    output = folder / "archive_check"
    run_plan(packet, grid, plan, output)
    with np.load(archive / "example_maps.npz") as example, np.load(output / f"forecast_{CASE_DATE}.npz") as forecast:
        np.testing.assert_allclose(forecast["conditional_location_mass"], example["relative_width_xy"], atol=1e-14, rtol=1e-12)
        np.testing.assert_allclose(forecast["p_any"], -np.expm1(-forecast["expected_count"]))
        with np.load(output / "cumulative.npz") as total:
            np.testing.assert_allclose(total["p_any"], forecast["p_any"])


if __name__ == "__main__":
    verify_coordinate_transfer()
    with TemporaryDirectory(prefix="transfer_verify_") as scratch:
        verify_training_scope(Path(scratch))
        verify_archived_plan(Path(scratch))
    print("Coordinate, source exclusion, absolute probability, and archived plan checks passed.")
