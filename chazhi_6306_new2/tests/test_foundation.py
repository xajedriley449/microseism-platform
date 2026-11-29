import copy
import datetime as dt
import io
import json
from pathlib import Path
import shutil
import tempfile
import unittest
import zipfile

import numpy as np
import pandas as pd

from src6306.audit import run, old_rotation_check
from src6306.catalog import normalize_catalog, load_catalog, add_bands, parse_time
from src6306.geometry import to_local, to_world, define_grid, assign_voxels, validate_polygon, polygon_contains
from src6306.geology import prepare_geology
from src6306.io import sha256, write_json
from src6306.migrate import migrate

PROJECT = Path(__file__).resolve().parents[1]


def fixture(root):
    root = Path(root)
    for folder in ["config", "data/geometry", "data/geology"]:
        shutil.copytree(PROJECT / folder, root / folder, dirs_exist_ok=True)
    (root / "data/raw").mkdir(parents=True, exist_ok=True)
    (root / "data/reference").mkdir(parents=True, exist_ok=True)
    config = json.loads((root / "config/project.json").read_text(encoding="utf-8"))
    config["transform"]["origin_world_xy_m"] = [1000.0, 2000.0]
    config["transform"]["clockwise_degrees"] = 0
    config["grid"].update(buffer_m=[0, 0, 0], cell_size_m=[50, 50, 25])
    raw = pd.DataFrame({"Data": ["2021-02-14"] * 6 + ["2023-09-05"], "CZAS": ["01:00:00", "02:00:00", "03:00:00", "04:00:00", "05:00:00", "06:00:00", "07:00:00"],
                        "X": [1001, 1002, 1003, 1004, 1005, 1099, 1500], "Y": [2001, 2002, 2003, 2004, 2005, 2099, 2500],
                        "Z": [-49, -48, -47, -46, -45, -1, 100], "ENERGIA": [100, 1000, 10000, 100000, 200000, 1, 500000]})
    raw.to_csv(root / "data/raw/6306_all.csv", index=False)
    write_json(root / "config/project.json", config)
    return config, raw


class CatalogTests(unittest.TestCase):
    def test_xlsx_with_csv_suffix_and_excel_time(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cfg, raw = fixture(root)
            raw["Data"] = pd.to_datetime(raw.Data)
            raw["CZAS"] = [.5] * len(raw)
            buffer = io.BytesIO(); raw.to_excel(buffer, index=False, engine="openpyxl")
            path = root / "data/raw/6306_all.csv"; path.write_bytes(buffer.getvalue())
            events, rejected, duplicates, meta = load_catalog(path, cfg["catalog"])
            self.assertEqual(meta["format"], "xlsx_by_signature")
            self.assertEqual(len(events), len(raw)); self.assertEqual(len(rejected), 0)
            self.assertTrue((events.timestamp.dt.hour == 12).all())

    def test_missing_time_not_imputed_and_exact_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg, raw = fixture(directory)
            raw.loc[0, "CZAS"] = None
            raw = pd.concat([raw, raw.iloc[[1]]], ignore_index=True)
            events, bad, duplicate, _ = normalize_catalog(raw, cfg["catalog"])
            self.assertEqual(len(bad), 1); self.assertEqual(len(duplicate), 1)
            self.assertEqual(len(events), 6)
            self.assertIn("missing_time", bad.iloc[0].reason)

    def test_band_thresholds_are_lower_inclusive(self):
        events = pd.DataFrame({"energy_j": [1, 999.99, 1000, 9999.99, 10000, 99999.99, 100000, 1e8]})
        self.assertEqual(add_bands(events, [1e3, 1e4, 1e5]).energy_band.tolist(), [0, 0, 1, 1, 2, 2, 3, 3])

    def test_stable_ids_ignore_row_order(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg, raw = fixture(directory)
            a = normalize_catalog(raw, cfg["catalog"])[0]
            b = normalize_catalog(raw.iloc[::-1].reset_index(drop=True), cfg["catalog"])[0]
            self.assertEqual(set(a.event_id), set(b.event_id))

    def test_invalid_time_energy_and_coordinates_are_quarantined(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg, raw = fixture(directory)
            raw["X"] = raw.X.astype(float)
            raw.loc[0, "CZAS"] = "24:00:00"; raw.loc[1, "ENERGIA"] = 0; raw.loc[2, "X"] = np.inf
            events, bad, _, _ = normalize_catalog(raw, cfg["catalog"])
            self.assertEqual(len(bad), 3); self.assertEqual(len(events), 4)
        self.assertEqual(parse_time(dt.time(0, 0)).total_seconds(), 0)


class GeometryTests(unittest.TestCase):
    def test_clockwise_rotation_and_inverse(self):
        t = {"origin_world_xy_m": [100, 200], "clockwise_degrees": 90}
        world = np.array([[101, 200], [100, 201], [100, 200]])
        local = to_local(world, t)
        np.testing.assert_allclose(local, [[0, -1], [1, 0], [0, 0]], atol=1e-12)
        np.testing.assert_allclose(to_world(local, t), world, atol=1e-12)

    def test_polygon_boundary_is_inside_and_crossing_rejected(self):
        polygon = validate_polygon([[0, 0], [2, 0], [2, 2], [0, 2]])
        self.assertEqual(polygon_contains([[0, 1], [1, 1], [3, 1]], polygon).tolist(), [True, True, False])
        with self.assertRaises(ValueError):
            validate_polygon([[0, 0], [2, 2], [0, 2], [2, 0]])

    def test_grid_boundary_and_no_clipping_outside(self):
        grid = {"min_xyz_m": [0, 0, 0], "max_xyz_m": [100, 100, 50], "cell_size_xyz_m": [50, 50, 25], "shape_xyz": [2, 2, 2]}
        inside, indices, ids = assign_voxels([[0, 0, 0], [100, 100, 50], [100.00001, 0, 0], [-.001, 0, 0], [50, 50, 25]], grid)
        self.assertEqual(inside.tolist(), [True, True, False, False, True])
        self.assertEqual(ids.tolist(), [0, 7, -1, -1, 7])
        self.assertEqual(indices[2].tolist(), [-1, -1, -1])

    def test_future_outliers_do_not_change_proposal(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg, raw = fixture(directory)
            events = normalize_catalog(raw, cfg["catalog"])[0]
            events["local_x_m"] = events.world_x_m - 1000
            events["local_y_m"] = events.world_y_m - 2000
            a = define_grid(events, cfg["grid"])
            events.loc[events.timestamp.dt.year == 2023, "local_x_m"] = 1e9
            b = define_grid(events, cfg["grid"])
            self.assertEqual(a, b)
            self.assertEqual(a["shape_xyz"], [2, 2, 2])

    def test_changed_frame_invalidates_grid_identity(self):
        cfg = {"bounds_mode": "fixed", "fixed_bounds_local_m": [[0, 10], [0, 10], [0, 10]], "fixed_bounds_source": "test only", "cell_size_m": [5, 5, 5], "status": "DRAFT"}
        a = define_grid(None, cfg, {"angle": 0}); b = define_grid(None, cfg, {"angle": 10})
        self.assertNotEqual(a["grid_id"], b["grid_id"])
        cfg["fixed_bounds_local_m"][0][1] = 11
        with self.assertRaises(ValueError):
            define_grid(None, cfg)

    def test_old_rounding_comparison_is_order_independent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cfg, raw = fixture(root)
            cfg["transform"]["clockwise_degrees"] = 10.28178
            events = normalize_catalog(raw, cfg["catalog"])[0]
            xy = to_local(events[["world_x_m", "world_y_m"]], cfg["transform"])
            events["local_x_m"], events["local_y_m"] = xy[:, 0], xy[:, 1]
            old = pd.DataFrame({"x": np.round(xy[:, 0] + 1000, 4), "y": np.round(xy[:, 1] + 2000, 4), "z": events.z_m, "e": events.energy_j,
                                "t": (events.timestamp - events.timestamp.min()).dt.total_seconds().astype(int)})
            path = root / "old.csv"; old.iloc[::-1].to_csv(path, index=False)
            result = old_rotation_check(events, path, cfg, root)
            self.assertEqual(result["status"], "CONSISTENT_WITH_LEGACY")


class IntegrationTests(unittest.TestCase):
    def test_supplied_control_points_and_face_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cfg, _ = fixture(root)
            (root / cfg["geometry"]["control_points"]).write_text("point_id,world_x_m,world_y_m,expected_local_x_m,expected_local_y_m,source\nA,1000,2000,0,0,test\nB,1100,2000,100,0,test\nC,1000,2100,0,100,test\n", encoding="utf-8")
            (root / cfg["geometry"]["face_polygon"]).write_text("vertex_order,world_x_m,world_y_m,source\n0,1000,2000,test\n1,1100,2000,test\n2,1100,2100,test\n3,1000,2100,test\n", encoding="utf-8")
            _, summary = run(root / "config/project.json", plots=False)
            self.assertTrue(summary["alignment"]["control_points_pass"])
            self.assertEqual(summary["alignment"]["outside_supplied_face_xy"], 1)
            self.assertEqual(summary["alignment"]["high_energy_outside_supplied_face_xy"], 1)

    def test_full_pipeline_conserves_counts_and_marks_unknown_geology(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root)
            output, summary = run(root / "config/project.json", plots=False)
            self.assertEqual(summary["domain"]["outside_events"], 1)
            self.assertEqual(summary["domain"]["outside_high_energy"], 1)
            self.assertEqual(summary["aggregation"]["aggregated_count"], 6)
            self.assertEqual(summary["aggregation"]["aggregated_energy_j"], 311101)
            self.assertEqual(summary["aggregation"]["high_energy_multiple_event_groups"], 1)
            self.assertEqual(summary["geology"]["unknown_volume_fraction"], 1)
            self.assertIsNone(summary["alignment"]["outside_supplied_face_xy"])
            self.assertFalse(summary["training_started"])
            self.assertTrue((output / "feedback.zip").is_file())
            with zipfile.ZipFile(output / "feedback.zip") as z:
                self.assertIsNone(z.testzip())
                self.assertIn("stage01/events_local.csv", z.namelist())

    def test_failure_produces_feedback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); fixture(root)
            (root / "data/raw/6306_all.csv").unlink()
            with self.assertRaises(FileNotFoundError):
                run(root / "config/project.json", plots=False)
            latest = json.loads((root / "outputs/latest.json").read_text())
            self.assertEqual(latest["status"], "FAILED")
            self.assertTrue(Path(latest["feedback"]).exists())

    def test_geological_fraction_and_vertical_hole(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cfg, _ = fixture(root)
            out, summary = run(root / "config/project.json", plots=False); grid = summary["grid"]
            (root / cfg["geology"]["boreholes"]).write_text("borehole_id,world_x_m,world_y_m,collar_z_m,is_vertical,xy_frame_verified,z_datum_verified,source\nB1,1010,2010,10,true,true,true,test\n", encoding="utf-8")
            (root / cfg["geology"]["intervals"]).write_text("borehole_id,from_depth_m,to_depth_m,layer_id,lithology,source\nB1,20,30,L1,sandstone,test\n", encoding="utf-8")
            path = root / cfg["geology"]["voxel_fractions"]
            data = pd.DataFrame([{"grid_id": grid["grid_id"], "ix": 0, "iy": 0, "iz": 0, "layer_id": "L1", "lithology": "sandstone", "volume_fraction": .6, "confidence": .8, "source": "test"}])
            data.to_csv(path, index=False)
            meta, intervals = prepare_geology(root, cfg, grid, out)
            self.assertEqual(intervals.iloc[0].z_top_m, -10)
            self.assertEqual(intervals.iloc[0].z_bottom_m, -20)
            self.assertAlmostEqual(meta["unknown_volume_fraction"], 1 - .6 / 8)
            data.loc[0, "grid_id"] = "WRONG"; data.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                prepare_geology(root, cfg, grid, out)
            data.loc[0, "grid_id"] = grid["grid_id"]
            second = data.iloc[0].copy(); second["layer_id"] = "L2"
            pd.concat([data, pd.DataFrame([second])], ignore_index=True).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                prepare_geology(root, cfg, grid, out)

    def test_unverified_datum_does_not_spatialize_hole(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cfg, _ = fixture(root)
            out, summary = run(root / "config/project.json", plots=False)
            (root / cfg["geology"]["boreholes"]).write_text("borehole_id,world_x_m,world_y_m,collar_z_m,is_vertical,xy_frame_verified,z_datum_verified,source\nB1,1010,2010,10,true,true,false,test\n", encoding="utf-8")
            (root / cfg["geology"]["intervals"]).write_text("borehole_id,from_depth_m,to_depth_m,layer_id,lithology,source\nB1,20,30,L1,sandstone,test\n", encoding="utf-8")
            meta, intervals = prepare_geology(root, cfg, summary["grid"], out)
            self.assertEqual(len(intervals), 0); self.assertEqual(meta["unknown_volume_fraction"], 1)

    def test_overlapping_borehole_intervals_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); cfg, _ = fixture(root)
            out, summary = run(root / "config/project.json", plots=False)
            (root / cfg["geology"]["intervals"]).write_text("borehole_id,from_depth_m,to_depth_m,layer_id,lithology,source\nB1,20,30,L1,sandstone,test\nB1,25,35,L2,mudstone,test\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                prepare_geology(root, cfg, summary["grid"], out)


class MigrationTests(unittest.TestCase):
    def test_copy_only_idempotent_and_conflict_preserves_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); old, new = root / "old", root / "new"
            (old / "data").mkdir(parents=True); source = old / "data/6306_all.csv"; source.write_text("original", encoding="utf-8")
            before = sha256(source)
            first = migrate(old, new, "none"); second = migrate(old, new, "none")
            self.assertEqual(first["files"][0]["status"], "copied_verified")
            self.assertEqual(second["files"][0]["status"], "same_hash_skipped")
            self.assertEqual(sha256(source), before)
            self.assertFalse((old / "outputs").exists())
            (new / "data/raw/6306_all.csv").write_text("different", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                migrate(old, new, "none")
            self.assertEqual(sha256(source), before)

    def test_nested_project_rejected_and_dry_run_no_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); old = root / "old"; (old / "data").mkdir(parents=True)
            (old / "data/6306_all.csv").write_text("test", encoding="utf-8")
            with self.assertRaises(ValueError):
                migrate(old, old / "new", "none")
            migrate(old, root / "new", "none", dry_run=True)
            self.assertFalse((root / "new").exists())


if __name__ == "__main__":
    unittest.main()
