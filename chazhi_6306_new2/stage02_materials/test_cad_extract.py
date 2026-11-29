"""Synthetic geometry tests only; these are not results for the actual mine DXF."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import ezdxf

spec = importlib.util.spec_from_file_location("cad_extract", Path(__file__).with_name("run.py"))
cad = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cad)


class CADTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.transform = {"origin_world_xy_m": [10000., 20000.], "clockwise_degrees": 0.}
        self.roi = [-100., 100., -100., 100.]

    def tearDown(self):
        self.tmp.cleanup()

    def extract(self, doc):
        p = self.root / "source.dxf"
        doc.saveas(p)
        before = p.read_bytes()
        out = self.root / "output"
        result = cad.extract(p, self.root, out, self.transform, self.roi, make_plot=False)
        self.assertEqual(p.read_bytes(), before)
        rows = {}
        for name in ("direct", "swapped"):
            rows[name] = [json.loads(s) for s in (out / f"geometry_{name}.jsonl").read_text(encoding="utf-8").splitlines()]
        return result, rows

    def test_block_coordinates_and_attribute_are_world_positions(self):
        doc = ezdxf.new()
        b = doc.blocks.new("BOREHOLE")
        b.add_circle((0, 0), 2)
        b.add_attdef("NAME", (3, 2), height=1)
        blockref = doc.modelspace().add_blockref("BOREHOLE", (10010, 20020))
        blockref.add_auto_attribs({"NAME": "补37"})
        _, rows = self.extract(doc)
        text = next(r for r in rows["direct"] if r["text"] == "补37")
        self.assertEqual(text["local_uv_assuming_m"][0], [13., 22.])
        self.assertEqual(text["top_handle"], blockref.dxf.handle)
        self.assertEqual(rows["swapped"], [])
        self.assertTrue(any(r["kind"] == "closed_curve" for r in rows["direct"]))

    def test_nested_block_and_minsert(self):
        doc = ezdxf.new()
        inner = doc.blocks.new("INNER")
        inner.add_point((3, 4))
        outer = doc.blocks.new("OUTER")
        outer.add_blockref("INNER", (10, 20))
        ref = doc.modelspace().add_blockref("OUTER", (10000, 20000),
                    dxfattribs={"row_count": 2, "row_spacing": 40})
        _, rows = self.extract(doc)
        pts = [r["local_uv_assuming_m"][0] for r in rows["direct"]]
        self.assertEqual(sorted(pts), [[13., 24.], [13., 64.]])
        self.assertTrue(all(r["top_handle"] == ref.dxf.handle for r in rows["direct"]))

    def test_swapped_coordinates_are_not_silently_approved(self):
        doc = ezdxf.new()
        doc.modelspace().add_line((20000, 10000), (20010, 10010))
        result, rows = self.extract(doc)
        self.assertFalse(result["registration_verified"])
        self.assertFalse(rows["direct"])
        self.assertEqual(rows["swapped"][0]["local_uv_assuming_m"], [[0., 0.], [10., 10.]])

    def test_long_line_crossing_roi_not_dropped(self):
        doc = ezdxf.new()
        doc.modelspace().add_line((9000, 20000), (11000, 20000))
        _, rows = self.extract(doc)
        self.assertEqual(len(rows["direct"]), 1)

    def test_clockwise_rotation_and_no_roi_match(self):
        self.assertAlmostEqual(cad.local_xy([[0, 2]], {"origin_world_xy_m": [0, 0], "clockwise_degrees": 90})[0][0], 2)
        doc = ezdxf.new()
        doc.modelspace().add_point((0, 0))
        result, _ = self.extract(doc)
        self.assertTrue(result["status"].startswith("NO_ROI_MATCH"))

    def test_curved_polyline_hatch_and_unsupported_logged(self):
        doc = ezdxf.new()
        msp = doc.modelspace()
        msp.add_lwpolyline([(10000, 20000, 1), (10010, 20000, 0)], format="xyb")
        hatch = msp.add_hatch()
        hatch.paths.add_polyline_path([(10000, 20000), (10010, 20000), (10010, 20010)], is_closed=True)
        msp.add_3dface([(10000, 20000, 0), (10010, 20000, 0), (10010, 20010, 0)])
        result, rows = self.extract(doc)
        self.assertEqual(result["unsupported_types"]["3DFACE"], 1)
        self.assertTrue(any(r["type"] == "HATCH" for r in rows["direct"]))
        curve = next(r for r in rows["direct"] if r["type"] == "LWPOLYLINE")
        self.assertGreater(len(curve["cad_wcs_xyz"]), 2)

    def test_existing_output_is_preserved(self):
        doc = ezdxf.new()
        self.extract(doc)
        with self.assertRaises(FileExistsError):
            cad.extract(self.root / "source.dxf", self.root, self.root / "output", self.transform, self.roi)


if __name__ == "__main__":
    unittest.main()
