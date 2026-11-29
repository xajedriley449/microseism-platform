import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import ezdxf

spec = importlib.util.spec_from_file_location("native", Path(__file__).with_name("run_native.py"))
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)


class NativeTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_arbitrary_wcs_unit_header_and_global_grid(self):
        doc = ezdxf.new(); doc.units = 4
        m = doc.modelspace()
        c = (13640501.6, -15784117.2)
        m.add_mtext("63上06工作面", dxfattribs={"insert": c})
        m.add_line((c[0]-20,c[1]), (c[0]+20,c[1]), dxfattribs={"layer":"煤巷"})
        m.add_line((0, 0), (100, 100), dxfattribs={"layer":"经纬网"})
        m.add_text("39489000", dxfattribs={"insert":(0, 0),"layer":"经纬网"})
        source = self.root/'source.dxf'; doc.saveas(source)
        before = source.read_bytes()
        out = self.root/'out'
        r = native.extract(source, out, radius=100, make_plot=False)
        self.assertEqual(source.read_bytes(), before)
        self.assertEqual(r['status'], 'NATIVE_EVIDENCE_EXTRACTED_UNREGISTERED')
        self.assertFalse(r['units_scaled']); self.assertFalse(r['seismic_overlay_performed'])
        self.assertFalse(r['face_aligned_rotation_applied'])
        region = json.loads((out/'native_region_001.jsonl').read_text())
        self.assertEqual(region['cad_wcs_xyz'][0], [c[0]-20, c[1], 0.])
        grid = json.loads((out/'coordinate_grid_001.jsonl').read_text())
        self.assertEqual(grid['cad_wcs_xyz'][0], [0., 0., 0.])
        metadata = json.loads((out/'cad_coordinate_metadata.json').read_text())
        self.assertEqual(metadata['header']['$INSUNITS'], 4)
        self.assertEqual(r['text_count'], 2)

    def test_duplicate_face_anchor_does_not_guess(self):
        doc=ezdxf.new(); m=doc.modelspace()
        for x in (100, 10000): m.add_text("63上06工作面", dxfattribs={"insert":(x, 0)})
        m.add_text("3921000", dxfattribs={"insert":(0, 0),"layer":"经纬网"})
        p=self.root/'source.dxf';doc.saveas(p)
        r=native.extract(p,self.root/'out',make_plot=False)
        self.assertIsNone(r['anchor'])
        self.assertTrue(r['status'].startswith('AMBIGUOUS_FACE_ANCHOR'))
        self.assertTrue((self.root/'out/all_text_001.jsonl').exists())

    def test_fragmentation_preserves_all_segments(self):
        pts=[[float(i),float(i*i),0.] for i in range(3501)]
        parts=list(native.fragmented({'trace':'H'},pts))
        rebuilt=parts[0]['cad_wcs_xyz'][:]
        for prev,part in zip(parts,parts[1:]):
            self.assertEqual(prev['cad_wcs_xyz'][-1],part['cad_wcs_xyz'][0])
            rebuilt.extend(part['cad_wcs_xyz'][1:])
        self.assertEqual(rebuilt,pts)

    def test_chunk_writer_byte_limit_and_reassembly(self):
        w=native.ChunkWriter(self.root,'part',limit=300)
        originals=[{'text':'补37','value':i} for i in range(100)]
        for r in originals:w.write(r)
        w.close()
        loaded=[]
        for name in w.files:
            p=self.root/name
            self.assertLessEqual(p.stat().st_size,300)
            loaded.extend(json.loads(s) for s in p.read_text(encoding='utf-8').splitlines())
        self.assertEqual(loaded,originals)

    def test_no_seismic_config_dependency(self):
        # No project/config is needed: extraction cannot accidentally apply the old origin.
        doc=ezdxf.new();doc.modelspace().add_text('63上06工作面',dxfattribs={'insert':(1,2)})
        p=self.root/'source.dxf';doc.saveas(p)
        r=native.extract(p,self.root/'out',make_plot=False)
        self.assertEqual(r['anchor']['cad_wcs_xyz'],[1.,2.,0.])
        self.assertFalse(r['registration_verified'])


if __name__=='__main__': unittest.main()
