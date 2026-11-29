"""关键来源、列分离与几何对应的回归检验。"""
import json
import unittest
from pathlib import Path

from run import ROOT, parse_hole, compare_coal3, number


class BoreholeEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inp = ROOT / 'inputs'
        cls.config = json.loads((inp / 'template_config.json').read_text(encoding='utf-8'))
        reg = json.loads((inp / 'registration.json').read_text(encoding='utf-8'))
        symbols = {r['borehole_id']: r for r in json.loads((inp / 'plan_collar_symbols.json').read_text(encoding='utf-8'))}
        cls.collars, cls.rows, cls.issues = [], [], []
        for hole, spec in cls.config['holes'].items():
            c, rows, _, issues = parse_hole(hole, spec, inp, reg, symbols[hole])
            cls.collars.append(c); cls.rows += rows; cls.issues += issues
        cls.seams = compare_coal3(cls.collars, cls.rows)

    def test_four_collars_match_independent_plan_geometry(self):
        self.assertEqual(len(self.collars), 4)
        for c in self.collars:
            self.assertLess(c['collar_plan_xy_discrepancy_m'], .004)
        self.assertAlmostEqual(next(c for c in self.collars if c['borehole_id'] == '东30')['collar_elevation_m'], 51.51)

    def test_footer_quantities_not_geological_intervals(self):
        ids = {r['interval_id'] for r in self.rows}
        for bad in ['东30:drilling:227', '东30:logging:237', '东30:logging:239', '补37:drilling:6DC']:
            self.assertNotIn(bad, ids)
        self.assertEqual(len(self.rows), 287)

    def test_no_lost_terminal_intervals(self):
        for hole, bank, depth in [('170', 'drilling', 765.42), ('补30', 'drilling', 734.99),
                                  ('补37', 'drilling', 870.45), ('东30', 'logging', 935.45)]:
            self.assertAlmostEqual(max(r['bottom_depth_m'] for r in self.rows if r['borehole_id'] == hole and r['bank'] == bank), depth)

    def test_core_and_composite_not_merged(self):
        expected = {('补30', 'drilling'): (662.95, 5.30), ('补30', 'composite'): (661.80, 5.30),
                    ('补37', 'drilling'): (661.68, 4.94), ('补37', 'composite'): (660.30, 5.40),
                    ('170', 'composite'): (696.77, 5.39), ('东30', 'logging'): (710.37, 4.60)}
        for (hole, bank), (top, thick) in expected.items():
            r = next(r for r in self.seams if r['borehole_id'] == hole and r['bank'] == bank)
            self.assertAlmostEqual(r['top_depth_m'], top)
            self.assertAlmostEqual(r['thickness_m'], thick)

    def test_three_split_thickness_annotations_not_dropped(self):
        expected = {'102D': 1.13, '1059': .94, '1065': 1.00}
        for handle, total in expected.items():
            r = next(r for r in self.rows if r['interval_id'] == '东30:logging:' + handle)
            self.assertEqual(len(r['thickness_refs']), 3)
            self.assertIsNone(r['printed_thickness_m'])
            self.assertAlmostEqual(r['interpreted_gross_thickness_m'], total)
            self.assertAlmostEqual(r['continuity_gap_m'], 0)
            self.assertTrue(any('(' in ref['text'] for ref in r['thickness_refs']))

    def test_five_true_depth_thickness_conflicts_retained(self):
        conflicts = [r for r in self.rows if r['quality_status'] != 'consistent']
        self.assertEqual({r['bottom_ref']['handle'] for r in conflicts}, {'580', '582', '584', '5BE', '5C8'})
        self.assertTrue(all(r['borehole_id'] == '补37' and r['bank'] == 'drilling' for r in conflicts))
        r = next(r for r in conflicts if r['bottom_ref']['handle'] == '580')
        self.assertAlmostEqual(r['printed_thickness_m'], .42)
        self.assertAlmostEqual(r['depth_increment_m'], .82)

    def test_east30_unknown_lithology_stays_unknown(self):
        r = next(r for r in self.rows if r['interval_id'] == '东30:logging:FFD')
        self.assertEqual(r['lithology_text'], '')
        self.assertEqual(r['lithology_state'], 'unknown')

    def test_all_numbers_have_source_handles(self):
        for r in self.rows:
            self.assertAlmostEqual(number(r['bottom_ref']['text']), r['bottom_depth_m'])
            self.assertTrue(r['thickness_refs'])
            self.assertFalse(r['approved_for_voxelization'])

    def test_z_assumptions_not_silently_verified(self):
        self.assertTrue(all(not c['borehole_deviation_verified'] and not c['seismic_z_same_datum_verified'] for c in self.collars))
        r = next(r for r in self.seams if r['borehole_id'] == '170' and r['bank'] == 'composite')
        self.assertAlmostEqual(r['top_z_vertical_assumption_m'], -646.82)


if __name__ == '__main__':
    unittest.main()
