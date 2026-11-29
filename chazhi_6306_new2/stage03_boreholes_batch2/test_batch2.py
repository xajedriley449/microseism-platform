import unittest,json
from run_batch2 import ROOT,read_batch,coverage


class Batch2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c,cls.r,cls.s,cls.i,cls.raw=read_batch(ROOT/'inputs')
        cls.by={r['interval_id']:r for r in cls.r}

    def test_full_record_counts_and_footer_exclusion(self):
        self.assertEqual(len(self.r),812)
        self.assertNotIn('O2-D7:drilling:A40',self.by)
        for hole,bank,depth in [('6D1','drilling',794.05),('6D3','drilling',502.08),('O2-D7','drilling',1054.22),('O2-D7','logging',1050.00),('补35','drilling',775.60)]:
            self.assertAlmostEqual(max(r['bottom_depth_m'] for r in self.r if r['borehole_id']==hole and r['bank']==bank),depth)

    def test_shallow_6d3_has_no_fabricated_coal(self):
        self.assertFalse(any(s['borehole_id']=='6D3' for s in self.s))
        cv,_=coverage(self.c,self.r,self.s);s=next(s for s in cv if s['borehole_id']=='6D3')
        self.assertIsNone(s['coal3_top_depth_m']);self.assertAlmostEqual(s['terminal_z_vertical_assumption_m'],-452.16)

    def test_coal3_source_values(self):
        expected={'6D1':(707.90,713.30,5.40),'O2-D7':(675.13,680.50,5.37),'补35':(708.18,713.30,5.12)}
        for hole,values in expected.items():
            r=next(r for r in self.s if r['borehole_id']==hole and r['bank']=='composite')
            for key,value in zip(['top_depth_m','bottom_depth_m','thickness_m'],values):self.assertAlmostEqual(r[key],value)
        r=next(r for r in self.s if r['borehole_id']=='O2-D7' and r['bank']=='logging')
        self.assertAlmostEqual(r['top_depth_m'],675.53);self.assertAlmostEqual(r['thickness_m'],5.42)

    def test_split_annotations_in_all_three_banks(self):
        for rid,thick in [('O2-D7:drilling:81A',1.00),('O2-D7:logging:AD6B',1.15),('O2-D7:composite:DDBD',1.00),('补35:composite:1B78',3.14)]:
            r=self.by[rid];self.assertEqual(len(r['thickness_refs']),3);self.assertIsNone(r['printed_thickness_m'])
            self.assertAlmostEqual(r['interpreted_gross_thickness_m'],thick);self.assertAlmostEqual(r['continuity_gap_m'],0)
        self.assertEqual(sum(r['thickness_method']=='sum_of_split_printed_components' for r in self.r),9)

    def test_missing_core_kept_unknown(self):
        expected={'6D1:drilling:49E':(168.47,615.01),'O2-D7:drilling:7DE':(139.34,654.48),'补35:drilling:3B8':(135.90,620.00)}
        for rid,(top,bottom) in expected.items():
            r=self.by[rid];self.assertEqual(r['lithology_state'],'no_core')
            self.assertAlmostEqual(r['top_from_bottom_minus_thickness_m'],top);self.assertAlmostEqual(r['bottom_depth_m'],bottom)

    def test_printed_thickness_conflict_retained(self):
        bad=[r for r in self.r if r['quality_status']!='consistent'];self.assertEqual(len(bad),1)
        r=bad[0];self.assertEqual(r['interval_id'],'补35:drilling:3B6')
        self.assertAlmostEqual(r['printed_thickness_m'],6.80);self.assertAlmostEqual(r['depth_increment_m'],7.65)

    def test_xy_discrepancy_not_forced_to_zero(self):
        c=next(c for c in self.c if c['borehole_id']=='O2-D7')
        self.assertAlmostEqual(c['source_X_m'],3921201.02);self.assertAlmostEqual(c['source_Y_m'],20489553.61)
        self.assertGreater(c['collar_plan_xy_discrepancy_m'],1.44);self.assertLess(c['collar_plan_xy_discrepancy_m'],1.45)
        for c in self.c:
            if c['borehole_id']!='O2-D7':self.assertLess(c['collar_plan_xy_discrepancy_m'],.006)

    def test_seven_coal_holes_after_merge(self):
        old=json.loads((ROOT/'inputs/previous_batch/coal3_comparison.json').read_text(encoding='utf-8'))
        holes={s['borehole_id'] for s in old+self.s};self.assertEqual(len(holes),7);self.assertNotIn('6D3',holes)

    def test_no_implicit_geology_approval(self):
        self.assertTrue(all(not r['approved_for_voxelization'] for r in self.r))
        self.assertTrue(all(not c['borehole_deviation_verified'] and not c['seismic_z_same_datum_verified'] for c in self.c))


if __name__=='__main__':unittest.main()
