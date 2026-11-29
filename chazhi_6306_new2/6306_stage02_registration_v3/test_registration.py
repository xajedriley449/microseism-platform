import copy
import json
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import reproduce as r

ROOT=Path(__file__).resolve().parent


class RegistrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.summary,cls.labels,cls.grid,cls.geometry=r.read_feedback(ROOT/'inputs/native_feedback.zip')

    def test_actual_grid_has_independent_line_checks(self):
        d,e,c=r.verify_grid(self.labels,self.grid)
        self.assertEqual(d['unique_fit_lines'],38)
        self.assertEqual(d['unique_holdout_lines'],20)
        self.assertLess(d['holdout_max_abs_error_m'],.001)
        self.assertLess(d['closed_form_max_abs_error_m'],.001)
        self.assertEqual(d['accepted_label_count'],115)

    def test_malformed_annotations_are_not_silently_corrected(self):
        _,e,_=r.verify_grid(self.labels,self.grid)
        bad={x['original_text']:x for x in e if x['reason']=='numeric_annotation_inconsistent_with_grid_sequence'}
        self.assertEqual(set(bad),{'3993000','3996000'})
        self.assertTrue(all(not x['accepted'] for x in bad.values()))

    def test_text_anchor_is_not_used_as_grid_coordinate(self):
        shifted=copy.deepcopy(self.labels)
        for t in shifted:
            if t['layer']=='经纬网':t['cad_wcs_xyz'][0]+=2
        d,_,_=r.verify_grid(shifted,self.grid)
        self.assertEqual(d['accepted_label_count'],115)
        self.assertLess(d['closed_form_max_abs_error_m'],.001)

    def test_real_events_remain_unchanged_in_local_frame(self):
        e=pd.read_csv(ROOT/'inputs/events_local.csv')
        cfg=json.loads((ROOT/'inputs/project_snapshot.json').read_text(encoding='utf-8-sig'))
        uv=r.world_local(e[['world_x_m','world_y_m']],cfg['transform'])
        self.assertLess(np.max(abs(uv-e[['local_x_m','local_y_m']].to_numpy())),1e-7)
        self.assertEqual(len(e),14156)
        self.assertEqual(int((e.energy_j>=1e5).sum()),56)


if __name__=='__main__':unittest.main()
