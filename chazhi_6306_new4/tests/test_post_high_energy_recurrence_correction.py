import csv,sys,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from post_high_energy_recurrence import *
class CorrectionTests(unittest.TestCase):
 def test_old_control_window_contains_anchor_and_exclusion(self):
  rows=load_events();cat=Catalogue(rows);by={r['source_row']:r for r in rows}
  with (ROOT/'results/post_high_energy_recurrence_v1/matched_controls.csv').open(encoding='utf-8-sig') as f:old=next(csv.DictReader(f))
  a=by[old['anchor_source_row']];ct=datetime.fromisoformat(old['control_timestamp']);raw=cat.stats((a['x'],a['y'],a['z']),ct,40,3,'CD');cor=cat.stats((a['x'],a['y'],a['z']),ct,40,3,'CD',exclude_source_row=a['source_row']);self.assertEqual(raw['count']-cor['count'],1)
 def test_right_censor_and_endpoint(self):
  t=datetime(2022,12,29,tzinfo=TZ);self.assertFalse(post_complete(t,3,'validation'));self.assertTrue(interval_mask(np.array([3*86400.]),3,True)[0]);self.assertFalse(interval_mask(np.array([0.]),3,True)[0])
if __name__=='__main__':unittest.main()