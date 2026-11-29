import sys,unittest
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from post_high_energy_recurrence import *
class Tests(unittest.TestCase):
 def test_window_endpoints_and_same_timestamp(self):
  self.assertEqual(interval_mask(np.array([0,1,86400,86401]),1,True).tolist(),[False,True,True,False])
  self.assertEqual(interval_mask(np.array([-86400,-1,0]),1,False).tolist(),[True,True,False])
 def test_self_and_same_timestamp_excluded(self):
  t=datetime(2021,1,1,tzinfo=TZ);rows=[]
  for n,(dt,x) in enumerate(((0,0),(0,1),(1,2),(86401,0))):rows.append({'x':x,'y':0,'z':0,'sec':t.timestamp()+dt,'g':3,'energy':1e5,'t':t+timedelta(seconds=dt)})
  self.assertEqual(Catalogue(rows).stats((0,0,0),t,40,1,'D')['count'],1)
 def test_xy_and_xyz_differ(self):
  t=datetime(2021,1,1,tzinfo=TZ);rows=[{'x':0,'y':0,'z':100,'sec':t.timestamp()+1,'g':3,'energy':1e5,'t':t}];c=Catalogue(rows)
  self.assertEqual(c.stats((0,0,0),t,40,1,'D',projection='3D')['count'],0);self.assertEqual(c.stats((0,0,0),t,40,1,'D',projection='XY')['count'],1)
 def test_split_censoring(self):
  self.assertFalse(complete(datetime(2022,1,2,tzinfo=TZ),3,'validation'));self.assertTrue(complete(datetime(2022,1,5,tzinfo=TZ),3,'validation'))
 def test_post_only_checks_right_edge(self):
  self.assertTrue(post_complete(datetime(2022,1,2,tzinfo=TZ),3,'validation'))
  self.assertFalse(post_complete(datetime(2022,12,30,tzinfo=TZ),3,'validation'))
 def test_exclude_anchor_changes_d_cd_all_not_ab(self):
  t=datetime(2021,1,2,tzinfo=TZ);rows=[{'source_row':'D0','x':0,'y':0,'z':0,'sec':t.timestamp(),'g':3,'energy':1e5,'t':t},{'source_row':'A1','x':0,'y':0,'z':0,'sec':t.timestamp()+1,'g':0,'energy':100,'t':t}];c=Catalogue(rows);control=t-timedelta(days=1)
  for group in ('D','CD','all'):self.assertEqual(c.stats((0,0,0),control,40,3,group,exclude_source_row='D0')['count'],c.stats((0,0,0),control,40,3,group)['count']-1)
  self.assertEqual(c.stats((0,0,0),control,40,3,'AB',exclude_source_row='D0')['count'],c.stats((0,0,0),control,40,3,'AB')['count'])
 def test_cd_d_semantics_separate(self):
  self.assertTrue(mask_group(np.array([2]),'CD')[0]);self.assertFalse(mask_group(np.array([2]),'D')[0])
if __name__=='__main__':unittest.main()