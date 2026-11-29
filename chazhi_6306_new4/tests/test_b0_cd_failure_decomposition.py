import sys,unittest,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from b0_cd_failure_decomposition import *
class Tests(unittest.TestCase):
 def test_group_boundary(self):self.assertEqual(support_group(True,.1),'XY强+Z强');self.assertEqual(support_group(False,.099),'XY弱+Z弱')
 def test_strict_history_and_empty(self):
  d=np.datetime64('2023-01-10');e=[(d-np.timedelta64(1,'D'),0,0,0,'C'),(d,0,0,0,'C'),(d-np.timedelta64(10,'D'),0,0,0,'A')];r=history_stats(e,np.zeros(3),d);self.assertEqual(r['all_count40'],1);self.assertEqual(r['CD_count40'],1);self.assertTrue(np.isnan(r['AB_nearest3d']))
if __name__=='__main__':unittest.main()