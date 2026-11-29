import unittest,numpy as np
from src.cd_empty_window_audit import *

class TestEmptyAudit(unittest.TestCase):
 def test_windows_and_bins(self):
  x=np.arange(5);e=complete_windows(5,3);self.assertEqual(e.tolist(),[2,3,4]);np.testing.assert_array_equal(window_sums(x,3,e),[3,6,9]);self.assertEqual(sum(count_bins([0,1,2,3,6]).values()),5)
 def test_binary(self):
  q=binary_scores([0,0,1,1],[0,1,0,1]);self.assertEqual((q['tn'],q['fp'],q['fn'],q['tp']),(1,1,1,1));self.assertEqual(q['persistence_f1'],.5)
 def test_zero_run(self):
  q=longest_zero_run([1,0,0,0,1,0],np.arange(6));self.assertEqual((q['length_days'],q['start'],q['end']),(3,'1','3'))
if __name__=='__main__':unittest.main()