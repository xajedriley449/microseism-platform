import sys,unittest,time,numpy as np,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from spatial_fidelity_review import peaks_gpu,match,clusters,partition_indices,true_bins,nearest_rows,multipeak_pairs
class T(unittest.TestCase):
 def test_peaks_constant_flat_and_two(self):
  q=torch.ones(5,5,5);v=torch.ones_like(q);c=torch.arange(5.)*10
  self.assertEqual(peaks_gpu(q,v,c,c,c),[]);q.zero_();q[1,1,1]=3;q[4,4,4]=2;self.assertEqual(len(peaks_gpu(q,v,c,c,c)),2)
 def test_connected_plateau_and_disconnected_equal(self):
  q=torch.zeros(7,7,7);v=torch.ones_like(q);c=torch.arange(7.)*10;q[2,2,2:4]=3;q[5,5,5]=3;p=peaks_gpu(q,v,c,c,c,nms=0);self.assertEqual([x["plateau_voxels"] for x in p],[2,1]);self.assertEqual(p[0]["index"],(2,2,2))
 def test_compiled_plateau_realistic_shape_timing(self):
  q=torch.zeros(40,80,120);v=torch.ones_like(q);x=torch.arange(120.)*5;y=torch.arange(80.)*5;z=torch.arange(40.)*5;q[2,2,2:8]=3;q[20,30,40]=2;q[35,70,100]=1;t=time.perf_counter();p=peaks_gpu(q,v,x,y,z);elapsed=time.perf_counter()-t;self.assertEqual([(a["index"],a["plateau_voxels"]) for a in p],[((2,2,2),6),((20,30,40),1),((35,70,100),1)]);self.assertLess(elapsed,2.0);print("compiled_peak_seconds",elapsed)
 def test_one_peak_not_two_matches(self):
  p=[{"xyz":[0,0,0]}];self.assertEqual(len(match([(0,0,0),(1,0,0)],p,20)),1)
 def test_cluster(self):
  e=[(2,0,0,0,1,"a",0,0,0),(2,0,0,0,1,"b",10,0,0),(2,0,0,0,1,"c",50,0,0)];self.assertEqual(len(clusters(e)),2)
 def test_nearest_components_and_multipeak(self):
  p=[{"xyz":[1,2,3]},{"xyz":[51,0,10]}];n=nearest_rows([(0,0,0),(50,0,0)],p,2);self.assertAlmostEqual(n[0]["distance_xy"],5**.5);self.assertEqual([x["status"] for x in multipeak_pairs([(0,0,0),(50,0,0)],p,2,20,40)],["both"])
 def test_partition_conservation(self):
  e=np.arange(0,26,5.);lam=torch.arange(125.).reshape(5,5,5)
  for sh in (False,True):
   idx,n=partition_indices(e,e,e,20,sh,lam.device);pred=torch.zeros(n).scatter_add_(0,idx,lam.flatten());self.assertAlmostEqual(float(pred.sum()),float(lam.sum()),4)
if __name__=="__main__":unittest.main()