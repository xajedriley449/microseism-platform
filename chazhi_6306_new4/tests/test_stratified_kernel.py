import sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from stratified_kernel import integration_grid,adjusted_subinterval_mass,interval_index,canonical_layer_index,StratifiedKDE,soft_label
from kde_borehole170 import axis_kernel,load_layers,assign_layer
from domain_data import build_data
from run_fouryear_xyz_projection import build_sparse_xyz,kde_train_mean,kde_probability

def test_tau1_and_mass_conservation_with_thin_layers():
 z=np.array([0.,5.,10.]);g=np.array([0.,3.08,5.,8.93,10.]);r=np.linspace(0,10,4);q=integration_grid(z,g,r);k=axis_kernel(2,2)
 for tau in (1,.5,.25,0):
  a=adjusted_subinterval_mass(k,z,q,0,0,q['geo'],tau);base=k[q['voxel'],0]*q['dz']/5
  assert abs(a.sum()-base.sum())<1e-12
  if tau==1:np.testing.assert_allclose(a,base,atol=1e-14)
  if tau==0:assert np.all(a[q['geo']!=0]==0)
def test_boundary_assignment_and_same_lithology_not_merged():
 e=np.array([-10.,-5.,-2.,0.]);assert interval_index(-5,e)==1 and interval_index(-10,e)==0 and interval_index(0,e)==2
 # 相同岩性名称不参与API；不同层位索引保持不同。
 assert interval_index(-7,e)!=interval_index(-3,e)

class RealDomainKernelTests(unittest.TestCase):
 @classmethod
 def setUpClass(c):
  c.d=build_data();c.rec=build_sparse_xyz(c.d,c.d.z_edges);c.layers=load_layers();c.k=StratifiedKDE(c.d,c.rec,c.layers,c.d.splits['train'])
 def test_canonical_layer_mapping_and_boundaries(self):
  for j,L in enumerate(self.layers):
   self.assertEqual(canonical_layer_index((L['top_z_m']+L['bottom_z_m'])/2,self.layers),j)
   self.assertEqual(assign_layer((L['top_z_m']+L['bottom_z_m'])/2,self.layers),j)
   self.assertEqual(canonical_layer_index(L['top_z_m'],self.layers),j)
  self.assertEqual(self.k.grid['canonical_geo'][0],14);self.assertEqual(self.k.grid['canonical_geo'][-1],0)
 def test_sparse_dense_projection_and_mass_all_candidates(self):
  i=int(np.where(self.d.days=='2023-04-18')[0][0]);targets=[(0,0,0),(self.k.nz-1,self.k.ny-1,self.k.nx-1),(self.k.nz//2,self.k.ny//2,self.k.nx//2)]
  for scheme in ('G','R'):
   for tau in (1.,.5,.25,0.):
    a=self.k.sparse_level(i,2,scheme,tau,targets);p,native,recon,parts,fb=self.k.level(i,2,scheme,tau);xz,yz=self.k.projections(i,2,scheme,tau)
    np.testing.assert_allclose(a[0],[p[z,y,x] for z,y,x in targets],rtol=2e-13,atol=2e-15);np.testing.assert_allclose(a[1],[p[:,y,x].sum() for z,y,x in targets],rtol=2e-13,atol=2e-15)
    self.assertAlmostEqual(p.sum(),1.,12);self.assertAlmostEqual(xz.sum(),1.,12);self.assertAlmostEqual(yz.sum(),1.,12);np.testing.assert_allclose(xz,p.sum(1),rtol=2e-13,atol=2e-15);np.testing.assert_allclose(yz,p.sum(2),rtol=2e-13,atol=2e-15)
    self.assertAlmostEqual(native.sum(),1.,12);self.assertAlmostEqual(recon.sum(),1.,12);self.assertAlmostEqual(sum(parts[x].sum() for x in ('train','recent','background')),1.,12)
 def test_k0_matches_formal_kde_and_native_reconstruction(self):
  i=int(np.where(self.d.days=='2023-06-09')[0][0]);volume=np.diff(self.d.z_edges)[:,None,None]*self.d.areas[None];shape=(4,self.k.nz,self.k.ny,self.k.nx);mean=kde_train_mean(self.d,self.rec,shape);ref=kde_probability(self.d,self.rec,i,mean,volume,10)
  for g in range(4):
   p,native,recon,parts,fb=self.k.level(i,g,'G',1.);np.testing.assert_allclose(p,ref[g],rtol=1e-6,atol=1e-12);np.testing.assert_allclose(native,recon,rtol=2e-13,atol=2e-15)
 def test_hard_label_exact_layers_and_no_history(self):
  i=int(np.where(self.d.days=='2023-06-09')[0][0]);p,n,c=soft_label(self.d,i,self.layers,'G',0.,self.k);self.assertEqual(int(c.sum()),len(self.d.events[i]));self.assertAlmostEqual(p.sum(),c.sum(),10)
  actual=np.zeros((4,15),int)
  for e in self.d.events[i]:actual[e[0],assign_layer(e[8],self.layers)]+=e[4]
  np.testing.assert_allclose(n,actual,atol=1e-12)