import unittest,copy
import numpy as np
import pandas as pd
from core import ROOT,load,classify,canonical_profiles,bin_profile,grid_spec,assign,propose_bounds,idw_weights,geology_field,aggregate_events


class CoarseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg=load(ROOT/'config.json');cls.c=load(ROOT/'inputs/all_eight_collars.json');cls.r=load(ROOT/'inputs/all_eight_intervals.json')
        cls.profiles,cls.anchors=canonical_profiles(cls.r,cls.c,load(ROOT/'inputs/report_lithology_links.json'),cls.cfg)

    def test_coarse_mapping_no_hardness_order(self):
        self.assertEqual(classify('细粒砂岩'),classify('粗粒砂岩'))
        self.assertEqual(classify('粘土质粉砂岩'),3)
        self.assertEqual(classify('粉细砂岩互层'),4)
        self.assertEqual(classify('无芯'),0)
        self.assertEqual(classify('3上煤',split=True),4)

    def test_thin_coal_conserved_across_cell_boundary(self):
        p=[{'class_id':1,'conditional_bottom_z_m':-652.,'conditional_top_z_m':-647.}]
        f=bin_profile(p,[-700,-650,-600]);self.assertAlmostEqual(f[0,1],.04);self.assertAlmostEqual(f[1,1],.06)
        self.assertAlmostEqual((f[:,1]*50).sum(),5);np.testing.assert_allclose(f.sum(1),1)

    def test_outside_not_clipped_and_max_included(self):
        s=grid_spec([0,0,0],[100,100,100],[50,50,50]);a,i,ids=assign([[-.001,0,0],[100,100,100],[100.001,0,0],[50,0,0]],s)
        self.assertEqual(ids.tolist(),[-1,7,-1,1]);self.assertTrue((i[[0,2]]==-1).all())

    def test_future_extreme_does_not_change_domain(self):
        d=pd.DataFrame({'timestamp':['2021-01-01T00:00:00+08:00','2023-01-01T00:00:00+08:00'],'local_x_m':[100,1e8],'local_y_m':[100,-1e8],'z_m':[-600,1e8]})
        a,b,h=propose_bounds(d,self.cfg);c,e,_=propose_bounds(d.iloc[:1],self.cfg)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,e);self.assertEqual(h.tolist(),[True,False])

    def test_source_exact_and_empty_support(self):
        o,w,d=idw_weights([[0,0],[100,100]],[[0,0],[10,0]],radius=20)
        np.testing.assert_allclose(w[0],[1,0]);np.testing.assert_allclose(w[1],0)

    def test_unknown_not_renormalized_away(self):
        f1=bin_profile([{'class_id':2,'conditional_bottom_z_m':0,'conditional_top_z_m':10}],[0,50])
        f2=bin_profile([],[0,50]);avg=.5*f1+.5*f2
        self.assertAlmostEqual(avg[0,2],.1);self.assertAlmostEqual(avg[0,0],.9)

    def test_canonical_no_duplicate_banks_and_no_invented_6d3_coal(self):
        self.assertEqual(len(self.profiles),520);self.assertEqual(len(self.anchors),7)
        self.assertNotIn('6D3',{a['borehole_id'] for a in self.anchors})
        for h in self.cfg['canonical_bank_by_hole']:
            p=[r for r in self.profiles if r['borehole_id']==h]
            self.assertEqual(len(set(r['bank'] for r in p)),1)
            for a,b in zip(p[:-1],p[1:]):self.assertAlmostEqual(a['bottom_depth_m'],b['top_depth_m'])
        gaps=[r for r in self.profiles if r['raw_lithology']=='无芯'];self.assertTrue(all(r['class_id']==0 for r in gaps))

    def test_small_discrepancy_is_explicit_and_raw_unchanged(self):
        before=copy.deepcopy(self.r);p,a=canonical_profiles(self.r,self.c,[],self.cfg)
        self.assertEqual(self.r,before)
        r=next(r for r in p if r['interval_id']=='补35:drilling:3B6')
        self.assertAlmostEqual(r['interval_thickness_m'],7.65);self.assertAlmostEqual(r['source_printed_thickness_m'],6.80)
        self.assertTrue(r['small_discrepancy_approximated'])

    def test_per_band_aggregation_preserves_high_energy_and_local_date(self):
        d=pd.DataFrame({'event_id':['a','b','c','d'],'timestamp':['2021-01-01T18:00:00Z']*4,'energy_j':[900,1000,100000,200000]})
        v=aggregate_events(d,np.array([0,0,0,-1]),[1000,10000,100000])
        self.assertEqual(v.day.unique().tolist(),['2021-01-02']);self.assertEqual(v['count'].sum(),3)
        self.assertEqual(v.energy_sum_j.sum(),101900);self.assertEqual(v.loc[v.energy_band==3,'count'].item(),1)

    def test_tensor_finite_and_unknown_outside_hull(self):
        spec=grid_spec([-300,-500,-750],[1800,800,-350],[100,100,50]);f=geology_field(self.profiles,self.c,self.anchors,spec,self.cfg)
        a=f['static_features'];self.assertEqual(a.shape,(8,8,13,21));self.assertTrue(np.isfinite(a).all())
        np.testing.assert_allclose(a[:5].sum(0),1,atol=1e-6)
        missing=~f['lithology_xy_supported'];self.assertTrue(missing.any());np.testing.assert_allclose(a[4][:,missing],1)

    def test_history_tensor_excludes_forecast_day(self):
        from data_adapter import dense_history
        d=pd.DataFrame({'day':['2021-12-30','2021-12-31','2022-01-01'],'voxel_id':[0,0,0],
                        'energy_band':[0,3,3],'count':[2,1,99],'energy_sum_j':[900,100000,9999999]})
        a,days=dense_history(d,[1,1,1],'2022-01-01',3,False)
        self.assertEqual(days,['2021-12-29','2021-12-30','2021-12-31'])
        self.assertEqual(a[:,:4].sum(),3);self.assertEqual(a[:,4:].sum(),100900)
        self.assertEqual(a[0].sum(),0);self.assertEqual(a[2,3,0,0,0],1)


if __name__=='__main__':unittest.main()
