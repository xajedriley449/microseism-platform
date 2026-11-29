import sys, unittest
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import face_roi_evaluation as f


class D:
    x_edges=np.array([0.,5.,10.,15.]); y_edges=np.array([0.,5.,10.]); z_edges=np.array([0.,5.,7.])


class FaceRoiTests(unittest.TestCase):
    def test_windows_process_exists_current_and_stale(self):
        if os.name != "nt":
            self.skipTest("Windows lock probe")
        import importlib.util
        spec=importlib.util.spec_from_file_location("face_runner",ROOT/"scripts/run_face_roi_evaluation.py")
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        self.assertTrue(mod.process_exists(os.getpid()))
        self.assertFalse(mod.process_exists(2_000_000_000))
    def test_roi_snap_clip_and_last_layer(self):
        r=f.roi_geometry(D,{"valid":True,"face_u_m":1.,"v_min_m":1.,"v_max_m":6.},100)
        self.assertTrue(r["clipped"]); self.assertEqual(r["xy_mask"].sum(),6)
        v=f.volume_grid(D); self.assertEqual(v.shape,(2,2,3)); self.assertEqual(v[-1,0,0],50)

    def test_dminus1_no_future_fill(self):
        rows={"2022-01-01":{"source_day":"2022-01-01","chainage_status":"interpolated",
              "face_u_m":"1","v_min_m":"0","v_max_m":"2"}}
        q=f.dminus1_face("2022-01-02",rows); self.assertFalse(q["valid"])
        self.assertEqual(q["invalid_reason"],"D_minus_1_not_reported_valid")

    def test_tie_fraction_constant_and_unequal_volume(self):
        v=np.array([2.,2.,2.]); p=np.array([1.,1.,1.])
        a=f.tie_fraction_selection(p,v,1.5)
        np.testing.assert_allclose(a,[.25,.25,.25]); self.assertAlmostEqual(a[0],.25)

    def test_non_tie_partial_boundary(self):
        p=np.array([.8,.2]);v=np.array([1.,3.])
        a=f.tie_fraction_selection(p,v,2.)
        np.testing.assert_allclose(a,[1.,1/3])

    def test_combine_cd_by_lambda(self):
        p=np.array([[[[1.,0.]]],[[[1.,0.]]],[[[1.,0.]]],[[[0.,1.]]]])
        mu=np.array([0,0,3.,1.]); rate,q=f.combine_levels(mu,p,(2,3))
        self.assertEqual(rate,4); np.testing.assert_allclose(q.ravel(),[.75,.25])

    def test_face_reference_normalizes(self):
        p=f.face_reference_probability(D,{"face_u_m":5.,"v_min_m":0.,"v_max_m":10.},
          {"mean_dx_m":0.,"sd_dx_m":5.,"mean_eta":.5,"sd_eta":.2})
        self.assertAlmostEqual(p.sum(),1.); self.assertGreater(p.min(),0)

    def test_zero_probability_and_poisson(self):
        self.assertTrue(np.isinf(f.poisson_nll(0,1))); self.assertEqual(f.poisson_nll(0,0),0)

if __name__=="__main__":unittest.main()