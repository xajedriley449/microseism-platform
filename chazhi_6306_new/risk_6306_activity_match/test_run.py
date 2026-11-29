"""Run from the package directory with python -m unittest -v."""
import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

import run


class MatchedRankingTest(unittest.TestCase):
    def test_density_and_exclusions(self):
        d = np.array([1., 1.5, 1.50001, 0., 2./3.])
        self.assertEqual(run.eligibility(0, 1, {0}, d), "matched")
        self.assertEqual(run.eligibility(0, 4, {0}, d), "matched")
        self.assertEqual(run.eligibility(0, 2, {0}, d), "outside_density_ratio")
        self.assertEqual(run.eligibility(0, 0, {0}, d), "same_voxel")
        self.assertEqual(run.eligibility(0, 1, {0, 1}, d), "also_high_today")
        self.assertEqual(run.eligibility(3, 0, {3}, d), "no_recent_small")

    def test_frozen_history_and_prior(self):
        dates = pd.to_datetime(["2022-12-20","2022-12-23","2022-12-31","2023-01-01",
                                "2023-01-03","2023-01-04"])
        e = pd.DataFrame(dict(date=dates, cell=[0,0,1,1,0,0],
                              energy=[1e5, 500., 1000., 1e5, 50., 999.]))
        issue = pd.Timestamp("2023-01-03")
        tr = pd.DatetimeIndex([pd.Timestamp("2022-12-20"), pd.Timestamp("2022-12-23")])
        volume = np.array([2., 1.])
        fraction, prior = run.training_fields(e, tr, volume)
        self.assertAlmostEqual(fraction[0], (1 + 20*.5)/(2 + 20))
        self.assertAlmostEqual(fraction[1], .5)
        count, d, h = run.history_fields(e, issue, volume, prior)
        np.testing.assert_array_equal(count, [0,1])
        np.testing.assert_array_equal(d, [0.,1.])
        self.assertGreater(h[1], h[0])
        altered = e.copy()
        altered.loc[altered.date >= issue, ["cell","energy"]] = [1, 500000.]
        for left, right in zip((count,d,h), run.history_fields(altered, issue, volume, prior)):
            np.testing.assert_array_equal(left, right)
        for left, right in zip((fraction,prior), run.training_fields(altered, tr, volume)):
            np.testing.assert_array_equal(left, right)

    def test_controls_are_voxels_and_ties_are_half(self):
        record = SimpleNamespace(event_date="2023-01-05", issue="2023-01-03",
                                 energy_J=1e5, event_id="fixed-id", lead_day=3,
                                 x_bin=0,y_bin=0,z_bin=0)
        cells = np.array([0,0,1,1,2,3])
        events = pd.DataFrame(dict(date=pd.Timestamp(record.event_date), raw_row=np.arange(2,8),
                                   clock="10:00:00", x_bin=0, y_bin=0, z_bin=cells, cell=cells,
                                   energy=[1e5,500,100,200,300,400]))
        vp = np.ones(4)
        counts = np.array([3,3,3,20])
        scores = dict(model=np.array([2.,1.,2.,7.]), hotspot=np.array([1.,2.,0.,3.]),
                      fraction=np.array([0.,1.,1.,1.]))
        s, p = run.compare_case("A", record, events, vp, counts, counts, scores)
        self.assertEqual(s["matched_voxels"], 2)
        self.assertEqual(s["matched_ordinary_events"], 3)
        self.assertEqual(s["same_voxel_ordinary_events"], 1)
        self.assertAlmostEqual(s["model_rank"], .75)
        self.assertAlmostEqual(s["hotspot_rank"], .5)
        self.assertAlmostEqual(s["fraction_rank"], 0.)
        self.assertTrue(any(c["control_raw_rows"] == "4|5" for c in p))
        s, _ = run.compare_case("A", record, events, vp, counts*0, counts*0, scores)
        self.assertEqual(s["matched_voxels"],0)
        self.assertTrue(np.isnan(s["model_rank"]))

    def test_per_event_averaging(self):
        events = pd.DataFrame(dict(period=["A","A","B"], matched_voxels=[1,9,0],
                                   model_rank=[1.,0.,np.nan], model_minus_fraction=[.5,-.25,np.nan]))
        s = run.summarize(events).set_index("period")
        self.assertAlmostEqual(s.loc["all","model_mean_rank"], .5)
        self.assertAlmostEqual(s.loc["A","model_minus_fraction_leave_one_out_min"], -.25)
        self.assertEqual(s.loc["B","comparable_high"],0)
        self.assertTrue(np.isnan(s.loc["B","model_mean_rank"]))

    def test_true_xyz_and_misaligned_forecast(self):
        fields = np.zeros((2,3,2,3,4),dtype="float32")
        fields[0,0,0,1,2] = 1
        fields[0,2,1,1,2] = 4
        views = {key: np.stack([f.sum(axes) for f in fields]) for key,axes in run.VIEWS.items()}
        xyz = run.verify_maps(fields,0,views,(2,3,4))
        self.assertEqual(xyz[0,1,2],1)
        self.assertEqual(xyz[1,1,2],4)
        with self.assertRaises(AssertionError):
            run.verify_maps(fields[::-1],0,views,(2,3,4))


if __name__ == "__main__":
    unittest.main()
