import unittest
import numpy as np
import run
import settings as cfg


class GaussianTests(unittest.TestCase):
    def setUp(self):
        self.edges = {"X":np.array([0.,5.,10.]),"Y":np.array([0.,5.,10.]),
                      "Z":np.array([-10.,-5.,-.7,0.])}

    def test_upper_boundary_and_outside(self):
        self.assertEqual(run.bin_index(self.edges["X"],10),1)
        with self.assertRaises(ValueError):
            run.bin_index(self.edges["X"],10.01)

    def test_zero_sigma(self):
        ids,w = run.kernel(self.edges["X"],1,0)
        np.testing.assert_array_equal(ids,[0])
        np.testing.assert_array_equal(w,[1])

    def test_partial_cell_and_mass(self):
        ids,w=run.kernel(self.edges["Z"],-.1,4)
        self.assertTrue(np.all(w>0))
        self.assertAlmostEqual(w.sum(),1)
        self.assertIn(2,ids)

    def test_conservation_and_empty(self):
        for points in (np.empty((0,5)),np.array([[0,1,2,-.2,100],[1,9,8,-9,np.nan]])):
            for view in run.VIEWS:
                raw,smooth=run.fields(points,self.edges,view)
                np.testing.assert_allclose(raw.sum(axis=(1,2)),smooth.sum(axis=(1,2)),atol=1e-10)
                self.assertEqual(raw[0].sum(),len(points))
                self.assertEqual(raw[1].sum(),100 if len(points) else 0)

    def test_independent_views(self):
        points=np.array([[0,1,2,-.2,100]])
        before=run.fields(points,self.edges,"XZ")[1]
        old=cfg.BANDWIDTH_M["XY"]
        try:
            cfg.BANDWIDTH_M["XY"]=(0,0)
            np.testing.assert_array_equal(before,run.fields(points,self.edges,"XZ")[1])
        finally:
            cfg.BANDWIDTH_M["XY"]=old


if __name__=="__main__":
    unittest.main()
