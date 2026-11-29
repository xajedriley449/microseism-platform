import unittest
from datetime import date

import numpy as np

from run import DAY, FEATURES, Event, angles, clock, errors, peak, persistence, sample


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2022,6,1)

    def event(self, days, energy=1000, hour=3, row=0):
        return Event(self.day+days*DAY,row,(10,20,-600),hour,energy)

    def test_history_ends_before_origin(self):
        past = self.event(-1)
        groups = {past.day:[past]}
        before = sample(groups,self.day,7)
        for event in (self.event(0,1e5,hour=0),self.event(1,1e6),self.event(2,1e7)):
            groups[event.day] = [event]
        np.testing.assert_array_equal(before,sample(groups,self.day,7))
        self.assertEqual(peak(groups[self.day]).energy,1e5)

    def test_window_overlap_and_oldest_day(self):
        old, recent = self.event(-9),self.event(-3)
        x = sample({old.day:[old],recent.day:[recent]},self.day,7)
        counts = np.expm1(x[:-2].reshape(7,len(FEATURES))[:,0])
        np.testing.assert_allclose(counts,[1,0,0,0,1,1,1])

    def test_ties(self):
        later = self.event(0,hour=5)
        a = self.event(0,hour=4,row=2)
        b = self.event(0,hour=4,row=1)
        self.assertEqual(peak([later,a,b]),b)
        self.assertIsNone(peak([]))

    def test_empty_history(self):
        x = sample({},self.day,1)
        self.assertEqual(x.size,len(FEATURES)+2)
        self.assertEqual(x[-1],1)
        self.assertTrue(np.isnan(x[-2]))
        fallback = np.array([1.,2.,3.,4.,5.])
        p, used = persistence({},self.day,1,fallback)
        self.assertTrue(used)
        np.testing.assert_array_equal(p,fallback)

    def test_clock_wrap(self):
        self.assertAlmostEqual(float(clock(*angles(23.9),12)),23.9)
        self.assertEqual(float(clock(0,0,12)),12.)
        p = self.event(0,hour=23+55/60).target()
        y = self.event(0,hour=5/60).target()
        self.assertAlmostEqual(errors(y[None],p[None])[0,1],10/60)


if __name__ == "__main__":
    unittest.main()
