"""Check replay export validation without private catalogue or model files."""
import unittest

import numpy as np

from export_thesis_replay import prepare_case, volume_and_budgets


class ReplayFieldTests(unittest.TestCase):
    def setUp(self):
        self.edges = {"X": np.array([0., 1., 3.]), "Y": np.array([0., 1.]), "Z": np.array([0., 1.])}
        self.probability = np.array([[[.2, .8]]])
        self.expected = 2 * self.probability
        self.description = {"mu": 2., "observed": 1}
        self.event = {"id": "e", "sourceRow": 3, "x": 3., "y": .5, "z": .5}

    def test_boundary_point_and_full_volume(self):
        _, budgets = volume_and_budgets(self.probability, self.edges, (100,))
        case = prepare_case(self.description, self.probability, self.expected, self.edges, [self.event], {},
                            budgets=budgets)
        self.assertEqual(case["events"][0]["cell"], [0, 0, 1])
        self.assertNotIn("cell", self.event)
        self.assertEqual(case["budgets"]["100"], {"fraction": 1., "hits": 1, "expectedCountInVolume": 2.})

    def test_same_count_total_cannot_hide_misplaced_voxel_counts(self):
        with self.assertRaisesRegex(ValueError, "mean times spatial probability"):
            prepare_case(self.description, self.probability, self.expected[:, :, ::-1], self.edges, [self.event], {})

    def test_custom_budget_must_match_physical_volume(self):
        mask = np.ones(self.probability.shape, dtype=bool)
        with self.assertRaisesRegex(ValueError, "Physical fraction disagrees"):
            prepare_case(self.description, self.probability, self.expected, self.edges, [self.event], {},
                         budgets={"5": (mask, .05)})

    def test_invalid_coordinates_fail_before_projection(self):
        with self.assertRaisesRegex(ValueError, "Invalid X coordinate"):
            prepare_case(self.description, self.probability, self.expected, self.edges, [dict(self.event, x=np.nan)], {})
        with self.assertRaisesRegex(ValueError, "Invalid X edges"):
            prepare_case(self.description, self.probability, self.expected,
                         {**self.edges, "X": np.array([0., 3., 1.])}, [self.event], {})
