from __future__ import annotations

import math

import numpy as np

from scripts.run_xy_learned_profile_reporting import top_mask


def test_top_mask_is_fixed_budget_and_deterministic_on_ties():
    field = np.array([[0.4, 0.3], [0.3, 0.0]])
    mask = top_mask(field, 0.5)
    assert mask.sum() == 2
    assert mask.tolist() == [[True, True], [False, False]]


def test_density_to_mass_nll_offset_is_cell_area():
    probability = 2e-4
    density_nll = -math.log(probability / 25.0)
    assert math.isclose(density_nll - math.log(25.0), -math.log(probability), abs_tol=1e-12)