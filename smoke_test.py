"""Exercise the research code with small inputs and no workface records."""

from pathlib import Path
import runpy
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
SPATIAL = ROOT / "chazhi_st_spatial_detail"
sys.path.insert(0, str(SPATIAL))

from pooled_spatial_data import aggregate
from run_cold_start import MIX_WEIGHTS, PLAN_ARMS, mixed_mass


def main():
    identities = np.eye(len(PLAN_ARMS))
    fields = dict(zip(PLAN_ARMS, identities, strict=True))
    counts = np.arange(1, len(PLAN_ARMS) + 1, dtype=float)
    mix = mixed_mass(fields, counts)
    expected = MIX_WEIGHTS * counts
    np.testing.assert_allclose(mix, expected / expected.sum())
    np.testing.assert_allclose((mix * expected.sum()).sum(), expected.sum())

    history = np.arange(2 * 3 * 7 * 2, dtype=float).reshape(2, 3, 7, 2)
    counts = np.arange(14, dtype=float).reshape(7, 2)
    known = np.ones((7, 2), dtype=bool)
    order = [2, 5, 0, 1, 3, 6, 4]
    for ordered, shuffled in zip(aggregate(history, counts, known),
                                 aggregate(history[..., order, :], counts[order], known[order]), strict=True):
        np.testing.assert_allclose(ordered, shuffled)

    correct = runpy.run_path(str(SPATIAL / "next_experiments/triview_loo/run_loo.py"))["bounded_correction"]
    original = np.arange(1., 25.).reshape(2, 3, 4)
    original /= original.sum()
    corrected = correct(original, original[::-1].copy(), original[:, ::-1].copy())
    np.testing.assert_allclose(corrected.sum(), 1)
    assert (corrected > 0).all()
    assert .5 * np.abs(corrected.sum(axis=2) - original.sum(axis=2)).sum() <= .020001
    print("Engineering mixture, unordered history and 3D marginal constraint passed.")


if __name__ == "__main__":
    main()
