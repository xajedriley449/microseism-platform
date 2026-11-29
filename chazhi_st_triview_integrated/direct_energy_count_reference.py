"""Pair the direct energy predictions with each face's frozen count share."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from direct_energy_data import ENVIRONMENT, THRESHOLDS, load_site
from train_energy_spatial_head import BUDGETS, uniform_hits


ROOT = Path(__file__).resolve().parent
NATIVE_SCORES = ROOT / "energy_spatial_comparison"
KEYS = ("site", "date", "event_id")
HIT_COLUMNS = tuple(f"hit_{budget:g}" for budget in BUDGETS)
REQUIRED = (*KEYS, "observed_j", "model", "nll_mass", *HIT_COLUMNS)
REFERENCE = "frozen_count_share"


def _native_reference(site):
    scores = pd.read_csv(NATIVE_SCORES / site / "evaluation_events.csv",
                         dtype={name: str for name in KEYS}, float_precision="round_trip")
    return scores.loc[scores.model.eq("count_share")].assign(model=REFERENCE)


def _check_zhao_capture(folder, protocol, captures):
    event_capture = pd.DataFrame(captures, columns=("date", "volume_share", "observed_j", "captured_j"))
    index = ["date", "volume_share"]
    previous = pd.read_csv(folder / "energy_location.csv", float_precision="round_trip")
    previous = previous[previous.model.eq(protocol["selected_model"])].set_index(index).sort_index()
    recorded_budgets = previous.index.get_level_values("volume_share").unique()
    current = event_capture[event_capture.volume_share.isin(recorded_budgets)].set_index(index).sort_index()
    pd.testing.assert_index_equal(current.index, previous.index)
    np.testing.assert_allclose(current.observed_j, previous.observed_j, atol=1e-7, rtol=0)
    np.testing.assert_allclose(current.captured_j, previous.count_field_captured_j, atol=1e-7, rtol=0)


def _zhao_reference(site):
    # These archived scripts use sibling imports rather than a Python package.
    directory = str(ENVIRONMENT)
    sys.path.insert(0, directory)
    try:
        import run_energy_fields as archive
    finally:
        sys.path.remove(directory)

    native = load_site(site)
    original = archive.load_site(site, THRESHOLDS[site], zhaolou_local=True)
    field = archive.Fields(original)
    folder = archive.OUTPUT / site
    protocol = json.loads((folder / "protocol.json").read_text(encoding="utf-8"))
    mu, beta, count_arm, location_arm = archive.archive_models(site, original.days)
    if (count_arm, location_arm) != (protocol["count_arm"], protocol["location_arm"]):
        raise ValueError(f"Frozen archive arm selection changed for {site}")
    for direct_edges, original_edges in zip(native.edges_xyz, field.grid.edges, strict=True):
        np.testing.assert_array_equal(direct_edges, original_edges)
    dates = original.days[original.days.split.eq("evaluation")]
    np.testing.assert_array_equal(dates.date.to_numpy(), native.splits["evaluation"])

    scores, captures = [], []
    for row in dates[dates.n_cd.gt(0)].itertuples(index=False):
        target = native.day(row.date)
        observation = field.build(row.day)
        energy, xyz = archive.observed_day(field, row, observation)
        coords = np.column_stack(np.unravel_index(observation.targets, field.grid.shape))
        np.testing.assert_array_equal(energy, target.energy_j)
        np.testing.assert_array_equal(xyz, target.target_xyz_m)
        np.testing.assert_array_equal(coords[:, ::-1], target.targets_zyx)

        rate = archive.expected_counts(observation, beta, mu.loc[row.day])
        probability = rate / rate.sum(dtype=np.float64)
        if not np.isfinite(probability).all() or np.any(probability <= 0):
            raise ValueError(f"Invalid frozen count share on {site}/{row.date}")
        nll = -np.log(probability[observation.targets])
        # The old workface grids have equal physical cell volumes. Use their XYZ
        # flattening as the tie-break, reproducing the published capture scores.
        hits = uniform_hits(rate, observation.targets)
        scores.append(pd.DataFrame({"site": site, "date": row.date, "event_id": target.event_ids,
                                    "model": REFERENCE, "observed_j": energy, "nll_mass": nll,
                                    "nll_density": nll + np.log(field.grid.volume),
                                    **dict(zip(HIT_COLUMNS, hits.astype(np.int8), strict=True))}))
        captures.extend((row.date, budget, energy.sum(), energy[hit].sum())
                        for budget, hit in zip(BUDGETS, hits, strict=True))
    _check_zhao_capture(folder, protocol, captures)
    return pd.concat(scores, ignore_index=True)


def add_count_reference(site, events_frame):
    """Add one frozen count-share score per matching holdout event, without mutation."""
    site = str(site)
    if site not in THRESHOLDS:
        raise ValueError(f"Unknown direct-energy workface {site}")
    missing = set(REQUIRED).difference(events_frame.columns)
    if missing:
        raise ValueError(f"Missing direct energy score columns: {sorted(missing)}")
    scores = events_frame.astype({name: str for name in KEYS})
    if scores.empty or not scores.site.eq(site).all() or scores.model.isna().any() or scores.model.eq(REFERENCE).any():
        raise ValueError(f"Expected new held-out model scores for workface {site}")

    reference = _native_reference(site) if site in ("6306", "1208") else _zhao_reference(site)
    indexed = reference.set_index(list(KEYS), verify_integrity=True).sort_index()
    for group in scores.groupby("model", sort=False):
        actual = group[1].set_index(list(KEYS), verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(actual.index, indexed.index)
        np.testing.assert_array_equal(actual.observed_j.to_numpy(), indexed.observed_j.to_numpy())
    return pd.concat([scores, reference], ignore_index=True)
