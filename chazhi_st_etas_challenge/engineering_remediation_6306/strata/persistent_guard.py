"""Apply the locked persistent four-zone shares to the already exactly replayed joint field."""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from calibrate import HERE, OLD, archive, digest, effect, npz, write_json
from coal_relative import LABELS
from joint_guard import MODEL as FRONT_GUARD, score
from replay_regions import ZONES

SOURCE = HERE.parent / "regions/persistent_back_results/evaluation_daily.csv"
JOINT = HERE / "joint_guard_zone_band_daily.csv"
ASSIGNMENT = HERE.parents[1] / "regional_replay_6306/results/event_assignments.csv"
NEW_MODELS = ("persistent_fixed", "persistent_free")


def main():
    daily = pd.read_csv(JOINT).set_index(["model", "date", "zone", "band"])
    region = pd.read_csv(SOURCE)
    stage = npz(OLD / "probability_marginals.npz")
    dates = stage["dates"]
    date_zone = pd.MultiIndex.from_product([dates, ZONES], names=["date", "zone"])
    rows = pd.MultiIndex.from_product([dates, ZONES, LABELS], names=["date", "zone", "band"])
    shape = (len(dates), len(ZONES), len(LABELS))
    e20 = daily.loc["e20"].loc[rows]
    observed = e20.observed.to_numpy().reshape(shape)
    e20_mass = e20.share.to_numpy().reshape(shape)
    e20_zone = e20_mass.sum(axis=2)
    strict_events = archive()[1]
    assigned = pd.read_csv(ASSIGNMENT, dtype={"event_id": str})
    strict_events = strict_events.merge(assigned, on=["date", "event_id"], validate="one_to_one")
    assert len(strict_events) == observed.sum() == 137
    ev_d = np.searchsorted(dates, strict_events.date)
    ev_z = pd.Index(ZONES).get_indexer(strict_events.voxel_zone)
    np.testing.assert_array_equal(np.bincount(ev_d * len(ZONES) + ev_z, minlength=len(date_zone)),
                                  observed.sum(axis=2).ravel())
    scores, tab, field_parts = {}, [], {}
    for key in ("route3", "e20", FRONT_GUARD, *NEW_MODELS):
        if key in NEW_MODELS:
            cohort = region[region.model == key].set_index(["date", "zone"]).loc[date_zone]
            new_zone = cohort.share.to_numpy().reshape(shape[:2])
            new_mean = cohort.mean_count.to_numpy().reshape(shape[:2])
            np.testing.assert_array_equal(cohort.observed.to_numpy().reshape(shape[:2]), observed.sum(axis=2))
            mu = new_mean.sum(axis=1)
            np.testing.assert_allclose(mu[:, None] * new_zone, new_mean, atol=1e-9, rtol=0.)
            joint = e20_mass * (new_zone / e20_zone)[:, :, None]
            np.testing.assert_allclose(joint.sum(axis=2), new_zone, atol=1e-9, rtol=0.)
            voxel = (strict_events.mass_nll_corrected.to_numpy()
                     - np.log(new_zone[ev_d, ev_z] / e20_zone[ev_d, ev_z]))
            tab.append(pd.DataFrame({"model": key, "observed": observed.ravel(), "share": joint.ravel(),
                                     "expected": (joint * mu[:, None, None]).ravel()}, index=rows))
        else:
            frame = daily.loc[key].loc[rows]
            joint = frame.share.to_numpy().reshape(shape)
            mu = frame.expected.to_numpy().reshape(shape).sum(axis=(1, 2))
            if key == "route3":
                voxel = strict_events.mass_nll_reference.to_numpy()
            else:
                ratio = joint.sum(axis=2) / e20_zone
                voxel = strict_events.mass_nll_corrected.to_numpy() - np.log(ratio[ev_d, ev_z])
        np.testing.assert_allclose(joint.sum(axis=(1, 2)), 1.)
        field_parts[key] = (joint, mu)
        nll, count, absolute = score(observed.sum(axis=1), joint.sum(axis=1), mu)
        _, wide_count, wide_absolute = score(observed.reshape(len(dates), -1),
                                            joint.reshape(len(dates), -1), mu)
        scores[key] = {"band_nll": nll, "band_count_nll": count, "band_count_absolute": absolute,
                       "zone_x_band_count_nll": wide_count, "zone_x_band_count_absolute": wide_absolute,
                       "voxel_nll": np.bincount(ev_d, weights=voxel, minlength=len(dates))}
    n_events = observed.sum(axis=(1, 2))
    n_days = np.ones(len(dates))
    denominators = {key: (n_events if key in ("band_nll", "voxel_nll") else n_days) for key in scores["e20"]}
    values = {arm: {key: float(delta.sum() / denominators[key].sum()) for key, delta in metric.items()}
              for arm, metric in scores.items()}
    expected = json.loads((HERE / "joint_guard_summary.json").read_text(encoding="utf-8"))
    for arm in ("route3", "e20", FRONT_GUARD):
        for key, value in values[arm].items():
            np.testing.assert_allclose(value, expected["values"][arm][key], atol=1e-8, rtol=0.)
    pairs = {}
    for made in NEW_MODELS:
        for base in ("route3", "e20", FRONT_GUARD):
            pairs[f"{made}_minus_{base}"] = {
                key: effect(delta - scores[base][key], denominators[key], dates)
                for key, delta in scores[made].items()}
    crossed_rate = {}
    for shares_model, rate_model in (("persistent_fixed", "persistent_free"), ("persistent_free", "persistent_fixed")):
        joint = field_parts[shares_model][0]
        mu = field_parts[rate_model][1]
        _, count, absolute = score(observed.sum(axis=1), joint.sum(axis=1), mu)
        _, wide_count, wide_absolute = score(observed.reshape(len(dates), -1), joint.reshape(len(dates), -1), mu)
        metrics = {"band_count_nll": count, "band_count_absolute": absolute,
                   "zone_x_band_count_nll": wide_count, "zone_x_band_count_absolute": wide_absolute}
        crossed_rate[f"shares_{shares_model}_rate_{rate_model}"] = {
            "values": {key: float(metric.mean()) for key, metric in metrics.items()},
            "paired_exploratory": {base: {key: effect(metric - scores[base][key], n_days, dates)
                                          for key, metric in metrics.items()}
                                   for base in ("route3", "e20", "persistent_fixed", "persistent_free")},
        }
    result = {"n_days": len(dates), "n_events": int(n_events.sum()), "region_source_sha256": digest(SOURCE),
              "joint_exact_replay_sha256": digest(JOINT), "values": values, "paired": pairs,
              "diagnostic_fixed_free_share_rate_swap": crossed_rate}
    pd.concat(tab).to_csv(HERE / "persistent_guard_zone_band_daily.csv", encoding="utf-8-sig", index=True)
    write_json(HERE / "persistent_guard_summary.json", result)
    print(json.dumps(result["paired"]["persistent_free_minus_e20"], indent=2))
    print(json.dumps(result["paired"]["persistent_free_minus_front_guard_free"], indent=2))


if __name__ == "__main__":
    main()
