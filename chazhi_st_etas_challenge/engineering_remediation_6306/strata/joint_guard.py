"""Replay the locked four-zone guard on the e20 field and score coal-relative bands."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import gammaln
import torch

from calibrate import HERE, OLD, archive, digest, effect, npz, replay, write_json
from coal_relative import Bands, CHECKPOINT_DIR, LABELS, roof_proxy
from replay_regions import Regions, ZONES

REGIONAL_SOURCE = HERE.parent / "regions/back_results/evaluation_daily.csv"
MODEL = "front_guard_free"


def score(counts, shares, mu):
    expected = shares * mu[:, None]
    active = counts > 0
    if np.any(shares[active] <= 0):
        raise ValueError("Positive events require strictly positive forecast probability")
    loss = np.zeros_like(shares)
    loss[active] = -counts[active] * np.log(shares[active])
    poisson = expected + gammaln(counts + 1.)
    poisson[active] -= counts[active] * np.log(expected[active])
    absolute = np.abs(counts - expected)
    return loss.sum(axis=1), poisson.sum(axis=1), absolute.sum(axis=1)


def make_joint_projection(projector, zone, nz, field):
    joint = []
    for z in range(len(ZONES)):
        mask = zone == z
        restricted_field = field * mask[:, :, None]
        assert restricted_field.shape[2] == nz
        joint.append(projector @ restricted_field.ravel())
    return np.stack(joint)


def main():
    source = pd.read_csv(REGIONAL_SOURCE)
    marginal = npz(OLD / "probability_marginals.npz")
    counts, events = archive()
    dates = marginal["dates"]
    np.testing.assert_array_equal(dates, counts.index)
    shares = {name: source[source.model == name].pivot(index="date", columns="zone", values="share")
              .loc[dates, list(ZONES)].to_numpy() for name in (MODEL, "route3", "e20")}
    means = {name: source[source.model == name].pivot(index="date", columns="zone", values="mean_count")
             .loc[dates, list(ZONES)].to_numpy() for name in shares}
    observed = source[source.model == MODEL].pivot(index="date", columns="zone", values="observed")
    observed = observed.loc[dates, list(ZONES)].to_numpy()
    mu = {name: value.sum(axis=1) for name, value in means.items()}
    np.testing.assert_allclose(mu["e20"], marginal["mu"], atol=1e-9, rtol=0)
    np.testing.assert_allclose(mu["route3"], marginal["mu"], atol=1e-9, rtol=0)
    for name in shares:
        np.testing.assert_allclose(shares[name] * mu[name][:, None], means[name], atol=1e-9, rtol=0)
    lock = json.loads((CHECKPOINT_DIR / "validation_lock.json").read_text(encoding="utf-8"))
    checkpoint = CHECKPOINT_DIR / f"decoder_e{lock['epoch']}.pt"
    assert replay.sha(checkpoint) == lock["checkpoint_sha256"]
    trainer = replay.Trainer()
    trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    trainer.model.eval()
    site = trainer.site
    x, y, z = site.edges
    xmid, ymid = ((edge[:-1] + edge[1:]) * 0.5 for edge in (x, y))
    grid_roof, _, _ = roof_proxy(np.stack(np.meshgrid(xmid, ymid, indexing="ij"), axis=-1))
    event_roof, _, _ = roof_proxy(site.xyz[:, :2])
    bands = Bands.build(site, 0., grid_roof, event_roof)
    regions = Regions(x, y)
    groups = {day: e for day, e in events.groupby("date")}
    index = {value: i for i, value in enumerate(site.event_ids)}
    forecast = {name: [] for name in shares}
    actual = []
    fine = {name: [] for name in shares}
    start = perf_counter()
    for i, day in enumerate(dates):
        target = trainer.index[day]
        label = regions.labels(marginal["face_x"][i])
        np.testing.assert_allclose(trainer.r3.face[target], marginal["face_x"][i], atol=1e-3, rtol=0)
        route = trainer.r3.day(target, ("raw_dynamic",))["raw_dynamic"].density_field().astype(np.float64)
        route /= route.sum()
        field = route * np.exp(lock["strength"] * trainer.exact_delta(target))
        field /= field.sum()
        trainer.cache.pop(target, None)
        exact_route = make_joint_projection(bands.projection, label, len(z) - 1, route)
        exact_e20 = make_joint_projection(bands.projection, label, len(z) - 1, field)
        old_e20 = exact_e20.sum(axis=1)
        ratio = shares[MODEL][i] / old_e20
        if not np.isfinite(ratio).all():
            raise ValueError(f"Non-finite engineering zone calibration on {day}")
        revised = ratio[:, None] * exact_e20
        day_joint = {"route3": exact_route, "e20": exact_e20, MODEL: revised}
        for name, table in day_joint.items():
            np.testing.assert_allclose(table.sum(axis=1), shares[name][i], atol=1e-8, rtol=0)
            forecast[name].append(table)
        fact = np.zeros((len(ZONES), len(LABELS)), dtype=int)
        sample = groups.get(day)
        if sample is not None:
            original = tuple(sample[["ix", "iy", "iz"]].to_numpy(dtype=int).T)
            zone = label[original[:2]]
            band = bands.event_labels[sample.event_id.map(index).to_numpy()]
            np.add.at(fact, (zone, band), 1)
            nll_route, nll_e20 = -np.log(route[original]), -np.log(field[original])
            np.testing.assert_allclose(nll_route, sample.mass_nll_reference, atol=1e-5, rtol=0)
            np.testing.assert_allclose(nll_e20, sample.mass_nll_corrected, atol=1e-5, rtol=0)
            daily = {"route3": nll_route.sum(), "e20": nll_e20.sum(),
                     MODEL: (nll_e20 - np.log(ratio[zone])).sum()}
        else:
            daily = {name: 0. for name in shares}
        for name in fine:
            fine[name].append(daily[name])
        np.testing.assert_array_equal(fact.sum(axis=1), observed[i])
        actual.append(fact)
        if i == 0 or (i + 1) % 40 == 0 or i + 1 == len(dates):
            print(f"{i + 1}/{len(dates)} full fields in {perf_counter() - start:.1f}s", flush=True)
    actual = np.stack(actual)
    field_mass = {name: np.stack(q) for name, q in forecast.items()}
    reference_bands = npz(HERE / "coal_evaluation_probabilities.npz")
    for model, baseline in (("route3", "reference"), ("e20", "corrected")):
        np.testing.assert_allclose(field_mass[model].sum(axis=1), reference_bands[f"{baseline}_0.0"], atol=1e-10, rtol=0)
    band_counts = actual.sum(axis=1)
    n_events = band_counts.sum(axis=1)
    n_days = np.ones(len(dates))
    metrics = {}
    record = []
    for name, q in field_mass.items():
        band = q.sum(axis=1)
        band_nll, pois, mae = score(band_counts, band, mu[name])
        _, jp, ja = score(actual.reshape(len(dates), -1), q.reshape(len(dates), -1), mu[name])
        metrics[name] = {"band_nll": band_nll, "band_count_nll": pois, "band_count_absolute": mae,
                         "zone_x_band_count_nll": jp, "zone_x_band_count_absolute": ja, "voxel_nll": np.array(fine[name])}
        for i, day in enumerate(dates):
            for j, zone in enumerate(ZONES):
                for k, layer in enumerate(LABELS):
                    record.append({"model": name, "date": day, "zone": zone, "band": layer,
                                   "observed": actual[i, j, k], "share": q[i, j, k],
                                   "expected": mu[name][i] * q[i, j, k]})
    weights = {name: (n_events if name in ("band_nll", "voxel_nll") else n_days) for name in metrics[MODEL]}
    paired = {}
    for name in (MODEL, "e20"):
        for before in ("route3", "e20"):
            if name != before:
                paired[f"{name}_minus_{before}"] = {
                    key: effect(values - metrics[before][key], weights[key], dates)
                    for key, values in metrics[name].items()}
    result = {
        "chosen_guard": MODEL, "guard_source": REGIONAL_SOURCE.as_posix(),
        "guard_sha256": digest(REGIONAL_SOURCE), "days": len(dates), "events": int(n_events.sum()),
        "point_assignment": "xy cell-centre region and continuous xyz against seven-hole roof",
        "values": {name: {key: float(values.sum() / weights[key].sum()) for key, values in by_key.items()}
                   for name, by_key in metrics.items()},
        "mu_total": {name: float(mu[name].sum()) for name in mu}, "paired": paired,
    }
    pd.DataFrame(record).to_csv(HERE / "joint_guard_zone_band_daily.csv", index=False, encoding="utf-8-sig")
    write_json(HERE / "joint_guard_summary.json", result)
    print(json.dumps(result["paired"], indent=2), flush=True)


if __name__ == "__main__":
    main()
