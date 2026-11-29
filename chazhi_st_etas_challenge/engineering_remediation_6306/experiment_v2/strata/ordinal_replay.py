"""Compare the uncertainty-supervised model family selected by validation ordinal score."""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import gammaln

from fine_layer import (BASELINES, FINE_GUARD, FORWARD, HERE, OLD, SHARED, Vertical, digest, effect,
                        evaluate, fitted_models, labels, npz, replay, stage_candidates, stage_events, write_json)


def select():
    validation_results = HERE / "validation_all.csv"
    scores = pd.read_csv(validation_results).set_index("method")
    valid = scores.loc[scores.index.str.contains("_joint_")]
    valid = valid[valid.voxel_nll <= scores.loc["e20", "voxel_nll"] + FINE_GUARD]
    # Among the models actually fitted with soft labels and ordinal loss, retain the best at each resolution.
    choice = {f"ordinal_{window}m": valid[f"soft_rps_{window}m"].idxmin() for window in (5, 15)}
    summary = {
        "decision_scope": "After the first v2 comparison, select a separate uncertainty-trained candidate family "
                          "using validation results only. The original model selection stays unchanged.",
        "choice": choice, "validation_sha256": digest(validation_results),
        "script_sha256": digest(HERE / "ordinal_replay.py"),
    }
    write_json(HERE / "ordinal_lock.json", summary)
    print(summary, flush=True)


def test():
    lock = json.loads((HERE / "ordinal_lock.json").read_text(encoding="utf-8"))
    assert lock["script_sha256"] == digest(HERE / "ordinal_replay.py")
    assert lock["validation_sha256"] == digest(HERE / "validation_all.csv")
    core = json.loads((HERE / "lock.json").read_text(encoding="utf-8"))
    methods = list(dict.fromkeys([*BASELINES, *core["lock"].values(), *lock["choice"].values()]))
    site = replay.frozen_replay.load_site("6306")
    grid = Vertical.build(site.edges[2])
    data = npz(OLD / "probability_marginals.npz")
    events, day = stage_events(site, data, "evaluation")
    stats, trained, _ = fitted_models(site, grid, npz(FORWARD))
    candidates = stage_candidates(site, grid, data, stats, trained, names=methods)
    values, metric, mass = evaluate(site, grid, data, events, day, candidates)
    n_days = len(data["dates"])
    n_events = np.bincount(day, minlength=n_days)
    counts = np.zeros((n_days, grid.hard.shape[1]), dtype=int)
    np.add.at(counts, (day, labels(grid, events.continuous_z.to_numpy())), 1)
    positive = counts > 0
    for name, q in mass.items():
        expected = data["mu"][:, None] * (q @ grid.hard)
        np.testing.assert_allclose(expected.sum(axis=1), data["mu"])
        poisson = expected + gammaln(counts + 1.)
        poisson[positive] -= counts[positive] * np.log(expected[positive])
        metric[name]["layer_count_nll"] = poisson.sum(axis=1)
        metric[name]["layer_count_absolute"] = np.abs(counts - expected).sum(axis=1)
        for key in ("layer_count_nll", "layer_count_absolute"):
            values.loc[name, key] = metric[name][key].mean()
    after = {}
    for name in methods[2:]:
        for baseline in BASELINES:
            effects = {}
            for key, series in metric[name].items():
                denom = np.ones(n_days) if key.startswith("layer_count") else n_events
                effects[key] = effect(series - metric[baseline][key], denom, data["dates"])
            after[f"{name}_minus_{baseline}"] = effects
    result = {"details": lock, "values": values.to_dict(orient="index"), "paired": after}
    values.to_csv(HERE / "ordinal_and_count_heldout.csv", encoding="utf-8-sig")
    write_json(HERE / "ordinal_and_count_summary.json", result)
    print(values.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("select", "test"))
    if parser.parse_args().phase == "select":
        select()
    else:
        test()
