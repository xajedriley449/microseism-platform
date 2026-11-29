"""Replay a matched wide MLP comparison with the same e20 blend for every training loss."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import train_heads as experiment
from train_heads import old


def main():
    out = experiment.HERE / "results"
    lock = json.loads((out / "selection_lock.json").read_text(encoding="utf-8"))
    assert lock["top"] == "wide.hurdle_rank.mlp.raw.fixed_e20_w0.5"
    site, region, dates, (train, val, test), mu, faces, actual, rec = old.calendar_data()
    order = np.r_[train, val, test]
    tr = np.arange(len(train))
    ev = np.arange(len(train) + len(val), len(order))
    exact, _ = old.known_features(order, site, region, faces, rec, old.normalize(actual[train].sum(axis=0) + 1))
    features = np.column_stack((
        _["history"], experiment.front_features(order, site, region, faces, rec)["combined"],
        experiment.extended_features(order, region, faces, rec)))
    ref, e20 = old.historic_archive(dates[test], actual[test], mu[test])
    y = actual[order]
    auxiliary = experiment.auxiliary_labels(rec, len(dates))[order]
    history = 0.5 * exact["cd_current_45d_p8"][ev] + 0.5 * e20
    static = exact["static"][ev]
    maps = {"route3": ref, "e20": e20, "static": static, "history": history}
    raw_heads = {}
    for architecture, training_loss, raw, occurrence, severity in experiment.fit_models(
            old.scaled(features, tr), tr, y, auxiliary):
        if architecture == "mlp":
            name = "matched_" + training_loss
            maps[name] = 0.5 * e20 + 0.5 * old.normalize(raw[ev])
            raw_heads[name] = raw[ev], occurrence[ev], severity[ev]
    models = {m: (p * mu[test, None], p) for m, p in maps.items()}
    observed = actual[test]
    report, intervals = old.compare(dates[test], observed, models)
    block = old.paired_blocks(dates[test])
    loss_poisson = old.poisson_nll(observed, models["matched_poisson"][0]).sum(axis=1)
    paired = []
    for name in raw_heads:
        loss = old.poisson_nll(observed, models[name][0]).sum(axis=1)
        delta = loss - loss_poisson
        each = [old.bootstrap_interval(delta, block[key]) for key in ("14d", "month")]
        paired.append({"model": name, "base": "matched_poisson", "metric": "joint_nll",
                       "delta": delta.mean(), "low_14d": each[0][0], "high_14d": each[0][1],
                       "low_month": each[1][0], "high_month": each[1][1]})
    expected = pd.read_csv(out / "evaluation_daily.csv")
    verification = expected[expected.model.eq("winner")].pivot(index="date", columns="zone", values="mean_count")
    np.testing.assert_allclose(models["matched_hurdle_rank"][0], verification.loc[dates[test], old.ZONES].to_numpy(),
                               atol=1e-10, rtol=0)
    report.to_csv(out / "matched_loss_scores.csv", index=False)
    intervals.to_csv(out / "matched_loss_vs_archive.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "matched_loss_vs_poisson.csv", index=False)
    experiment.occurrence_score(observed, raw_heads, dates[test]).to_csv(
        out / "matched_occurrence_severity.csv", index=False)
    print(report[report.region.eq("all")][["model", "poisson_nll"]].to_string(index=False))
    print(pd.DataFrame(paired).to_string(index=False))


if __name__ == "__main__":
    main()
