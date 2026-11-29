"""Paired external conditional evaluation of the frozen statistical and neural fields."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_ims import score_fields


HERE = Path(__file__).resolve().parent
NEURAL = HERE / "neural"
PROTOCOL = HERE / "neural_comparison_protocol.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters():
    with np.load(HERE / "test.npz", allow_pickle=False) as saved:
        dates, target = saved["dates"], saved["targets"]
    assert target.shape[0] == len(dates) and (target >= 0).all()
    assert (dates == np.unique(dates)).all()
    with np.load(HERE / "statistical_fields.npz", allow_pickle=False) as saved:
        assert np.array_equal(saved["dates"][-len(dates):], dates)
        fields = {k: saved[k][-len(dates):] for k in saved.files if k != "dates"}
    with np.load(NEURAL / "neural_fields.npz", allow_pickle=False) as saved:
        assert np.array_equal(saved["dates"][-len(dates):], dates)
        fields["triview"] = saved["triview"][-len(dates):]
    for field in fields.values():
        assert field.shape == target.shape
        assert np.all(field > 0) and np.max(abs(field.sum(axis=(1, 2, 3), dtype=np.float64) - 1)) < 1e-6
    return dates, target, fields


def compare(daily, test_dates, pairs):
    n = daily.pivot(index="date", columns="method", values="n_events")
    assert np.all(n.eq(n.iloc[:, 0], axis=0))
    counts = n.iloc[:, 0].to_numpy()
    dates = pd.to_datetime(test_dates.astype(str))
    assert np.array_equal(n.index.to_numpy(), test_dates)
    pivot = {key: daily.pivot(index="date", columns="method", values=key)
             for key in ("nll", "hit_1pct", "hit_2p5pct", "hit_5pct")}
    result = []
    for label, group in (("month", dates.strftime("%Y-%m")), ("14-day", (dates - dates[0]).days // 14),
                         ("7-day", (dates - dates[0]).days // 7)):
        _, code = np.unique(group, return_inverse=True)
        denominators = np.bincount(code, weights=counts)
        sample = np.random.default_rng(6306).integers(0, len(denominators), (5000, len(denominators)))
        event_count = denominators[sample].sum(axis=1)
        valid = event_count > 0
        for item in pairs:
            candidate, base = item.split("-", 1)
            for name, metric in pivot.items():
                change = metric[candidate] - metric[base]
                by_group = np.bincount(code, weights=change.to_numpy())
                limits = np.quantile(by_group[sample[valid]].sum(1) / event_count[valid], [0.025, 0.975])
                result.append({"candidate": candidate, "reference": base, "metric": name, "block": label,
                               "n_blocks": len(denominators), "events": int(counts.sum()),
                               "delta_per_event": change.sum()/counts.sum(), "lo95": limits[0], "hi95": limits[1]})
    return pd.DataFrame(result)


def main():
    dates, target, fields = parameters()
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    neural_audit = json.loads((NEURAL / "test_summary.json").read_text(encoding="utf-8"))
    assert neural_audit["test_sha256"] == sha(HERE / "test.npz")
    assert neural_audit["probability_fields_sha256"] == sha(NEURAL / "neural_fields.npz")
    assert int(neural_audit["test_events"]) == int(target.sum())
    daily = score_fields(fields, target, dates)
    metrics = daily.groupby("method", sort=False).sum(numeric_only=True).reset_index()
    metrics["density_nll_per_event"] = metrics["nll"]/metrics["n_events"]
    paired = compare(daily, dates, protocol["paired"])
    daily.to_csv(HERE / "with_neural_daily.csv", index=False)
    metrics.to_csv(HERE / "with_neural_summary.csv", index=False)
    paired.to_csv(HERE / "with_neural_paired.csv", index=False)
    audit = {"comparison_protocol_sha256": sha(PROTOCOL), "test_sha256": sha(HERE / "test.npz"),
             "day_count": len(dates), "event_count": int(target.sum()),
             "statistical_fields_sha256": sha(HERE / "statistical_fields.npz"),
             "neural_fields_sha256": sha(NEURAL / "neural_fields.npz")}
    (HERE / "with_neural_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(metrics.to_string(index=False), flush=True)
    print(paired.loc[(paired["metric"] == "nll") & (paired["candidate"] == "grid_band_dynamic")].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
