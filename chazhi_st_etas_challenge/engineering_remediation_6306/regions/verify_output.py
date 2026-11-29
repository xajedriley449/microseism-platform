"""Check independent stage exports and compare their daily total-rate errors."""
import numpy as np
import pandas as pd

from regional_calibration import HERE, ZONES, paired_blocks, poisson_nll, bootstrap_interval


def main():
    comparison = []
    for folder in ("results", "front_results", "back_results", "persistent_back_results"):
        path = HERE / folder
        ledger = pd.read_csv(path / "evaluation_daily.csv")
        strict = ledger[ledger.model.eq("e20")].pivot(index="date", columns="zone", values="observed")
        assert strict.shape == (254, 4) and strict.to_numpy().sum() == 137
        dates = strict.index.to_numpy()
        blocks = paired_blocks(dates)
        observed = strict.sum(axis=1).to_numpy()
        zone_values = {
            name: group.pivot(index="date", columns="zone", values="mean_count").loc[strict.index, ZONES]
            for name, group in ledger.groupby("model")
        }
        mean = {name: wide.sum(axis=1).to_numpy() for name, wide in zone_values.items()}
        base = mean["e20"]
        for name, rows in ledger.groupby("model"):
            counts = rows.pivot(index="date", columns="zone", values="observed")
            shares = rows.pivot(index="date", columns="zone", values="share").loc[strict.index, ZONES].to_numpy()
            np.testing.assert_array_equal(counts, strict)
            assert (shares > 0).all()
            np.testing.assert_allclose(shares.sum(axis=1), 1, atol=1e-8, rtol=0)
            np.testing.assert_allclose(shares * mean[name][:, None], zone_values[name], atol=1e-9, rtol=0)
            if name.startswith(("front_guard", "persistent_", "short_v3_")) or name == "e20front_historyrest":
                np.testing.assert_allclose(zone_values[name]["front"], zone_values["e20"]["front"], atol=1e-9, rtol=0)
            for metric, delta in (
                    ("nll", poisson_nll(observed, mean[name]) - poisson_nll(observed, base)),
                    ("mae", np.abs(observed - mean[name]) - np.abs(observed - base))):
                bounds = {key: bootstrap_interval(delta, groups) for key, groups in blocks.items()}
                comparison.append({"stage": folder, "model": name, "metric": metric,
                                   "expected_total": mean[name].sum(), "observed_total": observed.sum(),
                                   "delta": delta.mean(), "low_14d": bounds["14d"][0], "high_14d": bounds["14d"][1],
                                   "low_month": bounds["month"][0], "high_month": bounds["month"][1]})
    report = pd.DataFrame(comparison)
    report.to_csv(HERE / "total_rate_paired_audit.csv", index=False)
    print(report[(report.stage == "back_results") & (report.model == "front_guard_free")].to_string(index=False))
    print("Stage outputs passed date, observed-count, fixed-front, and mass-conservation checks.")


if __name__ == "__main__":
    main()
