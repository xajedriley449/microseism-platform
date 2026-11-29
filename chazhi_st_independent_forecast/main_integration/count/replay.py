"""Join frozen main and statistical day rates without refitting either model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WORKSPACE = PROJECT.parent
WEIGHTS = (0, 0.25, 0.5, 0.75, 1)
HM = WORKSPACE / "chazhi_st_release_benchmark/hm_6306/daily.csv"
H0 = WORKSPACE / "chazhi_1208_new6/results/new6_count_heads_v1/daily_predictions.csv"
ADVANCE = PROJECT / "fusion_check/count/daily.csv"
T_STRICT = PROJECT / "results/daily.csv"
T_EXPANDED = PROJECT / "replacement_check/6306_daily.csv"
XYZ = PROJECT / "replacement_check/1208_thesis_joint_daily.csv"
QUIET_H0 = WORKSPACE / "chazhi_st_cross_workface/zero_activity_stress_v3/results/daily_predictions.csv"


def read(path):
    return pd.read_csv(path, dtype={"site": str, "seed": str})


def poisson_loss(n, mu):
    return mu - n * np.log(mu) + gammaln(n + 1)


def archived_rates():
    hm = read(HM).query("arm == 'hm_d2_refit' and form == 'calibrated' and seed == 'mean_mu'")
    hm = hm.rename(columns={"observed_cd": "n_cd", "mu": "main_mu"})
    np.testing.assert_allclose(poisson_loss(hm.n_cd, hm.main_mu), hm.poisson_nll, rtol=0, atol=1e-10)
    h0 = read(H0).query("method == 'H0'")
    keys = ["split", "date", "n_cd"]
    np.testing.assert_allclose(poisson_loss(h0.n_cd, h0.mu), h0.poisson_nll, rtol=0, atol=1e-10)
    if set(h0.seed) != {"42", "43", "44"} or h0.duplicated([*keys, "seed"]).any():
        raise ValueError("Unexpected 1208 H0 runs")
    h0_mu = h0.pivot(index=keys, columns="seed", values="mu")
    if h0_mu.isna().any().any():
        raise ValueError("Missing 1208 H0 seed rates on common dates")
    h0 = h0_mu.mean(axis=1).rename("main_mu").reset_index()
    return {"6306": hm, "1208": h0}


def aligned(main, statistical, window, split, expected):
    a = main.loc[main.split.eq(split), ["date", "n_cd", "main_mu"]]
    b = statistical.loc[statistical.window.eq(window), ["date", "n_cd", "mu_cd", "count_nll"]]
    if b.duplicated("date").any() or (len(b), b.n_cd.sum()) != expected:
        raise ValueError(f"Unexpected shared target denominator for {window}")
    joined = b.merge(a, on=["date", "n_cd"], validate="one_to_one", how="left").sort_values("date")
    np.testing.assert_allclose(poisson_loss(joined.n_cd, joined.mu_cd), joined.count_nll, rtol=0, atol=1e-10)
    if not np.isfinite(joined.main_mu).all() or (joined[["main_mu", "mu_cd"]] <= 0).any().any():
        raise ValueError(f"Incomplete or invalid shared rates for {window}")
    return joined.rename(columns={"mu_cd": "stat_mu"}).drop(columns="count_nll")


def spatial_scores():
    definitions = (
        (("6306", "common", "T_D2_refit"), T_STRICT, "site == '6306' and count == 'HM' and space == 'main'", "count_nll"),
        (("6306", "report_assisted", "T_D2_refit"), T_EXPANDED, "count == 'HM' and space == 'T_D2_refit'", "log_score"),
        (("1208", "common", "XYZ_MS"), XYZ, "arm == 'XYZ_MS_HM'", "count_nll"),
        (("1208", "common", "paper_90KDE_10XYZ"), XYZ, "arm == 'thesis_90KDE_10XYZ_HM'", "count_nll"),
    )
    output = {}
    for key, path, query, count_column in definitions:
        frame = read(path).query(query)
        spatial = frame.joint_nll - frame[count_column]
        output[key] = frame[["date", "n_cd"]].assign(spatial_nll_and_factorial=spatial, archived_rate=frame.mu_cd)
    return output


def score(joined, weight):
    rate = (1 - weight) * joined.main_mu + weight * joined.stat_mu
    return joined.assign(weight=weight, rate=rate, count_nll=poisson_loss(joined.n_cd, rate),
                         brier_any=(-np.expm1(-rate) - joined.n_cd.ge(1)) ** 2)


def block_interval(dates, difference, block):
    day = pd.to_datetime(dates)
    labels = day.dt.strftime("%Y-%m") if block == "month" else (day - day.min()).dt.days // 14
    grouped = difference.groupby(labels).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(63061208)
    draws = rng.integers(len(grouped), size=(5000, len(grouped)))
    sums, counts = grouped[draws].sum(axis=1).T
    low, high = np.quantile(sums / counts, [0.025, 0.975])
    return {"delta": difference.mean(), "lower": low, "upper": high, "blocks": len(grouped)}


def main():
    original = archived_rates()
    advance = read(ADVANCE).query("method == 'daily_advance'")
    stat = {site: advance.loc[advance.site.eq(site)] for site in original}
    validation_specs = {"6306": (119, 33), "1208": (31, 56)}
    weights, validation = {}, []
    for site, expected in validation_specs.items():
        data = aligned(original[site], stat[site], "validation", "validation", expected)
        losses = {weight: score(data, weight).count_nll.mean() for weight in WEIGHTS}
        weights[site] = min(losses, key=lambda w: (losses[w], w))
        validation.extend({"site": site, "weight": w, "count_nll": nll, "chosen": w == weights[site]}
                          for w, nll in losses.items())
    pd.DataFrame(validation).to_csv(HERE / "validation_candidates.csv", index=False)
    (HERE / "selection.json").write_text(json.dumps(weights, indent=2) + "\n", encoding="utf-8")

    quiet_source = read(QUIET_H0).query("arm == 'h0_1208_frozen'")
    quiet_main = quiet_source.query("scope == 'historical_main'").merge(
        original["1208"].query("split == 'evaluation'"), on=["date", "n_cd"], validate="one_to_one")
    if len(quiet_main) != 120:
        raise ValueError("Cannot identify 1208 H0 stress replay")
    np.testing.assert_allclose(quiet_main.mu, quiet_main.main_mu, rtol=0, atol=1e-7)
    quiet_h0 = quiet_source.query("scope == 'zero_stress'").rename(columns={"mu": "main_mu"}).assign(split="stress")
    fields = spatial_scores()
    evaluation_specs = (
        ("6306", "common", "evaluation", (254, 137)),
        ("6306", "report_assisted", "evaluation", (313, 139)),
        ("1208", "common", "evaluation", (120, 105)),
        ("1208", "zero_stress_57", "stress", (57, 0)),
    )
    summaries, daily, paired = [], [], []
    for site, window, split, expected in evaluation_specs:
        source = quiet_h0 if split == "stress" else original[site]
        data = aligned(source, stat[site], window, split, expected)
        models = {"main": 0, "selected_fusion": weights[site], "statistical": 1}
        reports = {method: score(data, w) for method, w in models.items()}
        for method, table in reports.items():
            daily.append(table.assign(site=site, window=window, method=method))
            identity = {"site": site, "window": window, "method": method, "days": len(table), "events": table.n_cd.sum(),
                        "stat_weight": models[method], "count_nll": table.count_nll.mean(),
                        "expected_cd": table.rate.sum(), "brier_any": table.brier_any.mean()}
            summaries.append({**identity, "space": "none", "joint_nll": ""})
            for (field_site, field_window, field_name), field in fields.items():
                if (field_site, field_window) != (site, window):
                    continue
                joined = table.merge(field, on=["date", "n_cd"], validate="one_to_one")
                if len(joined) != len(table):
                    raise ValueError("Main probability field and day-rate labels differ")
                if site == "6306":
                    np.testing.assert_allclose(joined.main_mu, joined.archived_rate, rtol=0, atol=1e-10)
                joint = joined.count_nll + joined.spatial_nll_and_factorial
                summaries.append({**identity, "space": field_name, "joint_nll": joint.mean()})
        for reference in ("main", "statistical"):
            difference = reports["selected_fusion"].count_nll - reports[reference].count_nll
            for block in ("month", "14d"):
                paired.append({"site": site, "window": window, "comparison": f"fusion_minus_{reference}", "block": block,
                               **block_interval(data.date, difference, block)})
    pd.DataFrame(summaries).to_csv(HERE / "summary.csv", index=False)
    pd.concat(daily, ignore_index=True).to_csv(HERE / "daily.csv", index=False)
    pd.DataFrame(paired).to_csv(HERE / "paired_intervals.csv", index=False)
    sources = {str(path.relative_to(WORKSPACE)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (HM, H0, ADVANCE, T_STRICT, T_EXPANDED, XYZ, QUIET_H0)}
    (HERE / "audit.json").write_text(json.dumps({"frozen_sources": sources, "refits": 0,
        "quiet_H0_historical_max_abs_rate_error": float((quiet_main.mu - quiet_main.main_mu).abs().max())},
        indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    main()
