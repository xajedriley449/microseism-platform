"""Run local time-series foundation models on the existing strict 6306 cohort."""

import argparse
from hashlib import file_digest
import importlib.metadata
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, xlogy


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROJECT = ROOT / "chazhi_6306_new6"
MAIN = PROJECT / "results/dongtan_engineering_prior_v3/temporal_forecasts.csv"
EXT = PROJECT / "results/6306_frozen_temporal_extension_v1"
EVENTS = (PROJECT / "data/source/events_local.csv", EXT / "extension_events_local.csv")
PRODUCTION = PROJECT / "data/reference/production_daily.csv"
GEOMETRY = ROOT / "dongtan_multilevel_coupling_20261205/coupling/results_convgru/axes.npz"
REGIONAL = ROOT / "dongtan_validation_optimization_20261205/risk/results_exact"
MODEL_SHA = {"chronos-2": "29ec3766d36d6f73f0696f85560a422f50e8498c",
             "chronos-3": "82143e8cca0640097599f53020829e66423e1f20"}
WINDOW = 120
CUTOFFS = {"fit": pd.Timestamp("2021-12-30"), "select": pd.Timestamp("2022-12-30")}
COUNT_BANDS = ["cd", "D", "low_a", "low_b"]
PRODUCTION_FIELDS = ["advance_m", "cumulative_m", "advance_known", "stopped_report"]
MODES = {"history": [], "multienergy": COUNT_BANDS[1:],
         "multienergy_operations": COUNT_BANDS[1:] + PRODUCTION_FIELDS}
MIX = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
LEVELS = np.arange(1, 100, dtype=float) / 100
FLOOR = 0.01
sys.path.insert(0, str(HERE / "packages"))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load():
    main = pd.read_csv(MAIN, parse_dates=["day", "asof_day"])
    main = main.query("threshold_j == 10000 and model == 'recent_rate'").rename(columns={"n_obs": "events"})
    extension = pd.read_csv(EXT / "daily_forecasts.csv", parse_dates=["day", "asof_day"])
    extension = extension.query("threshold_j == 10000 and model == 'cd_recent_rate'").rename(
        columns={"observed": "events"}).assign(split="extension")
    rates = pd.concat([main, extension]).set_index("day").sort_index()
    rates = rates[["split", "asof_day", "events", "mu"]].rename(columns={"mu": "recent_rate"})
    rates["events"] = rates["events"].astype(int)
    assert rates.index.is_unique and len(rates) == 841
    assert rates.groupby("split")["events"].agg(["size", "sum"]).to_dict("index") == {
        "evaluation": {"size": 383, "sum": 139}, "extension": {"size": 93, "sum": 10},
        "validation": {"size": 365, "sum": 36}}
    assert rates["asof_day"].eq(rates.index - pd.Timedelta(days=2)).all()

    events = pd.concat([pd.read_csv(path) for path in EVENTS], ignore_index=True)
    events["day"] = pd.to_datetime(events["timestamp"].str[:10], format="%Y-%m-%d")
    events = events.loc[events["in_study_domain"] & events["energy_j"].ge(100)].copy()
    assert events["event_id"].is_unique
    with np.load(GEOMETRY) as axes:
        for field, axis in [("local_x_m", "x_edges"), ("local_y_m", "y_edges"), ("z_m", "z_edges")]:
            events = events.loc[events[field].between(axes[axis][0], axes[axis][-1])]

    earliest = pd.Timestamp(json.loads((PROJECT / "config/domain.json").read_text(encoding="utf-8"))["calendar"][0])
    calendar = pd.date_range(earliest, rates.index.max(), name="day")
    history = pd.DataFrame(index=calendar)
    for name, low, high in (("cd", 10000, np.inf), ("D", 100000, np.inf),
                            ("low_a", 100, 1000), ("low_b", 1000, 10000)):
        matching = events.loc[events["energy_j"].ge(low) & events["energy_j"].lt(high)]
        history[name] = matching.groupby("day").size().reindex(calendar, fill_value=0)
    np.testing.assert_array_equal(history.loc[rates.index, "cd"], rates["events"])

    production = pd.read_csv(PRODUCTION, parse_dates=["source_day"]).set_index("source_day")
    assert production.index.is_unique
    production = production.reindex(calendar)
    history["advance_m"] = production["advance_m"].where(production["advance_valid"].eq(1))
    history["cumulative_m"] = production["cumulative_m"].where(production["chainage_valid"].eq(1))
    history["advance_known"] = production["advance_valid"].eq(1).astype(float)
    history["stopped_report"] = production["production_opinion"].eq("停止生产").where(
        production["opinion_valid"].eq(1)).astype(float)
    return rates, history


def predict(model, calendar, context, mode, device, batch_size):
    import torch
    from chronos import BaseChronosPipeline

    found = HERE / "weights" / model
    if (found / "revision.txt").read_text(encoding="ascii").strip() != MODEL_SHA[model]:
        raise ValueError(f"Unexpected model revision for {model}")
    torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
    pipe = BaseChronosPipeline.from_pretrained(found, device_map=device, local_files_only=True)
    try:
        return predict_cases(pipe, model, calendar, context, mode, device, batch_size)
    finally:
        del pipe
        if device == "cuda":
            torch.cuda.empty_cache()


def predict_cases(pipe, model, calendar, context, mode, device, batch_size):
    import torch

    calls = []
    audit = []
    for target in calendar:
        last = target - pd.Timedelta(days=2)
        history = context.loc[last - pd.Timedelta(days=WINDOW - 1):last]
        assert len(history) == WINDOW and history.index.max() == last
        sample = {"target": history["cd"].to_numpy(dtype=np.float32)}
        if MODES[mode]:
            sample["past_covariates"] = {name: history[name].to_numpy(dtype=np.float32) for name in MODES[mode]}
        calls.append(sample)
        audit.append((target, history.index[0], history.index[-1]))

    rates, p_any, quantiles_log = [], [], []
    options = {"prediction_length": 2, "quantile_levels": LEVELS.tolist(),
               "batch_size": batch_size, "context_length": WINDOW, "cross_learning": False}
    start = perf_counter()
    with torch.inference_mode():
        for offset in range(0, len(calls), 48):
            inputs = calls[offset:offset + 48]
            quantiles, _ = pipe.predict_quantiles(inputs, **options)
            matrix = np.stack([q[0, 1].detach().cpu().to(torch.float32).numpy() for q in quantiles])
            if offset == 0:
                # A contemporaneous batch must not see another date's future history.
                single, _ = pipe.predict_quantiles(inputs[:1], **options)
                one = single[0][0, 1].detach().cpu().to(torch.float32).numpy()
                np.testing.assert_allclose(matrix[0], one, rtol=1e-4, atol=2e-4)
            if not np.isfinite(matrix).all():
                raise ValueError(f"Non-finite predictions in {model}/{mode} at offset {offset}")
            matrix = np.sort(np.maximum(matrix, 0), axis=1)
            full_levels = np.r_[0, LEVELS, 1]
            rt = np.trapezoid(np.concatenate((matrix[:, :1], matrix, matrix[:, -1:]), axis=1), full_levels, axis=1)
            rates.extend(np.maximum(rt, FLOOR))
            p_any.extend(np.mean(matrix >= 0.5, axis=1))
            quantiles_log.extend(matrix[:, [4, 49, 94]])
            if offset == 0 or offset + 48 >= len(calls):
                print(f"{model} {mode}: {min(offset + 48, len(calls))}/{len(calls)} targets", flush=True)
    elapsed = perf_counter() - start
    out = pd.DataFrame(audit, columns=["day", "history_start", "history_end"]).set_index("day")
    out["raw_rate"] = rates
    # Qualitative native discrete presence readout from the quantile curve.
    out["native_p_any_rounded"] = p_any
    out[["q05", "q50", "q95"]] = np.asarray(quantiles_log)
    peak = float(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None
    return out, {"forecast_seconds": elapsed, "peak_cuda_mib": peak,
                 "model_revision": MODEL_SHA[model], "model_sha256": sha256(HERE / "weights" / model / "model.safetensors"),
                 "runtime_class": type(pipe).__name__}


def count_nll(observed, rate):
    return rate - xlogy(observed, rate) + gammaln(observed + 1)


def count_controls(history, score):
    lagged = history.shift(2)
    features = pd.DataFrame(index=history.index)
    for target in COUNT_BANDS:
        for period in (7, 30, 120):
            features[f"{target}_{period}"] = np.log1p(lagged[target].rolling(period, min_periods=period).sum())
    features["known_production"] = lagged["advance_known"].rolling(7, min_periods=1).mean()
    features["advance"] = lagged["advance_m"].fillna(0).rolling(7, min_periods=1).mean()
    features["cumulative"] = lagged["cumulative_m"].ffill().fillna(0)
    features["stop"] = lagged["stopped_report"].fillna(0).rolling(7, min_periods=1).mean()
    known = features.loc[:CUTOFFS["fit"]].dropna()
    y = history.loc[known.index, "cd"].to_numpy(dtype=float)
    center = known.mean()
    scale = known.std(ddof=0).replace(0, 1)
    x = np.column_stack((np.ones(len(known)), ((known - center) / scale).to_numpy()))

    def objective(coefficients):
        eta = x @ coefficients
        mu = np.exp(eta)
        penalty = 0.05 * np.r_[0.0, coefficients[1:]]
        return np.mean(mu - y * eta) + 0.5 * (penalty @ coefficients), x.T @ (mu - y) / len(y) + penalty

    init = np.zeros(x.shape[1])
    init[0] = np.log(y.mean())
    fit = minimize(objective, init, jac=True, method="L-BFGS-B", bounds=[(-8, 3)] + [(-2, 2)] * (x.shape[1] - 1))
    if not fit.success:
        raise ValueError(f"Poisson regression did not converge: {fit.message}")
    target_x = np.column_stack((np.ones(len(score)), ((features.loc[score.index] - center) / scale).to_numpy()))
    rates = np.maximum(np.exp(target_x @ fit.x), FLOOR)
    return rates, {"fitted_days": len(known), "last_label_day": str(known.index.max().date()),
                   "feature_count": len(center), "fitted_feature_names": list(center.index)}


def paired_ci(delta):
    values = []
    months = delta.index.to_period("M")
    blocks = (delta.index - delta.index.min()).days // 14
    for group in (months, blocks):
        stats = delta.groupby(group).agg(["sum", "size"]).to_numpy()
        if len(stats) < 2:
            values.extend((None, None))
            continue
        seed = np.random.default_rng(20261208)
        draws = stats[seed.integers(0, len(stats), size=(5000, len(stats)))].sum(axis=1)
        values.extend(np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975]))
    return values


def score_models(rates, candidates):
    y = rates["events"].to_numpy()
    baseline = rates["recent_rate"].to_numpy()
    eligible = (rates.index <= CUTOFFS["select"]) & rates["split"].eq("validation")
    selection = []
    result = []
    for model, raw in candidates.items():
        losses = [count_nll(y[eligible], ((1 - w) * baseline + w * raw)[eligible]).mean() for w in MIX]
        index = min(range(len(MIX)), key=lambda i: (losses[i], MIX[i]))
        for weight, loss in zip(MIX, losses, strict=True):
            selection.append({"model": model, "weight": weight, "nll": loss, "validation_days": int(eligible.sum())})
        for label, weight in (("zero_shot_rate", 1.0), ("locked_mix", float(MIX[index]))):
            mu = (1 - weight) * baseline + weight * raw
            p_any = -np.expm1(-mu)
            event = y > 0
            scores = rates.assign(model=model, arm=label, rate=mu, chosen_weight=weight,
                                  count_nll=count_nll(y, mu), p_any=p_any, brier=(p_any - event) ** 2,
                                  log_loss=np.where(event, -np.log(p_any), mu))
            result.append(scores)
    return pd.concat(result), pd.DataFrame(selection)


def summarize(scores):
    control = scores.loc[scores["model"].eq("recent_rate") & scores["arm"].eq("locked_mix")]
    rows = []
    for (model, arm, split), subset in scores.groupby(["model", "arm", "split"]):
        recent = control.loc[subset.index, "count_nll"]
        assert recent.index.equals(subset.index)
        delta = subset["count_nll"] - recent
        lo_month, hi_month, lo14, hi14 = paired_ci(delta)
        rows.append({"model": model, "arm": arm, "split": split, "days": len(subset),
                     "events": int(subset["events"].sum()), "weight": subset["chosen_weight"].iloc[0],
                     "count_nll": subset["count_nll"].mean(), "delta_count_nll": delta.mean(),
                     "lo_month": lo_month, "hi_month": hi_month, "lo14": lo14, "hi14": hi14,
                     "brier": subset["brier"].mean(), "log_loss": subset["log_loss"].mean(),
                     "predicted_count": subset["rate"].sum()})
    return pd.DataFrame(rows)


def regional_scores(scores):
    archive = pd.read_csv(REGIONAL / "regional_forecasts.csv", parse_dates=["day"])
    keep = archive.query("split in ['evaluation', 'extension'] and region == 'corrected' and model == 'corrected'")
    raw = keep.query("calibration == 'raw_poisson'").copy().sort_values(["day", "budget"])
    gamma = keep.query("calibration == 'online_gamma_operations'").set_index(["day", "budget"])["risk"]
    meta = pd.read_csv(REGIONAL / "daily_covariates.csv", parse_dates=["day"]).set_index("day").sort_index()
    assert len(raw) == 952 and not raw.duplicated(["day", "budget"]).any()
    raw["baseline_gamma"] = gamma.reindex(pd.MultiIndex.from_frame(raw[["day", "budget"]])).to_numpy()
    np.testing.assert_allclose(raw["risk"], -np.expm1(-raw["conditional_mass"] * raw["count_mean"]), atol=1e-13)
    rows = []
    for (model, arm), daily in scores.groupby(["model", "arm"]):
        merged = raw.merge(daily[["rate", "events"]], left_on="day", right_index=True, validate="many_to_one")
        rate = daily["rate"].reindex(meta.index).to_numpy()
        if not np.isfinite(rate).all():
            raise ValueError("Missing candidate rate in regional history")
        actual = meta["count"].to_numpy()
        state = meta["operation"].to_numpy()
        assert np.array_equal(actual, daily.loc[meta.index, "events"])
        zones = merged["rate"].to_numpy() * merged["conditional_mass"].to_numpy()
        alpha, beta = [], []
        pos = meta.index.get_indexer(merged["day"])
        for i in pos:
            ids = np.arange(max(0, i - 121), max(0, i - 1))
            pooled_a, pooled_b = 10 + actual[ids].sum(), 10 + rate[ids].sum()
            if state[i] == "unknown":
                alpha.append(pooled_a)
                beta.append(pooled_b)
            else:
                same = ids[state[ids] == state[i]]
                alpha.append(5 * pooled_a / pooled_b + actual[same].sum())
                beta.append(5 + rate[same].sum())
        if model == "recent_rate":
            np.testing.assert_allclose(merged["rate"], merged["count_mean"], atol=1e-13)
        for method, estimate, baseline in (
            ("poisson", -np.expm1(-zones), merged["risk"].to_numpy()),
            ("gamma_operations", -np.expm1(-np.asarray(alpha) * np.log1p(zones / np.asarray(beta))),
             merged["baseline_gamma"].to_numpy()),
        ):
            if model == "recent_rate":
                np.testing.assert_allclose(estimate, baseline, rtol=0, atol=1e-12)
            y = merged["observed"].to_numpy(dtype=bool)
            estimate = np.clip(estimate, 1e-12, 1 - 1e-12)
            baseline = np.clip(baseline, 1e-12, 1 - 1e-12)
            ll = np.where(y, -np.log(estimate), -np.log1p(-estimate))
            ref = np.where(y, -np.log(baseline), -np.log1p(-baseline))
            details = merged.assign(score=ll, delta=ll-ref, brier=(estimate - y) ** 2)
            for (split, budget), part in details.groupby(["split", "budget"]):
                lo_month, hi_month, lo14, hi14 = paired_ci(part.set_index("day")["delta"])
                rows.append({"model": model, "arm": arm, "calibration": method, "split": split,
                             "budget": budget, "days": len(part), "positive_days": int(part["observed"].sum()),
                             "log_loss": part["score"].mean(), "delta_log_loss": part["delta"].mean(),
                             "lo_month": lo_month, "hi_month": hi_month, "lo14": lo14, "hi14": hi14,
                             "brier": part["brier"].mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", nargs="+", choices=list(MODEL_SHA), default=list(MODEL_SHA))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rates, history = load()
    glm, fit = count_controls(history, rates)
    all_rates = {"recent_rate": rates["recent_rate"].to_numpy(), "poisson_glm": glm}
    evidence = {"folds": rates.groupby("split")["events"].agg(["size", "sum"]).to_dict("index"),
                "versions": {p: importlib.metadata.version(p) for p in ("chronos-forecasting", "torch", "transformers")},
                "input_hashes": {str(p.relative_to(ROOT)): sha256(p) for p in (MAIN, EXT / "daily_forecasts.csv", *EVENTS,
                                    PRODUCTION, GEOMETRY, REGIONAL / "regional_forecasts.csv", REGIONAL / "daily_covariates.csv")},
                "study_sha256": sha256(HERE / "protocol.md"), "script_sha256": sha256(Path(__file__)),
                "selection_last_day": str(CUTOFFS["select"].date()), "glm": fit, "arms": {}}
    for model in args.models:
        for mode in MODES:
            label = f"{model}_{mode}"
            prediction, details = predict(model, rates.index, history, mode, args.device, args.batch_size)
            assert prediction["history_end"].eq(rates["asof_day"]).all()
            prediction.to_csv(args.out / f"{label}.csv")
            evidence["arms"][label] = details
            all_rates[label] = prediction["raw_rate"].to_numpy()
    scores, selection = score_models(rates, all_rates)
    count_summary = summarize(scores)
    recent = count_summary.query("model == 'recent_rate' and arm == 'locked_mix'").set_index("split")
    np.testing.assert_allclose(recent.loc[["evaluation", "extension"], "count_nll"],
                               [0.7017817757136598, 0.4175413219453194], rtol=0, atol=1e-12)
    scores.to_csv(args.out / "daily_count_scores.csv")
    selection.to_csv(args.out / "validation_weights.csv", index=False)
    count_summary.to_csv(args.out / "count_summary.csv", index=False)
    regional_scores(scores).to_csv(args.out / "regional_summary.csv", index=False)
    (args.out / "verification.json").write_text(json.dumps(evidence, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(count_summary.query("split != 'validation'").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
