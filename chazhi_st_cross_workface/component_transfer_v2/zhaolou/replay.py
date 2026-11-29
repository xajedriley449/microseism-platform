"""Replay the frozen v2 Zhaolou daily-count comparisons from saved v1 rates."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import xlogy


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
V1 = PROJECT / "zhaolou"
PROTOCOL = HERE.parent / "PROTOCOL.md"
PROTOCOL_HASH = "2c3ea54655c5eebce71c0814fab120362082684a23072b20547a5b62dd5720ac"
OUTCOMES = ("main_unmarked_100_lt1000j", "main_unmarked_total")
SCOPE_COUNTS = {"all_holdout_calendar_days": 275, "catalogue_events_on_day_and_prior_7_days": 221}
HOLDOUT = pd.date_range("2025-03-21", "2025-12-20")
MODELS = (
    "historical_7d_mean", "target_train_mean", "target_retrain",
    "source_frozen", "source_with_target_30d_intercept",
)
CONTRASTS = (
    ("source_with_target_30d_intercept", "source_frozen"),
    ("source_with_target_30d_intercept", "historical_7d_mean"),
    ("source_with_target_30d_intercept", "target_retrain"),
    ("source_frozen", "historical_7d_mean"),
)
BLOCK_DAYS = 14
REPEATS = 4000
SEED = 20261121


def hash_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def poisson_deviance(observed, forecast):
    rate = np.maximum(forecast, 1e-6)
    return 2 * (xlogy(observed, observed / rate) + rate - observed)


def load_inputs():
    if hash_file(PROTOCOL) != PROTOCOL_HASH:
        raise ValueError("The plan no longer matches the v2 pre-run protocol SHA-256.")
    paths = {
        key: V1 / name
        for key, name in (
            ("predictions", "target_predictions.csv"), ("daily", "daily_activity.csv"),
            ("parameters", "model_parameters.json"), ("data_audit", "data_audit.json"),
            ("v1_metrics", "transfer_metrics.csv"),
        )
    }
    hashes = {str(path): hash_file(path) for path in (*paths.values(), PROTOCOL)}
    raw_dir = PROJECT.parent / "all_data"
    audit = json.loads(paths["data_audit"].read_text(encoding="utf-8"))
    for filename, expected in audit["source_sha256"].items():
        source_dir = raw_dir if filename in ("7303_all.csv", "7304_all.csv") else raw_dir / "backup"
        candidate = source_dir / filename
        computed = hash_file(candidate)
        if computed != expected:
            raise ValueError(f"Original input disagrees with the v1 checksum: {candidate}")
        hashes[str(candidate)] = computed
    return (
        pd.read_csv(paths["predictions"], parse_dates=["date"]),
        pd.read_csv(paths["daily"], parse_dates=["date"]),
        json.loads(paths["parameters"].read_text(encoding="utf-8")),
        pd.read_csv(paths["v1_metrics"]),
        audit,
        hashes,
    )


def audited_frames(predictions, daily, parameters, original_audit):
    if predictions.duplicated(["outcome", "date"]).any() or daily.duplicated(["face", "date"]).any():
        raise ValueError("Archive contains duplicate daily keys.")
    if set(predictions.outcome.unique()) != set(OUTCOMES):
        raise ValueError("Archive outcomes do not match the frozen plan.")
    target = daily[daily.face == 7304].set_index("date").sort_index()
    source = daily[daily.face == 7303].set_index("date").sort_index()
    for census in (source, target):
        pd.testing.assert_index_equal(census.index, pd.date_range(census.index.min(), census.index.max()),
                                      check_names=False)

    with_records = target.catalogue_total.gt(0)
    archive_blanks = [value.date().isoformat() for value in target.index[~with_records]]
    if archive_blanks != original_audit["7304"]["catalogue_blank_days"]:
        raise ValueError("7304 catalogue absence dates differ from the original audit.")
    coverage = with_records & with_records.shift(1).rolling(7).min().eq(1)
    frames, audit = {}, {}
    for outcome in OUTCOMES:
        group = predictions[predictions.outcome == outcome].set_index("date").sort_index()
        pd.testing.assert_index_equal(group.index, HOLDOUT, check_names=False)
        np.testing.assert_array_equal(group.observed, target.loc[HOLDOUT, outcome])
        np.testing.assert_array_equal(group.catalogue_total, target.loc[HOLDOUT, "catalogue_total"])
        np.testing.assert_array_equal(group.coverage_sensitivity, coverage.loc[HOLDOUT])
        np.testing.assert_allclose(group.historical_7d_mean, target[outcome].shift(1).rolling(7).mean().loc[HOLDOUT],
                                   rtol=0, atol=1e-12)
        if not np.isfinite(group[list(MODELS)]).all().all() or group[list(MODELS)].lt(0).any().any():
            raise ValueError(f"Non-finite or negative forecast in {outcome}")

        plan = parameters[outcome]
        dates = {}
        for key in ("source_fit", "local_fit", "target_calibration", "evaluation"):
            window = plan[key]
            dates[key] = pd.date_range(window["start"], window["end"])
            if len(dates[key]) != window["n_days"]:
                raise ValueError(f"Unexpected census size for {outcome}: {key}")
        if (
            not dates["source_fit"].isin(source.index).all()
            or not dates["local_fit"].isin(target.index).all()
            or len(dates["source_fit"]) != 175 or len(dates["local_fit"]) != 267
            or not dates["target_calibration"].equals(dates["local_fit"][:30])
            or max(dates["local_fit"]) >= min(dates["evaluation"])
            or not dates["evaluation"].equals(HOLDOUT)
        ):
            raise ValueError(f"Calibration or train–evaluation separation failed for {outcome}.")
        np.testing.assert_allclose(group.target_train_mean, target.loc[dates["local_fit"], outcome].mean(),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(group.source_with_target_30d_intercept,
                                   group.source_frozen * plan["calibration_multiplier"], rtol=1e-12, atol=1e-12)
        if len(group[group.coverage_sensitivity]) != SCOPE_COUNTS["catalogue_events_on_day_and_prior_7_days"]:
            raise ValueError(f"Unexpected coverage-sensitivity denominator for {outcome}.")
        frames[outcome] = group
        audit[outcome] = {
            key: plan[key] for key in ("source_fit", "local_fit", "target_calibration", "evaluation")
        }
        audit[outcome].update({
            "calibration_multiplier": plan["calibration_multiplier"],
            "observed_records_in_calibration_window": int(target.loc[dates["target_calibration"], outcome].sum()),
            "primary_dates": len(group),
            "coverage_sensitivity_dates": int(group.coverage_sensitivity.sum()),
            "all_five_arms_have_identical_date_keys": True,
        })
    return frames, audit


def seasonal_stability(delta, dates):
    month_keys = dates.to_period("M")
    month_range = pd.period_range(HOLDOUT[0], HOLDOUT[-1], freq="M")
    for month in month_range:
        belongs = month_keys == month
        for included, label in ((belongs, "month"), (~belongs, "leave_one_month_out")):
            assessed = delta[included]
            yield {
                "month": str(month), "month_scope": label, "n_days": len(assessed),
                "estimate_model_minus_reference": float(assessed.mean()) if len(assessed) else np.nan,
            }


def score(frames):
    metric_rows, pair_rows, month_rows = [], [], []
    for outcome, source in frames.items():
        for scope, data in zip(
            SCOPE_COUNTS, (source, source[source.coverage_sensitivity]), strict=True
        ):
            if len(data) != SCOPE_COUNTS[scope]:
                raise ValueError(f"Incompatible sample size for {outcome}: {scope}")
            actual = data.observed.to_numpy()
            calendar_block = ((data.index - HOLDOUT[0]).days // BLOCK_DAYS).to_numpy()
            block_ids, block, count = np.unique(calendar_block, return_inverse=True, return_counts=True)
            block_count = len(count)
            draws = np.random.default_rng(SEED).integers(block_count, size=(REPEATS, block_count))
            denominator = count[draws].sum(axis=1)

            def record(metric_name, differential, model, reference):
                key = {
                    "outcome": outcome, "eval_scope": scope, "model": model,
                    "reference": reference, "metric": metric_name,
                }
                numerator = np.bincount(block, weights=differential, minlength=block_count)
                lower, upper = np.quantile(numerator[draws].sum(axis=1) / denominator, [0.025, 0.975])
                by_month = list(seasonal_stability(differential, data.index))
                leaveout = [
                    row["estimate_model_minus_reference"] for row in by_month
                    if row["month_scope"] == "leave_one_month_out" and row["n_days"] > 0
                ]
                pair_rows.append({
                    **key, "n_days": len(data), "calendar_block_days": BLOCK_DAYS,
                    "n_nonempty_blocks": len(block_ids), "bootstrap_repetitions": REPEATS,
                    "rng_seed": SEED, "estimate_model_minus_reference": float(differential.mean()),
                    "percentile_95_low": float(lower), "percentile_95_high": float(upper),
                    "leave_one_month_out_min": float(min(leaveout)), "leave_one_month_out_max": float(max(leaveout)),
                })
                month_rows.extend({**key, **row} for row in by_month)

            losses = {}
            for model in MODELS:
                predicted = data[model].to_numpy()
                error = predicted - actual
                losses[model] = {"mae": np.abs(error), "mean_poisson_deviance": poisson_deviance(actual, predicted)}
                metric_rows.append({
                    "outcome": outcome, "eval_scope": scope, "model": model, "n_days": len(data),
                    "observed_count": int(actual.sum()), "observed_mean": float(actual.mean()),
                    "predicted_mean": float(predicted.mean()), "mean_signed_error": float(error.mean()),
                    "rmse": float(np.sqrt(np.mean(error ** 2))),
                    **{name: float(loss.mean()) for name, loss in losses[model].items()},
                })
            for model, reference in CONTRASTS:
                for name in losses[model]:
                    record(name, losses[model][name] - losses[reference][name], model, reference)

    return pd.DataFrame(metric_rows), pd.DataFrame(pair_rows), pd.DataFrame(month_rows)


def replay():
    predictions, daily, parameters, legacy, original_audit, hashes = load_inputs()
    frames, audit = audited_frames(predictions, daily, parameters, original_audit)
    metrics, contrasts, stability = score(frames)
    keys = ["outcome", "eval_scope", "model"]
    existing = legacy.set_index(keys).sort_index()
    recalculated = metrics.set_index(keys).sort_index()
    pd.testing.assert_index_equal(existing.index, recalculated.index)
    pd.testing.assert_frame_equal(existing, recalculated[existing.columns], rtol=1e-12, atol=1e-12)
    if (len(metrics), len(contrasts), len(stability)) != (20, 32, 640):
        raise ValueError("Incomplete forecast arms, contrasts, or monthly evidence.")
    if any(hash_file(Path(path)) != expected for path, expected in hashes.items()):
        raise ValueError("Input files changed during the replay.")
    metrics.to_csv(HERE / "replayed_metrics.csv", index=False)
    contrasts.to_csv(HERE / "paired_calendar_block.csv", index=False)
    stability.to_csv(HERE / "monthly_stability.csv", index=False)
    input_audit = {
        "input_sha256": hashes,
        "replay_script_sha256": hash_file(Path(__file__)),
        "window_audit": audit,
        "verified_v1_metrics_rows": len(metrics),
        "expected_scope_day_counts": SCOPE_COUNTS,
        "7304_catalogue_blank_days_in_v1_full_catalogue": original_audit["7304"]["catalogue_blank_days"],
        "availability_limit": "Catalogue counts and advance logs establish recorded activity, not monitoring uptime.",
        "v2_computation": "CPU replay of the five stored forecast columns; zero fitting or model selection",
        "scoring": {
            "bootstrap_origin": HOLDOUT[0].date().isoformat(), "block_days": BLOCK_DAYS, "draws": REPEATS,
            "rng_seed": SEED, "poisson_deviance_forecast_floor": 1e-6,
            "bootstrap_draws_use_only_blocks_with_eligible_dates": True,
        },
    }
    (HERE / "input_audit.json").write_text(json.dumps(input_audit, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")
    print(f"Verified {len(metrics)} v1 arm summaries; replayed {len(contrasts)} contrasts and {len(stability)} monthly rows.")


if __name__ == "__main__":
    replay()
