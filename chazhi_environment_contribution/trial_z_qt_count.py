"""Causal Z and gap-entropy ablations for next-day high-energy event counts."""

from dataclasses import dataclass
from itertools import product
from pathlib import Path
import json

import numpy as np
import pandas as pd

from count_attribution import (
    ENVIRONMENT_GROUPS,
    _arm,
    _blocks,
    _feature_matrix,
    _fit_arm,
    _mean_and_interval,
    poisson_nll,
)
from fields import Fields
from run_mixed_strengths import THRESHOLDS, original_root
from site_data import HERE, ROOT, as_days, load_site


OUTPUT = HERE / "results_z_qt" / "count"
RIDGES = (0.03, 0.3, 3.0)
BACKGROUND_DAYS = 60
BACKGROUND_MIN_EVENTS = 20
BLOCK_LENGTHS = (7, 14, 28)
N_DRAWS = 5000
FEATURES = ("z", "qt")
ARMS = {"existing": (), "availability": (), "Z": ("z",), "Qt": ("qt",), "Z+Qt": FEATURES}
SCENARIOS = (
    ("main9", 9, False),
    ("paired9_on_complete14", 9, True),
    ("complete14", 14, True),
)


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray
    validation: np.ndarray
    evaluation: np.ndarray

    def restrict(self, mask: np.ndarray) -> "Fold":
        return Fold(self.name, self.train & mask, self.validation & mask, self.evaluation & mask)


def folds(data: pd.DataFrame) -> list[Fold]:
    phase = data.split.to_numpy()
    day = data.day.to_numpy()
    development = np.flatnonzero(phase != "evaluation")
    initial_size = int(np.ceil(len(development) * 0.60))
    validation_size = int(np.ceil(len(development) * 0.15))
    output = []
    for i, evaluated in enumerate(np.array_split(development[initial_size:], 3), 1):
        known = development[development < evaluated[0]]
        output.append(Fold(f"rolling_{i}", np.isin(np.arange(len(data)), known[:-validation_size]),
                           np.isin(np.arange(len(data)), known[-validation_size:]),
                           np.isin(np.arange(len(data)), evaluated)))
    output.append(Fold("frozen", phase == "train", phase == "validation", phase == "evaluation"))
    for fold in output:
        assert day[fold.train].max() < day[fold.validation].min()
        assert day[fold.validation].max() < day[fold.evaluation].min()
    np.testing.assert_array_equal(np.sum([fold.evaluation for fold in output], axis=0).max(), 1)
    return output


def known_history_days(site) -> set[int]:
    if site.name == "1208":
        daily = pd.read_csv(ROOT / "chazhi_1208_new6/data/source/daily_catalog.csv")
        valid = daily.catalog_status.isin(("catalog_has_records", "report_confirmed_zero")) & daily.n_cd.notna()
        return set(as_days(daily.date[valid]))
    # Catalogue presence is the available proxy here; blank dates remain unknown.
    return set(site.events.day)


def recent_statistics(site, days: np.ndarray, width: int, known_days: set[int]) -> pd.DataFrame:
    positive = site.events[site.events.energy_j.gt(0)]
    times = positive.time.to_numpy()
    log_energy = np.log10(positive.energy_j.to_numpy())
    rows = []
    for day in days:
        start, middle, end = np.searchsorted(times, [day - width - BACKGROUND_DAYS, day - width, day])
        background, recent = log_energy[start:middle], log_energy[middle:end]
        nt, nb = len(recent), len(background)
        if nt >= 3 and nb >= BACKGROUND_MIN_EVENTS:
            z_variance = background.var(ddof=1) / nb + recent.var(ddof=1) / nt
            z = (background.mean() - recent.mean()) / np.sqrt(z_variance) if z_variance > 0 else np.nan
        else:
            z = np.nan
        observed = times[middle:end]
        if nt >= 3 and observed[-1] > observed[0]:
            gaps = np.diff(observed) / (observed[-1] - observed[0])
            nonzero = gaps[gaps > 0]
            qt = float(-(nonzero * np.log(nonzero)).sum() / np.log(nt - 1))
        else:
            qt = np.nan
        background_known = sum(i in known_days for i in range(day - width - BACKGROUND_DAYS, day - width))
        rows.append({"z": z, "qt": qt, "qt_count_scaled": qt / nt if nt else np.nan,
                     "recent_events": nt, "background_events": nb, "background_known_days": background_known})
    return pd.DataFrame(rows)


def matrix_for(columns: list[str], data: dict[str, np.ndarray], length: int) -> np.ndarray:
    return np.column_stack([data[key] for key in columns]) if columns else np.empty((length, 0))


def fit(columns: list[str], transformed: dict, counts: np.ndarray, fold: Fold):
    design = matrix_for(columns, transformed, len(counts))
    prediction, ridge, validation_nll, converged = _fit_arm(design, counts, fold.train, fold.validation, RIDGES)
    if not converged:
        raise RuntimeError(f"Poisson model failed to converge at {fold.name} for {columns}")
    return (prediction, validation_nll, ridge, design.shape[1])


def baseline_fit(transformed: dict, counts: np.ndarray, fold: Fold):
    history = [name for name in transformed if name.startswith("hist_")]
    choices = []
    for mask in range(2 ** len(ENVIRONMENT_GROUPS)):
        groups = [group for i, group in enumerate(ENVIRONMENT_GROUPS) if mask & (1 << i)]
        columns = history + [name for name in transformed if any(name.startswith(group + "_") for group in groups)]
        result = fit(columns, transformed, counts, fold)
        choices.append((_arm(mask), columns, result, mask))
    return min(choices, key=lambda item: (round(item[2][1], 12), item[2][3], item[3]))


def extra_features(stats: pd.DataFrame, train: np.ndarray) -> pd.DataFrame:
    extra = {}
    for name in FEATURES:
        valid = stats[name].notna()
        reference = stats.loc[train & valid, name]
        replacement = reference.median() if len(reference) else 0.0
        extra[f"hist_{name}_available"] = valid.to_numpy(dtype=float)
        extra[f"hist_{name}_value"] = stats[name].fillna(replacement)
    return pd.DataFrame(extra)


def check_archived_baseline(site: str, data: pd.DataFrame, name: str, result) -> None:
    archive_path = original_root(site) / site / "count_forecast.csv"
    archive = pd.read_csv(archive_path)
    np.testing.assert_array_equal(data.date, archive.date)
    np.testing.assert_array_equal(data.n_cd, archive.n_cd)
    np.testing.assert_allclose(result[0], archive[name], rtol=1e-8, atol=1e-10)


def fit_fold(data, features, statistics, fold, metadata) -> tuple[list[dict], pd.DataFrame]:
    n_cd = data.n_cd.to_numpy()
    base_transformed = _feature_matrix(features, fold.train)
    baseline_name, chosen_columns, baseline, _ = baseline_fit(base_transformed, n_cd, fold)
    if metadata["scenario"] == "main9" and fold.name == "frozen":
        check_archived_baseline(metadata["site"], data, baseline_name, baseline)

    extra = _feature_matrix(extra_features(statistics, fold.train), fold.train)
    transformed = {**base_transformed, **extra}
    availability_columns = [name for name in extra if name.endswith("_available")]
    forecasts = {"existing": baseline}
    for arm, predictors in ARMS.items():
        if arm == "existing":
            continue
        columns = chosen_columns + availability_columns + [f"hist_{name}_value" for name in predictors
                                                           if f"hist_{name}_value" in extra]
        forecasts[arm] = fit(columns, transformed, n_cd, fold)
    selected = min(forecasts, key=lambda arm: (round(forecasts[arm][1], 12), forecasts[arm][3]))
    diagnostics = []
    evaluated = data.loc[fold.evaluation, ["date", "day", "n_cd"]].reset_index(drop=True)
    for name, (pred, validation_nll, ridge, n_columns) in forecasts.items():
        key = metadata | {"fold": fold.name, "arm": name, "baseline_group": baseline_name,
                          "selected_by_validation": name == selected}
        diagnostics.append(key | {"validation_nll": validation_nll, "ridge": ridge, "n_predictors": n_columns,
                                  "train_days": int(fold.train.sum()), "val_days": int(fold.validation.sum()),
                                  "test_days": int(fold.evaluation.sum()),
                                  "train_events": int(n_cd[fold.train].sum()),
                                  "val_events": int(n_cd[fold.validation].sum()),
                                  "test_events": int(n_cd[fold.evaluation].sum()),
                                  "availability_channels": ",".join(availability_columns),
                                  "train_z_supported_days": int(statistics.loc[fold.train, "z"].notna().sum()),
                                  "train_qt_supported_days": int(statistics.loc[fold.train, "qt"].notna().sum()),
                                  "validation_z_supported_days": int(statistics.loc[fold.validation, "z"].notna().sum()),
                                  "validation_qt_supported_days": int(statistics.loc[fold.validation, "qt"].notna().sum()),
                                  "test_z_supported_days": int(statistics.loc[fold.evaluation, "z"].notna().sum()),
                                  "test_qt_supported_days": int(statistics.loc[fold.evaluation, "qt"].notna().sum())})
        evaluated[name] = pred[fold.evaluation]
    evaluated["validation_selected"] = evaluated[selected]
    evaluated["selection"] = selected
    evaluated = evaluated.assign(**metadata, fold=fold.name)
    evaluated = pd.concat([evaluated, statistics.loc[fold.evaluation].reset_index(drop=True)], axis=1)
    return diagnostics, evaluated


def summarize(predictions: pd.DataFrame) -> pd.DataFrame:
    output = []
    for (site, scenario), site_days in predictions.groupby(["site", "scenario"], sort=False):
        stages = dict(tuple(site_days.groupby("fold", sort=False)))
        stages["rolling_all"] = site_days[site_days.fold.ne("frozen")]
        evaluated_dates = stages["rolling_all"].date
        if evaluated_dates.duplicated().any():
            raise ValueError("An overlapping outer evaluation date was found")
        for stage, days in stages.items():
            if days.empty:
                continue
            days = days.sort_values("day")
            mask = days[["z", "qt"]].notna().all(axis=1)
            subsets = {"all": days, "complete_inputs": days[mask]}
            for subset, observations in subsets.items():
                if observations.empty:
                    continue
                counts = observations.n_cd.to_numpy()
                day_index = observations.day.to_numpy()
                outcomes = {arm: observations[arm].to_numpy() for arm in (*ARMS.keys(), "validation_selected")}
                nll = {name: poisson_nll(counts, pred) for name, pred in outcomes.items()}
                mae = {name: np.abs(counts - pred) for name, pred in outcomes.items()}
                brier = {name: ((counts > 0) + np.expm1(-pred)) ** 2 for name, pred in outcomes.items()}
                score_arms = ("availability", "Z", "Qt", "Z+Qt", "validation_selected")
                for block in BLOCK_LENGTHS:
                    block_ids, draws = _blocks(day_index, block, N_DRAWS, 202603 + block)
                    n_blocks = len(np.unique(block_ids))
                    if n_blocks < 3:
                        draws = draws[:0]
                    for arm, compare in product(score_arms, ("existing", "availability")):
                        if arm == compare:
                            continue
                        result = {"site": site, "threshold_j": int(days.threshold_j.iloc[0]),
                                  "scenario": scenario, "stage": stage, "subset": subset, "arm": arm,
                                  "reference": compare, "days": len(counts), "events": int(counts.sum()),
                                  "positive_days": int((counts > 0).sum()), "block_days": block, "blocks": n_blocks}
                        for metric, scores in (("nll", nll), ("mae", mae), ("brier", brier)):
                            delta = scores[compare] - scores[arm]
                            gain, low, high = _mean_and_interval(delta, block_ids, draws)
                            result.update({metric: scores[arm].mean(), f"reference_{metric}": scores[compare].mean(),
                                           f"{metric}_gain": gain, f"{metric}_lo": low, f"{metric}_hi": high})
                        output.append(result)
    return pd.DataFrame(output)


def run_site(site: str):
    threshold = THRESHOLDS[site]
    study = load_site(site, threshold, zhaolou_local=True)
    data = study.days.sort_values("day").reset_index(drop=True)
    if len(data) != data.day.nunique():
        raise ValueError(f"Duplicate issue days at workface {site}")
    known = known_history_days(study)
    day = data.day.to_numpy()
    field = Fields(study)
    features = pd.DataFrame([field.count_features(int(d)) for d in day])
    complete14 = np.array([all(i in known for i in range(d - 14, d)) for d in day])
    statistics = {window: recent_statistics(study, day, window, known) for window in (9, 14)}
    fold_records, forecasts, audit = [], [], []
    for name, width, restrict in SCENARIOS:
        meta = {"site": site, "threshold_j": threshold, "scenario": name, "window_days": width}
        for fold in folds(data):
            use = fold.restrict(complete14) if restrict else fold
            disposition = "fit" if (use.train.any() and use.validation.any() and use.evaluation.any()) else "insufficient"
            audit.append(meta | {"fold": use.name, "status": disposition, "train_days": int(use.train.sum()),
                                 "validation_days": int(use.validation.sum()), "test_days": int(use.evaluation.sum()),
                                 "test_complete14_days": int((use.evaluation & complete14).sum())})
            if disposition != "fit":
                continue
            diagnostics, performed = fit_fold(data, features, statistics[width], use, meta)
            fold_records.extend(diagnostics)
            forecasts.append(performed)
    return fold_records, forecasts, audit


def main(output: Path = OUTPUT) -> None:
    output.mkdir(parents=True, exist_ok=True)
    diagnostics, forecasts, audit = [], [], []
    for site in THRESHOLDS:
        results, scored, coverage = run_site(site)
        diagnostics.extend(results)
        forecasts.extend(scored)
        audit.extend(coverage)
        print(f"Completed {site}: {len(scored)} count fits", flush=True)
    predictions = pd.concat(forecasts, ignore_index=True)
    summarize(predictions).to_csv(output / "count_summary.csv", index=False)
    predictions.to_csv(output / "count_forecasts.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(output / "count_selection.csv", index=False)
    pd.DataFrame(audit).to_csv(output / "count_coverage.csv", index=False)
    protocol = {"threshold_j": THRESHOLDS, "scenarios": SCENARIOS, "background_days": BACKGROUND_DAYS,
                "background_min_positive_energy_events": BACKGROUND_MIN_EVENTS, "ridges": RIDGES,
                "bootstrap_calendar_days": BLOCK_LENGTHS, "bootstrap_draws": N_DRAWS,
                "frozen_split": "Existing localized training, validation and held-out count days",
                "rolling_splits": "First 60% of development forms warm-up. Last 40% in three disjoint outer blocks; "
                                  "last 15% of total development length before each block is its validation cohort",
                "extra_features": "Z is a standardized difference in log-energy means. Qt is Shannon entropy of positive "
                                  "neighboring gaps divided by log(n-1). All event timestamps precede issue midnight.",
                "coverage": "The 14-day scenarios restrict all roles to dates with recorded history on every day. "
                            "1208 accepts documented zero days; other sites use in-domain catalogue presence as proxy.",
                "target": "The count of in-domain events at or above each study threshold on the following day.",
                "score_sign": "Reference minus candidate; positive is improvement."}
    (output / "count_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
