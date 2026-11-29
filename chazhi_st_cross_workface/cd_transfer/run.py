"""Run bidirectional C+D forecast transfer. Execute from the experiment project."""

import csv
import json
import platform
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import scipy
from scipy.special import gammaln

from .catalog import CAL_END, CELL_M, ROOT, TRAIN_END, load_cohort, sha256
from .models import (
    BASE_COMPONENTS, CAL_COUNT_PRIOR, CAL_SPACE_PRIOR, COUNT_RIDGE, FRONT_COMPONENTS, HISTORY_SIGMA_M,
    RELATIVE_BOUNDS, RELATIVE_SIGMA_M, SPATIAL_FOLDS, calibrate, calibration_samples, design,
    dynamic_grids, estimate_count, fit_source, indexes, mix_weights, relative_grid, target_counts,
)


OUT = ROOT / "cd_transfer" / "results"
BUDGETS = (0.01, 0.05, 0.10)
MARCH_DAYS = 14
APRIL_FIRST, APRIL_LAST = date(2023, 4, 10), date(2023, 4, 23)
BOOTSTRAP_REPEATS, BOOTSTRAP_BLOCK_DAYS = 4000, 14
PAIRING = {
    "xy_local_minus_frozen": ("local_xy", "frozen_xy"),
    "xy_calibration_minus_frozen": ("calibrated_xy", "frozen_xy"),
    "xy_calibration_minus_small_local": ("calibrated_xy", "small_local_xy"),
    "local_relative_minus_xy": ("local_relative", "local_xy"),
    "frozen_relative_minus_xy": ("frozen_relative", "frozen_xy"),
    "calibration_relative_minus_frozen": ("calibrated_relative", "frozen_relative"),
    "source_prior_swap_with_local_weights": ("local_weights_source_prior", "local_relative"),
    "local_prior_swap_with_frozen_weights": ("frozen_weights_local_prior", "frozen_relative"),
    "april_calibration_minus_frozen": ("april_calibrated_relative", "frozen_relative"),
    "april_calibration_minus_small_local": ("april_calibrated_xy", "april_small_local_xy"),
    "local_xy_minus_history": ("local_xy", "history9"),
    "frozen_xy_minus_history": ("frozen_xy", "history9"),
}


@dataclass(frozen=True)
class Arm:
    mu: float
    weights: np.ndarray
    prior: str | None = None


def write_csv(name, rows):
    path = OUT / name
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, payload):
    (OUT / name).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n", encoding="utf-8"
    )


def weight_info(model):
    return {
        "count_beta": model.beta.tolist(),
        "xy_weights": dict(zip(BASE_COMPONENTS, model.base_weights.tolist(), strict=True)),
        "relative_weights": dict(zip(FRONT_COMPONENTS, model.front_weights.tolist(), strict=True)),
        "relative_prior_c_d_events": model.relative_prior_events,
    }


def small_local(cohort, dates, terms):
    values = np.concatenate(list(terms.values())) if terms else np.empty((0, 3))
    return estimate_count(cohort, dates), mix_weights(values, np.ones(3))


def cutoff_status(flat, indexes_, fraction):
    cells = max(1, int(np.floor(len(flat) * fraction)))
    threshold = np.partition(flat, len(flat) - cells)[len(flat) - cells]
    greater = np.count_nonzero(flat > threshold)
    tied = np.flatnonzero(flat == threshold)
    last = tied[cells - greater - 1]
    return ((flat[indexes_] > threshold) | ((flat[indexes_] == threshold) & (indexes_ <= last))), cells


def score(cohort, day, name, arm, grids, extras):
    events = cohort.cd(day)
    flat = np.einsum("i,ijk->jk", arm.weights[:3], grids).ravel()
    if arm.prior is not None:
        flat += arm.weights[3] * extras[arm.prior].ravel()
    assert np.isclose(flat.sum(), 1.0, rtol=0, atol=1e-10) and np.all(flat > 0) and arm.mu > 0
    ix = indexes(events.xy, cohort.bounds)
    event_nll = -np.log(flat[ix])
    n = len(events)
    cell_factorial = gammaln(np.unique(ix, return_counts=True)[1] + 1).sum()
    daily_nll = arm.mu - n * np.log(arm.mu) + gammaln(n + 1)
    joint_nll = arm.mu - n * np.log(arm.mu) + event_nll.sum() + cell_factorial
    assert np.isclose(joint_nll, daily_nll + event_nll.sum() + cell_factorial - gammaln(n + 1))
    daily = {
        "face": cohort.name, "date": day, "model": name, "n_cd": n, "mu": arm.mu,
        "count_nll": daily_nll, "count_ae": abs(n - arm.mu), "joint_nll": joint_nll,
        "space_nll_sum": event_nll.sum(), "space_gain_sum": n * np.log(len(flat)) - event_nll.sum(),
        "front_dminus2_usable": day in cohort.front,
    }
    event_rows = [
        {"face": cohort.name, "date": day, "model": name, "event_id": key,
         "band": int(band), "xy_nll": float(loss), "xy_info_gain": float(np.log(len(flat)) - loss)}
        for key, band, loss in zip(events.ids, events.band, event_nll, strict=True)
    ]
    for budget in BUDGETS:
        label = f"hit_{budget:.0%}"
        hit, cells = cutoff_status(flat, ix, budget) if n else (np.empty(0), int(len(flat) * budget))
        daily[label] = int(hit.sum())
        daily[f"area_{budget:.0%}"] = cells * CELL_M**2
        for row, status in zip(event_rows, hit, strict=True):
            row[label] = int(status)
    return daily, event_rows


def evaluate(target, source, local, transferred):
    march = target.days["calibration"][:MARCH_DAYS]
    april = [d for d in target.days["test"] if APRIL_FIRST <= d <= APRIL_LAST]
    assert len(march) == len(april) == 14
    updates = {}
    for label, dates in (("march", march), ("april", april)):
        terms = calibration_samples(target, dates)
        fitted = calibrate(transferred, target, dates, terms)
        beta, weights = small_local(target, dates, terms)
        assert fitted.relative_prior is transferred.relative_prior
        assert np.array_equal(fitted.beta[1:], transferred.beta[1:])
        updates[label] = (fitted, beta, weights)

    daily, events = [], []
    for day in target.days["test"]:
        x = design(target, [day])[0]
        march_fit, march_beta, march_weights = updates["march"]
        history9 = np.dot(np.expm1(x[[2, 4, 6]]), [1, 2, 6]) / 9
        history = Arm(max(float(history9), 0.05), np.asarray([0.01, 0.495, 0.495]))
        arms = {"history9": history, "small_local_xy": Arm(np.exp(x @ march_beta), march_weights)}
        for label, model, prior in (
            ("local", local, "local"), ("frozen", transferred, "source"), ("calibrated", march_fit, "source"),
        ):
            mu = np.exp(x @ model.beta)
            arms[f"{label}_xy"] = Arm(mu, model.base_weights)
            arms[f"{label}_relative"] = Arm(mu, model.front_weights, prior)
        arms["local_weights_source_prior"] = Arm(arms["local_relative"].mu, local.front_weights, "source")
        arms["frozen_weights_local_prior"] = Arm(arms["frozen_relative"].mu, transferred.front_weights, "local")
        if day > APRIL_LAST:
            model, beta, weights = updates["april"]
            mu = np.exp(x @ model.beta)
            arms["april_calibrated_xy"] = Arm(mu, model.base_weights)
            arms["april_calibrated_relative"] = Arm(mu, model.front_weights, "source")
            arms["april_small_local_xy"] = Arm(np.exp(x @ beta), weights)

        grids = dynamic_grids(target, day)
        extras = {
            "local": relative_grid(target, day, local.relative_prior, grids[0]),
            "source": relative_grid(target, day, transferred.relative_prior, grids[0]),
        }
        for label, arm in arms.items():
            row, event_rows = score(target, day, label, arm, grids, extras)
            daily.append(row)
            events.extend(event_rows)

    audit = {"source": source.name}
    for label, days in (("march", march), ("april", april)):
        model, beta, weights = updates[label]
        audit[label] = {
            "dates": days, "cd_events": int(target_counts(target, days).sum()),
            "updated": weight_info(model), "small_local_beta": beta.tolist(), "small_local_weights": weights.tolist(),
        }
    return daily, events, audit


METRICS = {
    "count_nll_per_day": ("count_nll", "day"),
    "mae_per_day": ("count_ae", "day"),
    "joint_nll_per_day": ("joint_nll", "day"),
    "xy_nll_per_cd": ("space_nll_sum", "event"),
    "xy_info_gain_per_cd": ("space_gain_sum", "event"),
    **{f"hit_{b:.0%}": (f"hit_{b:.0%}", "event") for b in BUDGETS},
}


def summarize(daily, cohorts):
    models = sorted({r["model"] for r in daily})
    by_face = {(r["face"], r["model"], r["date"]): r for r in daily}
    summaries, pairs = [], []
    complete = {c.name: {r["date"] for r in c.target_ledger if r["history_all_nonempty"]} for c in cohorts}
    common_days = set(cohorts[0].days["test"]) & set(cohorts[1].days["test"])
    for cohort in cohorts:
        own = set(cohort.days["test"])
        samples = {
            "primary": own,
            "common_dates": common_days,
            "nonempty_9day_history": own & complete[cohort.name],
            "known_front": own & set(cohort.front),
            "after_april_update": {day for day in own if day > APRIL_LAST},
        }
        for sample, date_set in samples.items():
            eligible = {}
            for model in models:
                rows = [by_face[(cohort.name, model, day)] for day in sorted(date_set)
                        if (cohort.name, model, day) in by_face]
                if len(rows) != len(date_set):
                    continue
                eligible[model] = rows
                n_cd = sum(r["n_cd"] for r in rows)
                summaries.append({
                    "face": cohort.name, "sample": sample, "model": model, "days": len(rows),
                    "n_cd": n_cd, "positive_days": sum(r["n_cd"] > 0 for r in rows),
                    "mean_mu": np.mean([r["mu"] for r in rows]),
                    **{key: sum(r[field] for r in rows) / (n_cd if unit == "event" else len(rows))
                       for key, (field, unit) in METRICS.items()},
                })
            for label, (a, b) in PAIRING.items():
                if a in eligible and b in eligible:
                    pairs.extend(bootstrap(cohort.name, sample, label, eligible[a], eligible[b]))
    return summaries, pairs


def bootstrap(face, sample, label, a, b, metrics=METRICS):
    assert [(r["date"], r["n_cd"]) for r in a] == [(r["date"], r["n_cd"]) for r in b]
    start = date(2023, 4, 1)
    blocks = np.array([(r["date"] - start).days // BOOTSTRAP_BLOCK_DAYS for r in a])
    _, inverse = np.unique(blocks, return_inverse=True)
    size = len(np.unique(inverse))
    draws = np.random.default_rng(20261121).integers(size, size=(BOOTSTRAP_REPEATS, size))
    rows = []
    for key, (field, unit) in metrics.items():
        weight = np.asarray([r["n_cd"] if unit == "event" else 1 for r in a])
        diff = np.asarray([x[field] - y[field] for x, y in zip(a, b, strict=True)])
        numer = np.bincount(inverse, weights=diff)[draws].sum(axis=1)
        denom = np.bincount(inverse, weights=weight)[draws].sum(axis=1)
        low, high = np.quantile(numer[denom > 0] / denom[denom > 0], [0.025, 0.975])
        rows.append({
            "face": face, "sample": sample, "comparison": label, "model_a": a[0]["model"],
            "model_b": b[0]["model"], "metric": key, "delta_a_minus_b": diff.sum() / weight.sum(),
            "block95_lo": low, "block95_hi": high, "denominator": int(weight.sum()), "blocks": size,
        })
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cohorts = [load_cohort(name) for name in ("6306", "1208")]
    source_files = sorted({path for c in cohorts for path in c.source_files})
    signatures = {str(p): sha256(p) for p in source_files}
    fitted = {}
    for cohort in cohorts:
        print(f"Fitting {cohort.name} source models", flush=True)
        fitted[cohort.name] = fit_source(cohort)
    daily, events, updates = [], [], {}
    for target, source in ((cohorts[0], cohorts[1]), (cohorts[1], cohorts[0])):
        print(f"Scoring {source.name} -> {target.name}", flush=True)
        d, e, audit = evaluate(target, source, fitted[target.name], fitted[source.name])
        daily.extend(d)
        events.extend(e)
        updates[target.name] = audit
    summary, paired = summarize(daily, cohorts)
    write_csv("daily_predictions.csv", daily)
    write_csv("event_metrics.csv", events)
    write_csv("summary.csv", summary)
    write_csv("paired_deltas.csv", paired)
    write_csv("cohort.csv", [line for c in cohorts for line in c.target_ledger])
    np.savez_compressed(OUT / "relative_priors.npz", **{
        f"face_{name}": model.relative_prior for name, model in fitted.items()
    })
    write_json("weights.json", {
        "source_models": {name: weight_info(model) for name, model in fitted.items()}, "target_updates": updates,
    })
    assert signatures == {str(p): sha256(p) for p in source_files}
    write_json("protocol.json", {
        "sources_sha256": signatures,
        "code_sha256": {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))},
        "environment": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
        "calendar_timezone": "Asia/Shanghai",
        "splits": {
            "train_end": TRAIN_END, "primary_cal_end": CAL_END,
            "primary_cal_first_eligible_days": MARCH_DAYS, "april_cal": [APRIL_FIRST, APRIL_LAST],
            "by_face": {c.name: {
                k: {
                    "first": days[0], "last": days[-1], "days": len(days), "cd": int(target_counts(c, days).sum()),
                    "days_with_front": sum(d in c.front for d in days),
                    "cd_with_front": sum(len(c.cd(d)) for d in days if d in c.front),
                    "d_events": sum(int((c.cd(d).band == 3).sum()) for d in days),
                    "explicit_blast_cd": sum(int(c.cd(d).blast.sum()) for d in days) if c.name == "1208" else None,
                }
                for k, days in c.days.items()
            } for c in cohorts},
        },
        "bounds": {c.name: c.bounds for c in cohorts},
        "features": ["bias", "log1p_AB_D1", "log1p_CD_D1", "log1p_AB_mean_D2_D3",
                     "log1p_CD_mean_D2_D3", "log1p_AB_mean_D4_D9", "log1p_CD_mean_D4_D9"],
        "model": {
            "cell_m": CELL_M, "history_sigma_m": HISTORY_SIGMA_M, "relative_sigma_m": RELATIVE_SIGMA_M,
            "relative_bounds_m": RELATIVE_BOUNDS, "blocked_spatial_folds": SPATIAL_FOLDS,
            "count_ridge": COUNT_RIDGE, "cal_count_pseudoevents": CAL_COUNT_PRIOR,
            "cal_spatial_pseudoevents": CAL_SPACE_PRIOR, "history_mean_floor": 0.05,
        },
        "bootstrap": {"calendar_block_days": BOOTSTRAP_BLOCK_DAYS, "resamples": BOOTSTRAP_REPEATS, "seed": 20261121},
        "directions": ["6306->1208", "1208->6306"],
        "native_test_prediction_rows": len(daily), "event_prediction_rows": len(events),
    })
    print(f"Saved {len(daily)} day-model and {len(events)} event-model predictions to {OUT}", flush=True)


if __name__ == "__main__":
    main()
