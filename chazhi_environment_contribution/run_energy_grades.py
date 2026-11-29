"""Forecast log10(E/1 J) directly on the fixed next-day XYZ grid."""

from argparse import ArgumentParser
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score

from run_energy_fields import archive_models, expected_counts
from run_mixed_strengths import THRESHOLDS
from fields import Fields
from site_data import HERE, load_site
from spatial_attribution import intervals

OUTPUT = HERE / "energy_grade_experiment"
HISTORY = ("fixed_median", "recent9_median", "recent30_median", "history_ridge")
DIRECT_LOCAL = ("position_ridge", "environment_ridge", "environment_forest")
LOCAL = (*DIRECT_LOCAL, "supported_local")


class GradeFeatures:
    def __init__(self, field, median, training_voxels):
        self.field = field
        self.median = median
        # Low energy rows are only counted as history, not used as target grades.
        self.grade = np.log10(np.maximum(field.energy, field.site.threshold_j))
        points = field.grid.query
        self.normal_xyz = ((points - points.mean(axis=0)) / np.ptp(points, axis=0)).astype(np.float32)
        self.width = np.array([100., 100., 45.])
        self.kernel_scale = (2 * np.pi)**1.5 * np.prod(self.width / field.grid.steps)
        # Count training observations near each voxel, with a spatially decaying weight.
        self.support = field.grid.blur(training_voxels, np.ones(len(training_voxels)), self.width) * self.kernel_scale

    def make(self, day, obs, index=slice(None)):
        f = self.field
        recent, _, _ = f.rows(day)
        back30 = slice(np.searchsorted(f.time, day - 30), recent.stop)
        known = f.is_high[recent]
        assert (f.day[back30] < day).all()
        levels = self.grade[recent][known]
        levels30 = self.grade[back30][f.is_high[back30]]
        anchor = np.full(7, self.median)
        recent9 = float(np.median(np.concatenate([levels, anchor])))
        recent30 = float(np.median(np.concatenate([levels30, anchor])))
        daily = np.array([recent9, recent30, np.log1p(len(levels)), np.log1p(len(levels30)),
                          np.log1p(recent.stop - recent.start)])
        observed_voxels = f.voxels[recent][known]
        weights = np.ones(len(observed_voxels))
        density = f.grid.blur(observed_voxels, weights, self.width)[index] * self.kernel_scale
        magnitude = f.grid.blur(observed_voxels, levels, self.width)[index] * self.kernel_scale
        local_level = (magnitude + 3 * recent9) / (density + 3)
        h = np.broadcast_to(daily, (len(density), len(daily)))
        position = np.column_stack([h, self.normal_xyz[index], local_level, np.log1p(density)])
        return {"fixed_median": np.full(len(density), self.median), "recent9_median": h[:, 0],
                "recent30_median": h[:, 1], "history_ridge": h, "position_ridge": position,
                "environment_ridge": np.column_stack([position, obs.features[index]]), "support": self.support[index]}


def observations(field, features, dates):
    records, keys = [], []
    for row in dates[dates.n_cd.gt(0)].itertuples(index=False):
        obs = field.build(row.day)
        _, _, target = field.rows(row.day)
        selected = field.is_high[target]
        true_grade = np.log10(field.energy[target][selected])
        np.testing.assert_array_equal(obs.targets, field.voxels[target][selected])
        assert len(obs.targets) == row.n_cd
        records.append(features.make(row.day, obs, obs.targets))
        keys.append(pd.DataFrame({"date": row.date, "day": row.day, "event_on_day": np.arange(1, row.n_cd + 1),
                                  "voxel": obs.targets, "actual_grade": true_grade}))
    rows = pd.concat(keys, ignore_index=True)
    return {key: np.concatenate([x[key] for x in records]) for key in records[0]}, rows


def feature_name(name):
    return "environment_ridge" if name == "environment_forest" else name


def transform(x, center, scale):
    return np.clip((x - center) / scale, -6, 6)


def fit_regressor(name, train, val, outcome, validation, lower):
    key = feature_name(name)
    center = train[key].mean(axis=0)
    scale = np.maximum(train[key].std(axis=0), .05)
    x = transform(train[key], center, scale)
    v = transform(val[key], center, scale)
    candidates = []
    if name.endswith("forest"):
        models = [(f"depth={depth}, leaf={leaf}", RandomForestRegressor(n_estimators=96, max_depth=depth,
                   min_samples_leaf=leaf, max_features=.75, random_state=1729, n_jobs=1))
                  for depth, leaf in ((3, 15), (5, 12))]
    else:
        models = [(f"alpha_per_event={penalty:g}", Ridge(alpha=len(x) * penalty)) for penalty in (.03, .3, 3.)]
    for label, model in models:
        fitted = model.fit(x, outcome)
        val_score = np.abs(np.maximum(fitted.predict(v), lower) - validation).mean()
        candidates.append((round(val_score, 12), label, fitted))
    _, label, fitted = min(candidates, key=lambda row: row[0])
    return fitted, center, scale, label


def prediction(name, fitted, source, lower):
    if name not in fitted:
        return source[name]
    if name == "supported_local":
        baseline, candidate, shrinkage, _ = fitted[name]
        site_grade = prediction(baseline, fitted, source, lower)
        local_grade = prediction(candidate, fitted, source, lower)
        weight = source["support"] / (source["support"] + shrinkage)
        return site_grade + weight * (local_grade - site_grade)
    model, center, scale, _ = fitted[name]
    return np.maximum(model.predict(transform(source[feature_name(name)], center, scale)), lower)


def binary_metrics(prob, y, threshold=.50):
    prob = np.clip(prob, 1e-12, 1 - 1e-12)
    choice = prob >= threshold
    has_both_classes = y.any() and (~y).any()
    return {"nll": float(np.mean(-np.log(np.where(y, prob, 1 - prob)))),
            "brier": float(np.mean((prob - y)**2)), "accuracy": float(np.mean(choice == y)),
            "decision_threshold": threshold,
            "roc_auc": roc_auc_score(y, prob) if has_both_classes else np.nan,
            "average_precision": average_precision_score(y, prob) if has_both_classes else np.nan,
            "hits_upper": int(np.sum(choice & y)), "actual_upper": int(y.sum()),
            "recall_upper": float(choice[y].mean()) if y.any() else np.nan,
            "precision_upper": float(y[choice].mean()) if choice.any() else np.nan,
            "false_upper": int(np.sum(choice & ~y)), "predicted_upper": int(choice.sum())}


def decade_models(train, val, test, grade_data, base):
    outcomes = [(grade >= base + 1) for grade in grade_data]
    a, b, c = outcomes
    prior = (a.sum() + .5) / (len(a) + 1.)
    support = min(a.sum(), (~a).sum()) >= 5 and min(b.sum(), (~b).sum()) >= 3
    base_row = {"model": "train_decade_prior", "eligible_for_local_fit": bool(support),
                "validation_nll": binary_metrics(np.full(len(b), prior), b)["nll"],
                **binary_metrics(np.full(len(c), prior), c)}
    result = [base_row]
    saved = None
    if support:
        key = "environment_ridge"
        center, scale = train[key].mean(axis=0), np.maximum(train[key].std(axis=0), .05)
        x, v, t = (transform(part[key], center, scale) for part in (train, val, test))
        models = []
        for c_value in (.01, .1, 1.):
            model = LogisticRegression(C=c_value, max_iter=500, tol=1e-7).fit(x, a)
            metric = binary_metrics(model.predict_proba(v)[:, 1], b)["nll"]
            models.append((metric, c_value, model))
        metric, _, model = min(models, key=lambda row: (round(row[0], 10), row[1]))
        predictions = model.predict_proba(t)[:, 1]
        result.append({"model": "environment_decade_logistic", "eligible_for_local_fit": True,
                       "validation_nll": metric, **binary_metrics(predictions, c)})
        probability = model.predict_proba(v)[:, 1]
        # Check one high-grade decision rule on validation. Scores above use the same probabilities.
        def validation_f1(threshold):
            positive = probability >= threshold
            return 2 * np.sum(positive & b) / (positive.sum() + b.sum())

        threshold = max(np.unique(probability), key=lambda cut: (validation_f1(cut), cut))
        result.append({"model": "environment_decade_logistic_f1", "eligible_for_local_fit": True,
                       "validation_nll": metric, **binary_metrics(predictions, c, float(threshold))})
        if metric < base_row["validation_nll"]:
            saved = model, center, scale
    return pd.DataFrame(result), prior, saved


def score_site(site):
    threshold = THRESHOLDS[site]
    lower = np.log10(threshold)
    base = int(np.floor(lower))
    site_data = load_site(site, threshold, zhaolou_local=True)
    field = Fields(site_data)
    phases = {phase: rows for phase, rows in site_data.days.groupby("split")}
    assert phases["train"].day.max() < phases["validation"].day.min() and phases["validation"].day.max() < phases["evaluation"].day.min()
    selected_events = site_data.events[site_data.events.energy_j.ge(threshold) & site_data.events.day.isin(phases["train"].day)]
    median = float(np.median(np.log10(selected_events.energy_j)))
    extraction = GradeFeatures(field, median, field.voxels[selected_events.index.to_numpy()])
    train, fit_true = observations(field, extraction, phases["train"])
    val, valid_true = observations(field, extraction, phases["validation"])
    test, test_true = observations(field, extraction, phases["evaluation"])
    y, u, a = (table.actual_grade.to_numpy() for table in (fit_true, valid_true, test_true))
    assert len(y) == len(selected_events)
    fitted = {name: fit_regressor(name, train, val, y, u, lower) for name in (*HISTORY[-1:], *DIRECT_LOCAL)}
    val_mae = {name: np.abs(prediction(name, fitted, val, lower) - u).mean() for name in (*HISTORY, *DIRECT_LOCAL)}
    history = min(HISTORY, key=val_mae.get)
    unconstrained = min(DIRECT_LOCAL, key=val_mae.get)
    def evaluate_support(shrinkage):
        setup = (history, unconstrained, shrinkage, f"prior_equivalent_events={shrinkage:g}")
        combined = prediction("supported_local", {**fitted, "supported_local": setup}, val, lower)
        return np.abs(combined - u).mean(), setup

    val_mae["supported_local"], fitted["supported_local"] = min(
        (evaluate_support(k) for k in (4., 12., 32.)), key=lambda row: row[0])
    local = min(LOCAL, key=val_mae.get)
    chosen = min((history, local), key=val_mae.get)
    print(site, "continuous", history, local, chosen, flush=True)
    base_loss = np.abs(prediction(history, fitted, test, lower) - a)
    tests, report = [], []
    for name in (*HISTORY, *LOCAL):
        forecast = prediction(name, fitted, test, lower)
        excess = forecast - a
        error = np.abs(excess)
        gain = base_loss - error
        lo, hi = intervals(gain[:, None], test_true.day.to_numpy())
        report.append({"site": site, "threshold_j": threshold, "model": name,
                       "history_selected": name == history, "local_selected": name == local,
                       "forecast_selected": name == chosen, "training_configuration": fitted[name][-1] if name in fitted else "",
                       "validation_grade_mae": val_mae[name], "events": len(a), "grade_mae": error.mean(),
                       "grade_rmse": np.sqrt(np.mean(excess**2)), "grade_bias": excess.mean(),
                       "within_half_level": (error <= .5).mean(), "gain_vs_history": gain.mean(),
                       "gain_ci_low": lo[0], "gain_ci_high": hi[0]})
        tests.append(test_true.assign(site=site, model=name, predicted_grade=forecast, absolute_grade_error=error))
    decade, prior, higher = decade_models(train, val, test, (y, u, a), base)
    decade = decade.assign(site=site, threshold_j=threshold, base_grade=base, events=len(a))
    visible_levels = range(min(3, base), max(6, int(np.floor(max(y.max(), u.max(), a.max())))) + 1)
    level_counts = [{"site": site, "split": phase, "grade": int(level), "count": int(np.sum(np.floor(actual) == level))}
                    for phase, actual in (("train", y), ("validation", u), ("evaluation", a)) for level in visible_levels]
    output = OUTPUT / site
    output.mkdir(parents=True, exist_ok=True)
    for label, table in (("连续能级评分", pd.DataFrame(report)), ("留后逐震能级", pd.concat(tests, ignore_index=True)),
                         ("整能级评分", decade), ("整能级样本", pd.DataFrame(level_counts))):
        table.to_csv(output / f"{label}.csv", index=False, encoding="utf-8-sig")
    # A predeclared illustrative selection from positive days. Only the diagram is selected this way.
    evaluated = phases["evaluation"][phases["evaluation"].n_cd.gt(0)]
    row = evaluated.iloc[len(evaluated) // 2]
    day = int(row.day)
    obs = field.build(day)
    features = extraction.make(day, obs)
    grade = prediction(chosen, fitted, features, lower).reshape(field.grid.shape)
    local_grade = prediction(local, fitted, features, lower).reshape(field.grid.shape)
    occurrence, beta, count_arm, spatial_arm = archive_models(site, site_data.days)
    rate = expected_counts(obs, beta, occurrence[day]).reshape(grade.shape)
    if higher is None:
        upper = np.full(grade.shape, prior)
    else:
        clf, center, scale = higher
        upper = clf.predict_proba(transform(features["environment_ridge"], center, scale))[:, 1].reshape(grade.shape)
    projections = {}
    for plane, axis in (("xy", 2), ("xz", 1), ("yz", 0)):
        projections[f"grade_{plane}"] = (grade * rate).sum(axis=axis) / rate.sum(axis=axis)
    _, _, target = field.rows(day)
    take = field.is_high[target]
    np.savez_compressed(output / "forecast_grade.npz", site=site, date=str(row.date), threshold_j=threshold,
                        x_edges=field.grid.edges[0], y_edges=field.grid.edges[1], z_edges=field.grid.edges[2],
                        grade_xyz=grade.astype(np.float32), local_candidate_grade_xyz=local_grade.astype(np.float32),
                        expected_count_xyz=rate.astype(np.float32), training_support_xyz=extraction.support.reshape(grade.shape),
                        upper_decade_grade=base + 1,
                        upper_decade_probability_xyz=upper.astype(np.float32),
                        observed_xyz=field.points[target][take], observed_grade=np.log10(field.energy[target][take]),
                        selected_model=chosen, **projections)
    metadata = {"site": site, "threshold_j": threshold, "continuous_target": "log10(E/1 J)",
                "discrete_rule": "floor(log10(E/1 J)), with upper decades pooled for scoring",
                "selected_model": chosen, "history_model": history, "local_model": local,
                "unconstrained_model": unconstrained, "spatial_support_shrinkage": fitted["supported_local"][2],
                "upper_decade_grade": base + 1, "local_class_fit_supported": len(decade) > 1,
                "selected_class_model": "environment_decade_logistic" if higher is not None else "train_decade_prior",
                "validation_selected_count_arm": count_arm, "validation_selected_space_arm": spatial_arm,
                "display_date": str(row.date), "phase_days": {name: len(dates) for name, dates in phases.items()}}
    (output / "protocol.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(site, "done", flush=True)


def collect():
    for name in ("连续能级评分", "整能级评分", "整能级样本"):
        tables = [pd.read_csv(OUTPUT / site / f"{name}.csv") for site in THRESHOLDS]
        pd.concat(tables, ignore_index=True).to_csv(OUTPUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        print(name, sum(len(x) for x in tables))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    if args.collect:
        collect()
    else:
        for site in args.only or THRESHOLDS:
            score_site(site)


if __name__ == "__main__":
    main()
