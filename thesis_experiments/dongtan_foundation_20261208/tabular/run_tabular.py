"""Frozen TabICLv2 for 6306 daily occurrence under the thesis's D−2 protocol."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln, xlogy
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RISK = ROOT / "dongtan_validation_optimization_20261205/risk"
sys.path[:0] = [str(HERE / "runtime"), str(RISK)]
from calibrate_region_risk import PROJECT, exact_target_domain, load
from tabicl import TabICLClassifier


MODEL = HERE / "models/tabicl-classifier-v2-20260212.ckpt"
MODEL_REVISION = "4dcd344ece2c00be9e831fdd35bed57b5ad83e19"
MODEL_SHA = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
TRAIN_END = pd.Timestamp("2021-12-30")
CALIBRATION_END = pd.Timestamp("2022-12-30")
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
EPSILON = 1e-8


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def causal_design():
    raw_events, rates = load()
    events, _ = exact_target_domain(raw_events, rates)
    domain = json.loads((PROJECT / "config/domain.json").read_text("utf-8"))
    calendar = pd.date_range(domain["calendar"][0], rates.index.max(), name="day")
    levels = ((100, 1_000), (1_000, 10_000), (10_000, 100_000), (100_000, np.inf))
    daily = pd.DataFrame({band: events.loc[events.energy_j.ge(lo) & events.energy_j.lt(hi)].groupby("day").size()
                          for band, (lo, hi) in zip("abcd", levels, strict=True)}).reindex(calendar).fillna(0)
    counts = (daily["c"] + daily["d"]).astype(int)
    np.testing.assert_array_equal(counts.reindex(rates.index), rates["count"])

    history = daily.assign(cd=counts).shift(2)
    catalogue = history[["cd"]].rename(columns={"cd": "count_d2"})
    for days in (7, 28, 59):
        block = history.rolling(days, min_periods=days).mean()
        catalogue = catalogue.join(block.add_suffix(f"_mean_{days}"))

    report = pd.read_csv(PROJECT / "data/reference/production_daily.csv", parse_dates=["source_day"])
    report = report.set_index("source_day", verify_integrity=True).reindex(calendar - pd.Timedelta(days=2))
    report.index = calendar
    advance = report.advance_m.where(report.advance_valid.eq(1))
    cumulative = report.cumulative_m.where(report.chainage_valid.eq(1))
    operation = pd.DataFrame({"advance_d2": advance, "chainage_d2": cumulative,
                              "reported_stop_d2": report.production_opinion.eq("停止生产").where(report.opinion_valid.eq(1)),
                              "report_absent_d2": report.advance_valid.isna().astype(int),
                              "days_reported_7": advance.notna().rolling(7).sum(),
                              "advance_last7_mean": advance.rolling(7, min_periods=1).mean()}, index=calendar)
    inputs = catalogue.join(operation.astype(float))
    train = inputs.index[inputs.index.to_series().between(calendar[60], TRAIN_END)]
    assert train.max() <= rates.index.min() - pd.Timedelta(days=2)
    assert CALIBRATION_END <= rates.loc[rates["split"].eq("evaluation")].index.min() - pd.Timedelta(days=2)
    assert rates["asof_day"].eq(rates.index - pd.Timedelta(days=2)).all()
    views = {"catalogue": list(catalogue.columns), "catalogue_operations": list(inputs.columns)}
    return inputs, train, rates, counts, views


def predict_tabicl(train, test, truth, device):
    # Fit preprocessing on historical days only. Use the same numerical matrix for logistic regression.
    transform = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    x = transform.fit_transform(train)
    query = transform.transform(test)
    simple = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=1000))
    simple.fit(x, truth)
    tree = HistGradientBoostingClassifier(max_leaf_nodes=7, max_iter=120, learning_rate=0.05,
                                          min_samples_leaf=20, l2_regularization=1.0, early_stopping=False,
                                          random_state=6306)
    tree.fit(x, truth)
    classifier = TabICLClassifier(n_estimators=4, n_jobs=1, random_state=6306, model_path=MODEL,
                                  allow_auto_download=False, use_fa3=False, device=device)
    classifier.fit(x, truth)
    # Confirm the same case receives the same forecast when hidden among later queries.
    probe = [0, len(query) // 2, len(query) - 1]
    one = np.array([classifier.predict_proba(query[[i]])[0, 1] for i in probe])
    batch = classifier.predict_proba(query)[:, 1]
    drift = float(np.max(np.abs(one - batch[probe])))
    if drift > 1e-5:
        batch = np.array([classifier.predict_proba(row[None])[0, 1] for row in query])
    return {"logistic": simple.predict_proba(query)[:, 1], "small_tree": tree.predict_proba(query)[:, 1],
            "tabicl": batch}, {"single_vs_batched_max_delta": drift, "used_single_query": drift > 1e-5}


def binary_loss(probability, target):
    p = np.clip(probability, EPSILON, 1 - EPSILON)
    return -xlogy(target, p) - xlogy(1 - target, 1 - p)


def blend(recent, candidate, truth, calibration):
    trial = {w: binary_loss(((1 - w) * recent + w * candidate)[calibration], truth[calibration]).mean()
             for w in BLEND_WEIGHTS}
    chosen = min(trial, key=lambda w: (trial[w], w))
    return (1 - chosen) * recent + chosen * candidate, chosen, trial


def paired_interval(day, differences):
    grouped = pd.DataFrame({"value": differences, "month": pd.to_datetime(day).dt.to_period("M")})
    data = grouped.groupby("month")["value"].agg(["sum", "size"]).to_numpy()
    sampled = data[np.random.default_rng(6306).integers(len(data), size=(5000, len(data)))].sum(axis=1)
    return np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975])


def summary(scores, keys, reference, losses):
    baseline = scores.loc[scores.model.eq(reference), ["day", *keys, *losses]]
    rows = []
    for group_keys, table in scores.groupby([*keys, "model"]):
        paired = table.merge(baseline, on=["day", *keys], suffixes=("", "_ref"), validate="one_to_one")
        record = dict(zip([*keys, "model"], group_keys, strict=True))
        record.update(days=len(paired), positive_days=int(paired["observed"].sum()))
        for metric in losses:
            delta = paired[metric] - paired[f"{metric}_ref"]
            low, high = paired_interval(paired.day, delta)
            record.update({metric: paired[metric].mean(), f"{metric}_delta": delta.mean(),
                           f"{metric}_lo": low, f"{metric}_hi": high})
        rows.append(record)
    return pd.DataFrame(rows)


def fixed_regions(predictions):
    archive = pd.read_csv(RISK / "results_exact/regional_forecasts.csv", parse_dates=["day"])
    correct = archive.region.eq("corrected") & archive.model.eq("corrected")
    fields = archive.loc[correct & archive.calibration.eq("raw_poisson"),
                         ["day", "budget", "observed", "conditional_mass", "risk"]].rename(columns={"risk": "old_risk"})
    operational = archive.loc[correct & archive.calibration.eq("online_gamma_operations"),
                              ["day", "budget", "risk"]].rename(columns={"risk": "gamma_risk"})
    fields = fields.merge(operational, on=["day", "budget"], validate="one_to_one")
    heldout = predictions[predictions["split"].isin(["evaluation", "extension"])]
    base = heldout.loc[heldout.model.eq("recent_rate"), ["day", "split", "rate", "model"]].merge(fields, on="day")
    assert base.groupby("split").size().to_dict() == {"evaluation": 766, "extension": 186}
    np.testing.assert_allclose(-np.expm1(-base.rate * base.conditional_mass), base.old_risk, atol=1e-12, rtol=0)
    models = [base.assign(prob=base.old_risk), base.assign(model="gamma_operations", prob=base.gamma_risk)]
    for model, p in heldout.loc[~heldout.model.eq("recent_rate")].groupby("model"):
        p = p[["day", "split", "rate", "prob_any"]].merge(fields, on="day", validate="one_to_many")
        # Given N, the existing common spatial field assigns its events independently.
        positive_count_thinning = -np.expm1(-p.rate * p.conditional_mass) / -np.expm1(-p.rate)
        models.append(p.assign(model=model, prob=p.prob_any * positive_count_thinning))
    scores = pd.concat(models, ignore_index=True)
    scores["brier"] = (scores.prob - scores.observed) ** 2
    scores["log_loss"] = binary_loss(scores.prob.to_numpy(), scores.observed.to_numpy().astype(int))
    return scores[["day", "split", "budget", "model", "observed", "conditional_mass", "prob", "brier", "log_loss"]]


def run(out, device):
    if sha(MODEL) != MODEL_SHA:
        raise ValueError("TabICL checkpoint differs from the pinned official weight")
    out.mkdir(parents=True, exist_ok=False)
    inputs, train, rate_data, counts, views = causal_design()
    days = rate_data.index
    recent = -np.expm1(-rate_data.mu.to_numpy())
    truth = (rate_data["count"] > 0).to_numpy().astype(int)
    target_count = rate_data["count"].to_numpy()
    calibration = rate_data["split"].eq("validation").to_numpy() & (days <= CALIBRATION_END)
    predictions = {"recent_rate": recent}
    locked = {}
    for view, cols in views.items():
        print(f"TabICL {view}: {len(train)} historical and {len(days)} query days", flush=True)
        candidates, audit = predict_tabicl(inputs.loc[train, cols], inputs.loc[days, cols], counts.loc[train].gt(0), device)
        for name, prediction in candidates.items():
            label = f"{name}_{view}"
            predictions[label] = prediction
            mixed, weight, trials = blend(recent, prediction, truth, calibration)
            predictions[f"{label}_blend"] = mixed
            locked[label] = {"weight": weight, "validation_logloss": trials}
        locked[f"{view}_inference"] = audit
    receipt = {"checkpoint_revision": MODEL_REVISION, "checkpoint_sha256": MODEL_SHA, "device": device,
               "torch": str(torch.__version__), "training_start": str(train.min().date()), "training_days": len(train),
               "training_positive_days": int(counts.loc[train].gt(0).sum()), "training_end": str(TRAIN_END.date()),
               "calibration_end": str(CALIBRATION_END.date()), "query_features": views, "selection": locked}
    (out / "protocol_and_selection.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    rate = rate_data["mu"].to_numpy()
    poisson_nll = rate - xlogy(target_count, rate) + gammaln(target_count + 1)
    # All alternative arms replace only the probability of a nonzero day.
    conditional_nll = np.where(truth, poisson_nll + np.log(recent), 0)
    scores = pd.concat([pd.DataFrame({"day": days, "split": rate_data.split.to_numpy(), "model": label,
                        "observed": truth, "event_count": target_count, "rate": rate, "prob_any": p,
                        "brier": (truth - p) ** 2, "log_loss": binary_loss(p, truth),
                        "count_nll": binary_loss(p, truth) + conditional_nll})
                        for label, p in predictions.items()], ignore_index=True)
    np.testing.assert_allclose(scores.loc[scores.model.eq("recent_rate"), "count_nll"], poisson_nll, atol=1e-12, rtol=0)
    report = summary(scores, ["split"], "recent_rate", ["brier", "log_loss", "count_nll"])
    regional = fixed_regions(scores)
    regional_report = summary(regional, ["split", "budget"], "recent_rate", ["brier", "log_loss"])
    scores.to_csv(out / "daily_scores.csv", index=False)
    report.to_csv(out / "daily_summary.csv", index=False)
    regional.to_csv(out / "regional_scores.csv", index=False)
    regional_report.to_csv(out / "regional_summary.csv", index=False)
    print(report.loc[~report.split.eq("validation"), ["split", "model", "days", "log_loss", "count_nll"]]
          .round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    with threadpool_limits(limits=4):
        run(args.out, args.device)
