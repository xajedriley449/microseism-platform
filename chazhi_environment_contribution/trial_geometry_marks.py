"""Paired catalogue mark experiments conditional on a supplied event location."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import DBSCAN
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from fields import ENERGY_REFERENCE_J
from geometry_features import geometry_features
from run_mixed_strengths import THRESHOLDS
from site_data import HERE, load_site
from spatial_attribution import intervals


OUTPUT = HERE / "results_geometry_review" / "marks"
HISTORY_DAYS = 9
BASE_NAMES = (
    "x_norm", "y_norm", "z_norm", "recent_local_density", "broad_local_density",
    "local_high_fraction", "local_mean_log_energy",
    "recent_event_count", "recent_high_fraction", "recent_mean_log_energy",
    "front_lag", "front_proximity", "front_signed_distance",
)
GEOMETRY_NAMES = ("legacy_track", "surface", "forecast_segment")
ARMS = {
    "base": (),
    "base_legacy_track": ("legacy_track",),
    "base_surface": ("surface",),
    "base_legacy_both": ("legacy_track", "surface"),
    "base_segment": ("forecast_segment",),
    "base_segment_surface": ("forecast_segment", "surface"),
}
SETTINGS = {
    "logistic": (0.05, 0.4, 2.5),
    "hist_gradient_boosting": (7, 15, 25),
}


def directional_proximity(points, ages, query, bandwidth=60.0):
    """Use the existing acceptance rules, retaining a short line from the forecast centre."""
    result = np.zeros(len(query))
    if len(points) < 6:
        return result
    scaled = np.column_stack(((points - points[0]) / (0.8 * bandwidth), ages / 10.0))
    labels = DBSCAN(eps=1.0, min_samples=5, n_jobs=1).fit_predict(scaled)
    for label in np.unique(labels[labels >= 0]):
        member = labels == label
        dates = np.unique(ages[member])
        if len(dates) < 3 or member.sum() < 6:
            continue
        centres = np.array([np.median(points[member & (ages == d)], axis=0) for d in dates])
        centre = np.median(centres, axis=0)
        error = float(np.median(np.linalg.norm(centres - centre, axis=1)))
        offsets = np.zeros(3)
        earlier, later = np.triu_indices(len(dates), 1)
        rate = np.median((centres[later] - centres[earlier]) / (dates[later] - dates[earlier])[:, None], axis=0)
        intercept = np.median(centres - dates[:, None] * rate, axis=0)
        motion_error = float(np.median(np.linalg.norm(centres - (intercept + dates[:, None] * rate), axis=1)))
        speed = float(np.linalg.norm(rate))
        moving = (speed * (dates[-1] - dates[0]) >= 0.15 * bandwidth
                  and speed <= 0.25 * bandwidth and motion_error <= 0.75 * error)
        if moving:
            centre = intercept + max(0.0, dates[0] - 5.0) * rate
            offsets = 2.0 * rate
            error = motion_error
        delta = query - centre
        length_squared = float(offsets @ offsets)
        if length_squared:
            part = np.clip((delta @ offsets) / length_squared, 0, 1)
            delta = delta - part[:, None] * offsets
        d2 = np.sum(delta ** 2, axis=1) / (0.45 * bandwidth) ** 2
        strength = (min(1.0, len(dates) / 6.0) * min(1.0, member.sum() / 20.0)
                    * np.exp(-dates[0] / 30.0) / (1.0 + error / bandwidth))
        result = np.maximum(result, np.where(d2 <= 9.0, strength * np.exp(-0.5 * d2), 0.0))
    return result


class MarkFields:
    def __init__(self, site):
        self.site = site
        self.points = site.events[["x", "y", "z"]].to_numpy(dtype=float)
        self.days = site.events.day.to_numpy()
        self.time = site.events.time.to_numpy()
        self.energy = site.events.energy_j.to_numpy()
        self.high = self.energy >= site.threshold_j
        self.mark_energy = np.log1p(np.maximum(0, self.energy) / ENERGY_REFERENCE_J)
        self.bounds = np.asarray(site.bounds)
        fronts = site.mining.dropna(subset=["cumulative", "track_x", "track_y", "transport_x", "transport_y"]).sort_values("day")
        self.front_days = fronts.day.to_numpy()
        self.ends = fronts[["track_x", "track_y", "transport_x", "transport_y"]].to_numpy().reshape(-1, 2, 2)

    def front_features(self, day, points):
        index = int(np.searchsorted(self.front_days, day - 2, side="right") - 1)
        limit = 55 if self.site.name == "7303" else 7
        if index < 0 or day - self.front_days[index] > limit:
            return np.column_stack([np.ones(len(points)), np.zeros((len(points), 2))])
        assert self.front_days[index] <= day - 2
        a, b = self.ends[index]
        delta = b - a
        norm = float(np.linalg.norm(delta))
        if not norm:
            return np.column_stack([np.ones(len(points)), np.zeros((len(points), 2))])
        relative = points[:, :2] - a
        part = np.clip((relative @ delta) / norm ** 2, 0, 1)
        distance = np.linalg.norm(relative - part[:, None] * delta, axis=1)
        normal = np.array([-delta[1], delta[0]]) / norm
        if normal[0] < 0:
            normal *= -1
        if self.site.name == "7303":
            normal *= -1
        signed = relative @ normal
        return np.column_stack([np.full(len(points), (day - self.front_days[index]) / 56.0),
                                np.exp(-distance / 85.), np.arcsinh(signed / 85.)])

    def issue(self, day):
        begin, cut, end = np.searchsorted(self.time, [day - HISTORY_DAYS, day, day + 1])
        if cut == end:
            return None
        prior, target = slice(begin, cut), slice(cut, end)
        hist = self.points[prior]
        query = self.points[target]
        ages = day - self.days[prior]
        assert (ages >= 1).all() and (ages <= HISTORY_DAYS).all()
        assert (self.days[target] == day).all()
        event_weight = np.exp(-(day - self.time[prior]) / self.site.tau)
        hist_energy, hist_high = self.mark_energy[prior], self.high[prior]
        prior_high = (hist_high.sum() + 0.5) / (len(hist) + 1.0)
        prior_mean = hist_energy.mean() if len(hist) else 0.0

        def local_weights(scales):
            return np.exp(-.5 * cdist(query / scales, hist / scales, metric="sqeuclidean")) * event_weight

        recent = local_weights(np.array([40., 40., 5.]))
        broad = local_weights(np.array([80., 80., 20.]))
        broad_n = broad.sum(axis=1)
        low_count = 0.25
        local_high = (broad @ hist_high + low_count * prior_high) / (broad_n + low_count)
        local_log_energy = (broad @ hist_energy + low_count * prior_mean) / (broad_n + low_count)
        normalized = (query - self.bounds[:, 0]) / np.ptp(self.bounds, axis=1)
        daily = np.tile([np.log1p(len(hist)), prior_high, prior_mean], (len(query), 1))
        geo = geometry_features(hist, ages, query, trajectory_days=HISTORY_DAYS, surface_days=HISTORY_DAYS)
        segment = directional_proximity(hist, ages, query)
        features = np.column_stack([normalized, np.log1p(recent.sum(axis=1)), np.log1p(broad_n),
                                    local_high, local_log_energy, daily, self.front_features(day, query),
                                    geo["trajectory"], geo["surface"], segment])
        return features, self.high[target], self.energy[target], self.time[target]


def extract(site):
    field = MarkFields(site)
    frames = []
    for row in site.days.sort_values("day").itertuples(index=False):
        response = field.issue(row.day)
        if response is None:
            assert row.n_cd == 0
            continue
        features, labels, energy, times = response
        assert row.n_cd == labels.sum()
        frames.append(pd.DataFrame(features, columns=BASE_NAMES + GEOMETRY_NAMES).assign(
            date=row.date, day=row.day, split=row.split, positive=labels.astype(int), energy_j=energy,
            time_ordinal=times, event_on_day=np.arange(1, len(labels) + 1)))
    return pd.concat(frames, ignore_index=True)


def factory(family, setting):
    if family == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=setting, max_iter=500))
    # A small nonlinear learner permits the history/geometry effects to depend on location.
    return HistGradientBoostingClassifier(learning_rate=0.08, max_iter=120, max_leaf_nodes=setting,
                                          min_samples_leaf=30, l2_regularization=0.5,
                                          early_stopping=False, random_state=27)


def candidate_models(phase, columns, families):
    train, valid = (phase[name] for name in ("train", "validation"))
    for family in families:
        for setting in SETTINGS[family]:
            model = factory(family, setting).fit(train[list(columns)], train.positive)
            val_prob = model.predict_proba(valid[list(columns)])[:, 1]
            validation_loss = log_loss(valid.positive, val_prob, labels=[0, 1])
            yield validation_loss, family, setting, model


def event_losses(actual, probability):
    p = np.clip(probability, 1e-12, 1.0 - 1e-12)
    return -(actual * np.log(p) + (1 - actual) * np.log1p(-p))


def score_arms(site, rows):
    phase = {name: rows.loc[rows.split.eq(name)] for name in ("train", "validation", "evaluation")}
    test = phase["evaluation"]
    assert phase["train"].day.max() < phase["validation"].day.min()
    assert phase["validation"].day.max() < test.day.min()
    eval_keys = ["date", "day", "event_on_day", "time_ordinal", "energy_j", "positive"]
    events = test[eval_keys].assign(site=site.name, threshold_j=site.threshold_j)
    y = test.positive.to_numpy()
    summaries = []
    baseline_loss = None
    baseline_brier = None
    family = None
    for arm, new in ARMS.items():
        columns = BASE_NAMES + new
        choices = candidate_models(phase, columns, SETTINGS if family is None else (family,))
        validation_loss, family, setting, model = min(choices, key=lambda c: (round(c[0], 10), c[1], c[2]))
        p = model.predict_proba(test[list(columns)])[:, 1]
        loss = event_losses(y, p)
        brier = (p - y) ** 2
        if baseline_loss is None:
            baseline_loss = loss
            baseline_brier = brier
        gain = baseline_loss - loss
        brier_gain = baseline_brier - brier
        low, high = intervals(np.column_stack([gain, brier_gain]), test.day.to_numpy())
        summaries.append(dict(site=site.name, threshold_j=site.threshold_j, arm=arm, family=family,
                              selected_setting=setting, validation_log_loss=validation_loss,
                              train_events=len(phase["train"]), train_high=phase["train"].positive.sum(),
                              validation_events=len(phase["validation"]), validation_high=phase["validation"].positive.sum(),
                              test_days=test.day.nunique(), test_events=len(test), test_high=y.sum(),
                              test_log_loss=loss.mean(), test_brier=brier.mean(), test_ap=average_precision_score(y, p),
                              test_roc_auc=roc_auc_score(y, p), log_loss_gain=gain.mean(),
                              log_loss_gain_low=low[0], log_loss_gain_high=high[0],
                              brier_gain=brier_gain.mean(), brier_gain_low=low[1], brier_gain_high=high[1]))
        events[f"p_{arm}"] = p
        events[f"loss_{arm}"] = loss
    return pd.DataFrame(summaries), events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", choices=THRESHOLDS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    sites = options.only or list(THRESHOLDS)
    tables = []
    with threadpool_limits(limits=1):
        for name in sites:
            site = load_site(name, THRESHOLDS[name], zhaolou_local=True)
            summary, events = score_arms(site, extract(site))
            summary.to_csv(options.output / f"{name}_summary.csv", index=False, encoding="utf-8-sig")
            events.to_csv(options.output / f"{name}_heldout_events.csv", index=False, encoding="utf-8-sig")
            tables.append(summary)
            print(summary[["site", "arm", "family", "test_events", "test_high", "log_loss_gain",
                           "log_loss_gain_low", "log_loss_gain_high"]].round(5).to_string(index=False), flush=True)
    pd.concat(tables, ignore_index=True).to_csv(options.output / "summary.csv", index=False, encoding="utf-8-sig")
    metadata = {"target": "P(E >= site cutoff | candidate event occurred at known XYZ, D 00:00 history)",
                "threshold_j": {name: THRESHOLDS[name] for name in sites},
                "forecast_input_days": "D-9 through D-1; working-face lags at least two days",
                "evaluation": "paired eligible in-domain observed catalogue events, including below-cutoff events",
                "pair_interval": "14-day event-weighted percentile block bootstrap",
                "model_selection": "earlier validation log loss; lock baseline model family across site arms",
                "baseline": BASE_NAMES, "additions": ARMS,
                "segment": "same trajectory fit and motion criteria; retain two days of projected orientation if accepted"}
    (options.output / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
