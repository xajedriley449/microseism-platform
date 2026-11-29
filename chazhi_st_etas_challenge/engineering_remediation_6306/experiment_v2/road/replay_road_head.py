"""Fit and replay a simple roadway-day count/ranking head on the frozen 6306 catalog."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "road"))
import replay_road as old

sys.path.insert(0, str(old.WORKSPACE / "chazhi_st_event_process"))
from catalog import load_site

BASE = ["historical_rate", "reference", "corrected", "nearest_face"]
FEATURES = ["track_side", "log_ahead_segment", "side_log_ahead", "past_rate_7d",
            "lag1_9_near_low", "lag1_9_near_high", "lag10_28_near_low", "lag10_28_near_high"]
CANDIDATES = (
    ("static_count", "poisson", 3, 0.0),
    ("static_pair", "pair", 3, 0.0),
    ("local_count", "poisson", 8, 0.0),
    ("local_pair", "pair", 8, 0.0),
    ("local_count_aux", "poisson", 8, 0.08),
    ("local_pair_aux", "pair", 8, 0.08),
)


class Catalog:
    def __init__(self, roads):
        self.roads = roads
        self.site = load_site("6306")
        self.days = np.array([a.isoformat() for a in self.site.dates])
        self.ordinal = {day: i for i, day in enumerate(self.days)}
        self.x = self.site.xyz[:, 0]
        self.sid, self.s, self.d = old.original.project(roads, self.site.xyz[:, :2])
        self.positions = pd.read_csv(old.MINING).set_index("source_day")
        self.chronology = np.searchsorted(self.site.times, np.arange(len(self.days) + 1))

    def face(self, day, lag=2):
        lookup = self.positions.loc[self.days[self.ordinal[day] - lag]]
        return float(lookup.face_u_m) if lookup.chainage_status == "reported_valid" else np.nan

    def item(self, day, face, width):
        today = self.ordinal[day]
        side_start = old.original.start_arclength(self.roads, face)
        length, offset, segments = old.original.make_segments(self.roads, side_start)
        side = np.array([sid for sid, _, _ in segments])
        distance = np.array([i for _, i, _ in segments], dtype=float)
        current = slice(self.chronology[today], self.chronology[today + 1])
        index = old.original.membership(self.sid[current], self.s[current], self.d[current], self.x[current],
                                        face, side_start, length, offset, width)
        current_energy = self.site.energy_j[current]
        high = (index >= 0) & (current_energy >= 1e4)
        low = (index >= 0) & (current_energy >= 1e3) & (current_energy < 1e4)
        recent_face = self.face(day, 2)
        prior_face = self.face(day, 9)
        velocity = np.log1p(max(recent_face - prior_face, 0.0)) if np.isfinite(prior_face) else 0.0
        lanes = [side, np.log1p(distance), side * np.log1p(distance), np.repeat(velocity, len(segments))]
        centers = side_start[side] + (distance + 0.5) * 100.0
        for outer, inner in ((9, 0), (28, 9)):
            past = slice(self.chronology[max(today - outer, 0)], self.chronology[today - inner])
            assert (self.site.times[past] < today).all()
            ahead = centers[:, None] - self.s[past]
            close = np.exp(-0.5 * ((ahead / 70.0) ** 2 + (self.d[past] / 65.0) ** 2))
            close *= side[:, None] == self.sid[past]
            past_energy = self.site.energy_j[past]
            low_energy = (past_energy >= 1e3) & (past_energy < 1e4)
            lanes.extend([np.log1p(close[:, low_energy].sum(axis=1)),
                          np.log1p(close[:, past_energy >= 1e4].sum(axis=1))])
        return {"date": day, "x": np.column_stack(lanes),
                "high": np.bincount(index[high], minlength=len(segments)).astype(float),
                "low": np.bincount(index[low], minlength=len(segments)).astype(float),
                "observed_ids": self.site.event_ids[current][current_energy >= 1e4],
                "observed_segments": index[current_energy >= 1e4]}


def fit_count(x, y):
    matrix = np.column_stack([np.ones(len(x)), x])
    initial = np.zeros(matrix.shape[1])
    initial[0] = np.log(max(y.mean(), 1e-8))
    ridge = 0.15 * max(y.sum(), 1.0)

    def objective(theta):
        log_mu = matrix @ theta
        mu = np.exp(log_mu)
        value = np.sum(mu - y * log_mu) + 0.5 * ridge * (theta[1:] @ theta[1:])
        gradient = matrix.T @ (mu - y)
        gradient[1:] += ridge * theta[1:]
        return value, gradient

    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      bounds=[(-12.0, 2.0)] + [(-3.0, 3.0)] * x.shape[1])
    if not result.success:
        raise ValueError(result.message)
    return result.x[1:]


def fit_pair(xs, ys):
    contrast = []
    weights = []
    for x, y in zip(xs, ys, strict=True):
        positive = np.flatnonzero(y > 0)
        negative = np.flatnonzero(y == 0)
        if not len(positive) or not len(negative):
            continue
        contrast.append((x[positive, None] - x[None, negative]).reshape(-1, x.shape[1]))
        weights.append(np.repeat(y[positive] / len(negative), len(negative)))
    delta = np.concatenate(contrast)
    weight = np.concatenate(weights)
    ridge = 0.15 * weight.sum()

    def objective(theta):
        logits = delta @ theta
        loss = weight @ np.logaddexp(0.0, -logits) + 0.5 * ridge * (theta @ theta)
        gradient = -delta.T @ (weight * expit(-logits)) + ridge * theta
        return loss, gradient

    result = minimize(objective, np.zeros(delta.shape[1]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise ValueError(result.message)
    return result.x


def train(catalogue):
    cohort = pd.read_csv(old.COHORT)
    train_dates = cohort.loc[cohort.split.eq("train") & cohort.eligible.eq(1) & cohort.d2_face_observed.eq(1)]
    rows = [catalogue.item(day, catalogue.face(day), old.MAIN_WIDTH) for day in train_dates.date]
    expected = (421, 412, 43)
    counts = (len(rows), sum(len(row["observed_ids"]) for row in rows), int(sum(row["high"].sum() for row in rows)))
    if counts != expected:
        raise ValueError(f"Training observations differ: {counts}")
    matrix = np.concatenate([row["x"] for row in rows])
    mean = matrix.mean(axis=0)
    scale = np.maximum(matrix.std(axis=0), 1e-5)
    out = {}
    for name, loss, used, aux in CANDIDATES:
        xs = [((row["x"] - mean) / scale)[:, :used].clip(-4, 4) for row in rows]
        ys = [row["high"] + aux * row["low"] for row in rows]
        coef = fit_count(np.concatenate(xs), np.concatenate(ys)) if loss == "poisson" else fit_pair(xs, ys)
        out[name] = {"coef": coef.tolist(), "n": used}
    return {"means": mean.tolist(), "scale": scale.tolist(), "models": out,
            "train_days": counts[0], "train_event_n": counts[1], "train_hard_label_n": counts[2],
            "train_aux_label_n": int(sum(row["low"].sum() for row in rows)), "train_segments": len(matrix)}


def build_forecasts(catalogue, data, events, width, spec, face_shift=0.0):
    data = {**data, "face_x": data["face_x"] + face_shift}
    original_rate, _ = old.train_rates(catalogue.roads, old.catalog())
    baseline = old.road_fields(catalogue.roads, data, events, width, original_rate)
    for ref, face in zip(baseline, data["face_x"], strict=True):
        new = catalogue.item(ref["date"], face, width)
        order = pd.Index(new["observed_ids"]).get_indexer(ref["event_ids"])
        if len(order) != len(new["observed_ids"]) or not np.array_equal(new["observed_segments"][order], ref["measured"]):
            raise ValueError(f"Exact and road labels are different on {ref['date']}")
        x = ((new["x"] - spec["means"]) / spec["scale"]).clip(-4, 4)
        for model, setting in spec["models"].items():
            value = x[:, :setting["n"]] @ setting["coef"]
            ref["orders"][model] = np.argsort(-value, kind="stable")
    return baseline


def archive(mode):
    if mode == "validation":
        data = dict(np.load(old.SHARED / "validation_marginals.npz"))
        ids = pd.read_csv(old.SHARED / "validation_events.csv")[["date", "event_id"]]
        events = ids.merge(old.catalog().drop(columns="date"), on="event_id", validate="one_to_one")
    else:
        data = dict(np.load(old.original.MARGINALS))
        events = old.original.event_frame()
    return data, events


def evaluate(catalogue, lock):
    data, events = archive("evaluation")
    names = list(dict.fromkeys([*BASE, lock["selected"], lock["best_head"]]))
    sections, saved, experimental = [], [], []
    for width, shift in ((50, 0), (25, 0), (100, 0), (50, -10), (50, 10)):
        rows = build_forecasts(catalogue, data, events, width, lock, shift)
        tables = {(name, n): old.score(rows, name, n) for name in names for n in (1, 2, 3, 4)}
        results = []
        for (name, n), (daily, individual) in tables.items():
            saved.append(individual.assign(width_m=width, face_shift_m=shift, method=name, budget_m=100*n))
            summary = {**old.stats(daily), "method": name, "budget_m": 100*n}
            if name in (lock["selected"], lock["best_head"]):
                summary["paired"] = {}
                for compare in BASE:
                    base_daily, base_events = tables[(compare, n)]
                    summary["paired"][compare] = old.paired(base_daily, daily, base_events, individual)
            results.append(summary)
        sections.append({"half_width_m": width, "face_shift_m": shift, "results": results})
        if width == 50 and shift == 0:
            for name in lock["models"]:
                view = [old.stats(old.score(rows, name, n)[0]) for n in (1, 2, 3, 4)]
                experimental.append({"method": name, "hits": [part["hits"] for part in view],
                                     "first_cost_m": view[-1]["first_cost_m_mean"]})
    pd.concat(saved).to_csv(HERE / "event_results.csv", index=False)
    return {"settings": {"geometry": "previously archived candidate roads", "events": 137, "dates": 254},
            "selected": lock["selected"], "best_head": lock["best_head"], "scenarios": sections,
            "all_trial_heads_on_archived_evaluation_after_lock": experimental}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "evaluate"))
    args = parser.parse_args()
    roads, _, _ = old.original.read_road_edges()
    source = Catalog(roads)
    if args.stage == "fit":
        lock = train(source)
        data, events = archive("validation")
        rows = build_forecasts(source, data, events, 50, lock)
        ranking = {}
        for name in [*BASE, *lock["models"]]:
            view = [old.stats(old.score(rows, name, n)[0]) for n in (1, 2, 3, 4)]
            ranking[name] = {"hits": [part["hits"] for part in view],
                             "first_cost_m": view[-1]["first_cost_m_mean"], "eligible": view[-1]["eligible"]}
        selected = lambda contenders: min(contenders, key=lambda name: ranking[name]["first_cost_m"])
        cutoff = ranking["historical_rate"]["hits"][-1]
        alternatives = [name for name in lock["models"] if ranking[name]["hits"][-1] >= cutoff]
        lock.update(validation=ranking, selected=selected([*BASE, *alternatives]),
                    best_head=selected(alternatives or list(lock["models"])), min_400m_hits=cutoff)
        old.write_json(HERE / "model_lock.json", lock)
        print(json.dumps({k: lock[k] for k in ("selected", "best_head", "validation")}, indent=2))
    else:
        lock = json.loads((HERE / "model_lock.json").read_text(encoding="utf-8"))
        outcome = evaluate(source, lock)
        old.write_json(HERE / "results.json", outcome)
        for item in outcome["scenarios"]:
            print(item["half_width_m"], item["face_shift_m"])
            for name in dict.fromkeys(result["method"] for result in item["results"]):
                rows = [result for result in item["results"] if result["method"] == name]
                print(name, [row["hits"] for row in rows], "/", rows[0]["eligible"], rows[0]["first_cost_m_mean"])


if __name__ == "__main__":
    main()
