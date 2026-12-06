"""Compare chronological donor priors before and after a receiver has its own history."""

import argparse
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "dongtan_multilevel_coupling_20261205/donor"))
from run_donor import (CAD_REGISTRATION, DOMAIN, MINING_ORDER, THRESHOLDS, _paired_14day_interval,
                       _read, _sha, _top_hits, _write, eligible_events, event_cells, feature_only,
                       fit_engineering, group_context, historical_frames, load_data, load_outlines,
                       make_geometry, monthly_fronts, predict_engineering_log_mass, training_input,
                       _scope)


CUTS = np.array([-300, -160, -80, -40, 0, 40, 80, 160, 300])
WEIGHTS = (0.0, 0.25, 0.5, 1.0)
ARMS = ("static_donor", "front_distance", "both")


class Replay:
    def __init__(self):
        cfg = _read(DOMAIN)
        polygons = load_outlines()
        self.geometry = {face: make_geometry(face, polygons, cfg) for face in MINING_ORDER}
        self.cases, archive = historical_frames(self.geometry, polygons, _read(CAD_REGISTRATION))
        self.monthly = monthly_fronts(polygons)
        assert len(archive) == 9647 and len(self.monthly) == 42
        self.daily = None

    def load_receiver(self):
        data = load_data()
        self.daily, labels = _scope(data)
        self.cases["6306"] = data.events.rename(columns={"local_x_m": "u_m", "local_y_m": "v_m"}).assign(in_map=True)
        assert len(labels) == 54
        return data.audit["sources"]

    @lru_cache(maxsize=32)
    def context(self, face, threshold):
        g = self.geometry[face]
        target = eligible_events(self.cases[face], threshold)
        xc = (g["edges"][0][:-1] + g["edges"][0][1:]) / 2
        rows = {}
        for subset, front, asof, advance in group_context(
            face, g, target, "lagged_front", self.monthly, self.daily
        ):
            bins = np.tile(np.searchsorted(CUTS, advance - xc), g["shape"][0])
            log_mass = g["log_base"] + np.log(front)
            log_mass -= logsumexp(log_mass)
            for row in subset.itertuples():
                if asof != "design_cut":
                    assert pd.Timestamp(asof) <= row.day - pd.Timedelta(days=2)
                rows[row.event_id] = (bins, log_mass, asof, advance)
        return target.loc[target["event_id"].isin(rows)].copy(), rows

    @lru_cache(maxsize=16)
    def fit(self, donors, threshold):
        static = fit_engineering([
            training_input(face, self.geometry, eligible_events(self.cases[face], threshold))
            for face in donors
        ], "ridge_loglinear")
        groups = []
        for site in donors:
            target, maps = self.context(site, threshold)
            cells = event_cells(target, self.geometry[site])
            masses, active = [], []
            for event, cell in zip(target["event_id"], cells):
                bins, field, _, _ = maps[event]
                masses.append(np.bincount(bins, weights=np.exp(field), minlength=len(CUTS) + 1))
                active.append(bins[cell])
            weights = np.full(len(cells), 1 / (len(donors) * len(cells)))
            groups.append((np.stack(masses), np.array(active), weights))
        masses, active, weights = [np.concatenate(part) for part in zip(*groups)]
        curvature = np.diff(np.eye(masses.shape[1]), n=2, axis=0)
        with np.errstate(divide="ignore"):
            log_masses = np.log(masses)

        def loss(beta):
            adjusted = log_masses + beta
            regularizer = 0.03 * np.eye(len(beta)) + 0.08 * curvature.T @ curvature
            value = weights @ (logsumexp(adjusted, axis=1) - beta[active]) + 0.5 * beta @ regularizer @ beta
            gradient = softmax(adjusted, axis=1).T @ weights - np.bincount(active, weights, len(beta))
            return value, gradient + regularizer @ beta

        fit = minimize(loss, np.zeros(masses.shape[1]), jac=True, method="L-BFGS-B")
        assert fit.success and np.isfinite(fit.x).all(), fit.message
        return static, fit.x

    def history(self, day, geometry, history_days, history_cells):
        age = (np.datetime64(day, "D") - history_days).astype("timedelta64[D]").astype(int)
        used = (age >= 2) & (age <= 90)
        n = int(used.sum())
        if not n:
            return n, None
        assert (history_days[used] <= np.datetime64(day, "D") - np.timedelta64(2, "D")).all()
        total = np.prod(geometry["shape"])
        counts = np.bincount(history_cells[used], np.exp(-(age[used] - 2) / 30), total).reshape(geometry["shape"])
        step = [np.median(np.diff(e)) for e in geometry["edges"][::-1]]
        kernel = gaussian_filter(counts, [60 / spacing for spacing in step], mode="constant").ravel()
        return n, kernel / kernel.sum()

    def predictions(self, face, donors, threshold, weights, full_scores):
        g = self.geometry[face]
        target, context = self.context(face, threshold)
        young = eligible_events(self.cases[face], "cd")
        history_days = young["day"].to_numpy(dtype="datetime64[D]")
        history_cells = event_cells(young, g)
        direct, distance = self.fit(donors, threshold)
        static = predict_engineering_log_mass(feature_only(g), direct) - g["log_base"]
        rows = []
        for day, events in target.groupby("day", sort=True):
            bins, log_mass, asof, front = context[events["event_id"].iloc[0]]
            cells = event_cells(events, g)
            n, kernel = self.history(day, g, history_days, history_cells)
            local_weight = 0.65 * n / (n + 5)
            actual = np.exp(log_mass)
            date_history = young.loc[young["day"].le(day - pd.Timedelta(days=2)), "day"]
            record = events[["event_id", "day", "energy_j"]].assign(
                face=face, donors=",".join(donors), threshold=threshold,
                front_asof=asof, front_u_m=front, recent_cd=n, prior_cd=len(date_history)
            )
            fields = {"static_donor": static, "front_distance": distance[bins], "both": static + distance[bins]}
            pairs = [("geometry_front", 0, actual)]
            for arm in ARMS:
                for scale in weights[arm]:
                    if full_scores or scale > 0:
                        mass = actual if scale == 0 else softmax(log_mass + scale * fields[arm])
                        pairs.append((arm, scale, mass))
            for arm, scale, mass in pairs:
                np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-12, rtol=0)
                local = mass if kernel is None else (1 - local_weight) * mass + local_weight * kernel
                extra = {} if not full_scores else {
                    "no_local_hit20": _top_hits(mass, cells, 0.20), "local_hit20": _top_hits(local, cells, 0.20),
                    "no_local_hit05": _top_hits(mass, cells, 0.05), "local_hit05": _top_hits(local, cells, 0.05),
                }
                rows.append(record.assign(arm=arm, weight=scale, no_local_nll=-np.log(mass[cells]),
                                          local_nll=-np.log(local[cells]), **extra))
        return pd.concat(rows, ignore_index=True)


def pick(folds):
    columns = ["threshold", "arm", "weight"]
    means = folds.groupby(["face", *columns], as_index=False)[["local_nll", "no_local_nll"]].mean()
    pooled = means.groupby(columns, as_index=False)[["local_nll", "no_local_nll"]].mean()
    selected = {}
    for threshold, target in pooled.groupby("threshold"):
        baseline = target.loc[target["arm"].eq("geometry_front")].iloc[0]
        for arm, part in target.loc[target["arm"].isin(ARMS)].groupby("arm"):
            for mode in ("local", "no_local"):
                metric = f"{mode}_nll"
                best = part.sort_values([metric, "weight"]).iloc[0]
                selected[(threshold, arm, mode)] = float(best["weight"]) if best[metric] < baseline[metric] else 0.0
    return selected, means


def summarize(scores, daily):
    groups = [scores.assign(scope="all"), scores.assign(scope=np.where(scores["prior_cd"].le(5), "prior_cd_0_5", "prior_cd_gt5"))]
    current = scores.loc[scores["face"].eq("6306")]
    groups.append(current.loc[current["day"].isin(daily.index[daily["in_primary_scope"]])].assign(scope="initial_le400"))
    groups.append(current.loc[current["day"].ge("2023-01-01")].assign(scope="2023_2024"))
    rows = []
    keys = ["face", "threshold", "mode", "scope", "arm"]
    for identifiers, group in pd.concat(groups, ignore_index=True).groupby(keys):
        group = group.reset_index(drop=True)
        delta = group["candidate_nll"] - group["reference_nll"]
        interval = _paired_14day_interval(group, group["day"].min(), delta)
        rows.append(dict(zip(keys, identifiers), events=len(group), weight=group["weight"].iloc[0],
                         reference_nll=group["reference_nll"].mean(), candidate_nll=group["candidate_nll"].mean(),
                         delta=delta.mean(), ci_low=interval[0] if interval else np.nan,
                         ci_high=interval[1] if interval else np.nan, reference_hit20=group["reference_hit20"].sum(),
                         candidate_hit20=group["candidate_hit20"].sum(), reference_hit05=group["reference_hit05"].sum(),
                         candidate_hit05=group["candidate_hit05"].sum()))
    return pd.DataFrame(rows).sort_values(keys)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    replay = Replay()
    folds, choices, scores = [], [], []
    for i, face in enumerate(MINING_ORDER[1:], start=1):
        donors = MINING_ORDER[:i]
        if folds:
            config, tuning = pick(pd.concat(folds, ignore_index=True))
            tuning.assign(target_face=face).to_csv(output / f"selection_{face}.csv", index=False)
        else:
            config = {(t, a, m): 0.5 for t in THRESHOLDS for a in ARMS for m in ("local", "no_local")}
        choices.append({"target":face, "donors":donors, "rule":"earlier folds" if folds else "fixed diagnostic 0.5",
                        "weights":{"/".join(k):v for k,v in config.items()}})
        _write(output / "frozen_choices.json", choices)
        if face == "6306":
            source_hashes = replay.load_receiver()
        assert all(replay.cases[donor]["day"].max() < replay.cases[face]["day"].min() for donor in donors)
        for threshold in THRESHOLDS:
            active = {a: sorted({config[(threshold, a, m)] for m in ("local", "no_local")}) for a in ARMS}
            result = replay.predictions(face, donors, threshold, active, full_scores=True)
            base = result.loc[result["arm"].eq("geometry_front")].set_index("event_id", drop=True)
            for mode in ("local", "no_local"):
                for arm in ARMS:
                    scale = config[(threshold, arm, mode)]
                    arm_rows = result.loc[result["arm"].eq(arm) & result["weight"].eq(scale)].set_index("event_id", drop=True)
                    assert base.index.equals(arm_rows.index)
                    for key in ("nll", "hit05", "hit20"):
                        arm_rows = arm_rows.assign(**{f"candidate_{key}": arm_rows[f"{mode}_{key}"],
                                                      f"reference_{key}":base[f"{mode}_{key}"]})
                    scores.append(arm_rows.reset_index().assign(mode=mode))
            if face != "6306":
                folds.append(replay.predictions(face, donors, threshold, dict.fromkeys(ARMS, WEIGHTS), full_scores=False))
    scored = pd.concat(scores, ignore_index=True)
    assert not scored.duplicated(["face", "threshold", "mode", "arm", "event_id"]).any()
    assert np.array_equal(scored.loc[scored["weight"].eq(0), "candidate_nll"],
                          scored.loc[scored["weight"].eq(0), "reference_nll"])
    scored.to_csv(output / "event_scores.csv", index=False, encoding="utf-8-sig")
    table = summarize(scored, replay.daily)
    table.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    _write(output / "protocol.json", {"cutoff_days":2, "conditional":"location of a recorded threshold event",
           "static":"regularized equal-face static log ratio", "dynamic":"equal-face likelihood on distance bands with known-front geometry offset, ridge and curvature penalties",
           "signed_distance_cut_m":CUTS.tolist(), "local":"last 90 D−2 available days, >=10 kJ, 60 m KDE, 30 d decay and common 0.65*n/(n+5) blend",
           "selection":"each target only uses earlier worked-out faces. 6305 uses a predeclared diagnostic weight because no earlier validation face exists. No 6306 outcome available before freeze. Cases without documented 6306 front removed equally.",
           "historical_fronts":"last ended CAD month; publication dates unconfirmed; design cut before first completed month",
           "units":"NLL of mass on matched 5 m XY cells", "6306_source":source_hashes, "runner_sha256":_sha(Path(__file__))})
    _write(output / "verified_outputs.json", {file.name:_sha(file) for file in output.iterdir() if file.is_file()})
    print(table.query("face == '6306' and scope == '2023_2024'").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
