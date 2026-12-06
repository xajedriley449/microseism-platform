"""Test whether validation-fitted allocation improves coherent three-view calibration."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "dongtan_deep_experiments_20261205/cross_view"
sys.path.insert(0, str(PREVIOUS))
from paired_effects import compare  # noqa: E402
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, memory, projections  # noqa: E402


PLANES = ("XY", "XZ", "YZ")
ARMS = ("baseline", "equal_rate_gate", "fixed_stability", "learned_static", "learned_adaptive")
PENALTY = 0.02
BOUNDS = (-2.0, 2.0)


@dataclass
class Day:
    date: pd.Timestamp
    split: str
    coords: tuple
    events: list
    raw: np.ndarray
    residuals: tuple
    disagreement: np.ndarray
    gate: float
    n_recent: int
    n_older: int

    def base(self):
        p = np.maximum(self.raw.astype(np.float64), FLOOR)
        return p / p.sum()


def jensen_shannon(p, q):
    center = (p + q) / 2
    return float((np.sum(p * np.log(p / center)) + np.sum(q * np.log(q / center))) / 2)


def disjoint_disagreement(events, date, edges, volume, rates):
    age = (date - events["day"]).dt.days
    latest = events.loc[age.between(2, 14)]
    older = events.loc[age.between(15, 60)]
    energy = (10_000, np.inf)
    recent, n_recent = memory(latest, date, edges, volume, rates, energy)
    background, n_older = memory(older, date, edges, volume, rates, energy)
    if min(n_recent, n_older) < 3:
        return np.zeros(3), n_recent, n_older
    disagreement = np.array([jensen_shannon(recent.sum(axis=a), background.sum(axis=a)) for a in range(3)])
    return np.clip((disagreement - disagreement.mean()) / 0.1, -2.5, 2.5), n_recent, n_older


def prepare(case, raw, edges, volume, rates, events):
    date = pd.Timestamp(case["date"])
    q = np.maximum(raw.astype(np.float64), FLOOR)
    q /= q.sum()
    history, n_high = memory(events, date, edges, volume, rates, (10_000, np.inf))
    changes, n_recent, n_older = disjoint_disagreement(events, date, edges, volume, rates)
    coords = tuple(np.asarray([event["cell"] for event in case["events"]], dtype=int).T)
    rate = rates.at[date, "mu"]
    return Day(date, case["split"], coords, case["events"], raw, marginal_residual(q, history), changes,
               float(rate / (rate + 0.35)) if n_high else 0.0, n_recent, n_older)


def plane_logits(theta, day):
    return np.array([theta[0], theta[1], 0.0]) + theta[2] * day.disagreement


def tilted(day, theta, q):
    weights = softmax(plane_logits(theta, day))
    if not day.gate:
        return q, q.sum(), weights
    a, b, c = day.residuals
    field = weights[0] * a + weights[1] * b + weights[2] * c
    updated = q * np.exp(day.gate * field)
    z = updated.sum()
    return updated / z, z, weights


def residual_at_events(day):
    z, y, x = day.coords
    a, b, c = day.residuals
    return np.asarray((a[0, y, x], b[z, 0, x], c[z, y, 0]))


def fit(days, allow_reliability, penalty=PENALTY):
    packed = [(day, day.base(), residual_at_events(day)) for day in days if day.gate]
    n_events = sum(len(day.events) for day in days)
    if not packed:
        return np.zeros(3), {"iterations": 0, "informative_days": 0, "gradient_max": 0.0}

    def objective(parameters):
        t = np.r_[parameters, 0.0] if not allow_reliability else parameters
        value, grad = 0.0, np.zeros(len(t))
        for day, q, observed in packed:
            probability, z, weights = tilted(day, t, q)
            a, b, c = day.residuals
            expected = np.array([np.sum(probability.sum(axis=0) * a[0]),
                                 np.sum(probability.sum(axis=1) * b[:, 0]),
                                 np.sum(probability.sum(axis=2) * c[:, :, 0])])
            derivative = day.gate * (len(day.events) * expected - observed.sum(axis=1))
            value += len(day.events) * np.log(z) - day.gate * np.sum(weights @ observed)
            logits_grad = weights * (derivative - derivative @ weights)
            grad += (logits_grad[0], logits_grad[1], logits_grad @ day.disagreement)
        ridge = t.copy()
        # Penalize deviation from equal weights symmetrically in all three views.
        centered = np.r_[ridge[:2], 0.0] - ridge[:2].sum() / 3.0
        grad[:2] = grad[:2] / n_events + 2 * penalty * centered[:2]
        grad[2] = grad[2] / n_events + 2 * penalty * ridge[2]
        value = value / n_events + penalty * (centered @ centered + ridge[2] ** 2)
        return value, grad if allow_reliability else grad[:2]

    count = 3 if allow_reliability else 2
    origin = np.zeros(count)
    analytic = objective(origin)[1]
    finite_diff = []
    for step in np.eye(count) * 1e-5:
        finite_diff.append((objective(origin + step)[0] - objective(origin - step)[0]) / 2e-5)
    np.testing.assert_allclose(analytic, finite_diff, rtol=2e-5, atol=1e-8)
    result = minimize(objective, origin, jac=True, method="L-BFGS-B", bounds=[BOUNDS] * count)
    assert result.success, result.message
    t = result.x if allow_reliability else np.r_[result.x, 0.0]
    return t, {"iterations": int(result.nit), "informative_days": len(packed),
               "gradient_max": float(np.max(np.abs(result.jac)))}


def score_day(day, settings, volume, edges):
    q = day.base()
    event = pd.DataFrame(day.events).assign(split=day.split, day=day.date)
    columns = ["position_zyx", "cell"]
    rows = []
    for arm, theta in settings.items():
        if arm == "baseline":
            probability, weights = q, np.zeros(3)
        else:
            probability, _, weights = tilted(day, theta, q)
            np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-14)
        np.testing.assert_allclose(probability.sum(), 1, rtol=0, atol=1e-12)
        scores = projections(probability, volume, day.coords, edges, hits=False)
        # An exact deterministic ranking for each observed voxel, without sorting the full volume.
        ranked = (probability / volume).ravel()
        flat = np.ravel_multi_index(day.coords, volume.shape)
        volume_flat = volume.ravel()
        before = np.array([volume_flat[ranked > ranked[index]].sum() +
                           volume_flat[:index][ranked[:index] == ranked[index]].sum() for index in flat])
        scores.update({f"hit{budget}": before + volume_flat[flat] <= volume_flat.sum() * budget / 100
                       for budget in (1, 5)})
        rows.append(event.drop(columns=columns).assign(arm=arm, gate=day.gate, n_recent=day.n_recent, n_older=day.n_older,
                    w_xy=weights[0], w_xz=weights[1], w_yz=weights[2], **scores))
    return pd.concat(rows, ignore_index=True)


def check_reference(scores):
    known = pd.read_csv(CACHE / "event_scores.csv").query("model == 'baseline' and group == 'C+D'").set_index("event_id")
    prev = pd.read_csv(PREVIOUS / "results/event_scores.csv").query("arm == 'all_views_rate_gated'").set_index("event_id")
    new = scores.query("arm == 'baseline'").set_index("event_id")
    np.testing.assert_allclose(new.loc[known.index, "xyz_nll"], known["xyz_density_nll"], rtol=0, atol=1e-7)
    recalibrated = scores.query("arm == 'equal_rate_gate'").set_index("event_id")
    np.testing.assert_allclose(recalibrated.loc[prev.index, "xyz_nll"], prev["xyz_nll"], rtol=0, atol=1e-7)
    for b in (1, 5):
        np.testing.assert_array_equal(new.loc[known.index, f"hit{b}"], known[f"hit_{b}pct"].astype(bool))
        np.testing.assert_array_equal(recalibrated.loc[prev.index, f"hit{b}"], prev[f"hit{b}"].astype(bool))
    return {"baseline_events": len(known), "previous_gate_events": len(prev), "all_view_scores_decompose": True,
            "reference_volume_hits_exact": True}


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    widths = [np.diff(axis) for axis in edges]
    volume = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None, :]
    cases = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    masses = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    events, rates = load()
    cases_by_split = {split: [(case, raw) for case, raw in zip(cases, masses, strict=True) if case["split"] == split]
                      for split in ("validation", "evaluation", "extension")}
    calibration = [prepare(case, raw, edges, volume, rates, events) for case, raw in cases_by_split["validation"]]
    assert sum(len(x.events) for x in calibration) == 36 and max(x.date for x in calibration).year == 2022
    static, static_audit = fit(calibration, allow_reliability=False)
    adaptive, adaptive_audit = fit(calibration, allow_reliability=True)
    settings = {"baseline":None, "equal_rate_gate":np.zeros(3), "fixed_stability":np.array([0.0, 0.0, -1.0]),
                "learned_static":static, "learned_adaptive":adaptive}
    config = {"penalty":PENALTY, "bounds":BOUNDS, "features":"centered JS divergence, 2–14d vs 15–60d, min 3 events each",
              "history_threshold_j":10_000, "allocation":{arm: theta.tolist() for arm, theta in settings.items() if theta is not None},
              "optimizers":{"static":static_audit, "adaptive":adaptive_audit}, "fit_days":len(calibration), "fit_events":36,
              "fit_start":str(calibration[0].date.date()), "fit_end":str(calibration[-1].date.date()),
              "calibration_quality":"one node in existing validation only; primary retrospective and time extension never optimized in this run",
              "code_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / "locked_projection_weights.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print("weights frozen before holdout scoring", json.dumps(config["allocation"]), flush=True)
    # Explicit future-perturbation check on the nontrivial adaptive feature.
    check_case = max(calibration, key=lambda item: min(item.n_recent, item.n_older))
    altered = events.loc[events["day"] <= check_case.date - pd.Timedelta(days=2)].copy()
    stricter, _, _ = disjoint_disagreement(altered, check_case.date, edges, volume, rates)
    np.testing.assert_array_equal(stricter, check_case.disagreement)
    results = [score_day(day, settings, volume, edges) for day in calibration]
    for split in ("evaluation", "extension"):
        for case, raw in cases_by_split[split]:
            results.append(score_day(prepare(case, raw, edges, volume, rates, events), settings, volume, edges))
        print(split, "complete", flush=True)
    sample = pd.concat(results, ignore_index=True)
    sample["has_two_history_windows"] = (sample["n_recent"] >= 3) & (sample["n_older"] >= 3)
    factual = check_reference(sample)
    factual["future_perturbation_date"] = str(check_case.date.date())
    factual["future_perturbation_active_disagreement"] = bool(np.linalg.norm(check_case.disagreement))
    factual["unique_events"] = sample["event_id"].nunique()
    assert factual["future_perturbation_active_disagreement"]
    groups = pd.concat([sample.assign(group="C+D"), sample.loc[sample["band"].eq(3)].assign(group="D")])
    summary = groups.groupby(["split", "group", "arm"], as_index=False).agg(
        events=("event_id", "size"), n_active_gates=("gate", lambda x: (x > 0).sum()),
        with_temporal_agreement=("has_two_history_windows", "sum"),
        xyz_nll=("xyz_nll", "mean"), xy_nll=("xy_nll", "mean"), conditional_z_nll=("z_given_xy_nll", "mean"),
        xz_nll=("xz_nll", "mean"), yz_nll=("yz_nll", "mean"), hit1=("hit1", "sum"), hit5=("hit5", "sum"),
        w_xy=("w_xy", "mean"), w_xz=("w_xz", "mean"), w_yz=("w_yz", "mean"))
    contrasts = [(a, "equal_rate_gate") for a in ("fixed_stability", "learned_static", "learned_adaptive")]
    contrasts += [("learned_adaptive", "learned_static"), ("equal_rate_gate", "baseline")]
    paired = compare(sample, contrasts)
    summary.to_csv(out / "summary.csv", index=False)
    paired.to_csv(out / "paired_month_blocks.csv", index=False)
    sample.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    (out / "audit.json").write_text(json.dumps(factual, indent=2), encoding="utf-8")
    print(summary.query("group == 'C+D'").to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        run(parser.parse_args().out.resolve())
