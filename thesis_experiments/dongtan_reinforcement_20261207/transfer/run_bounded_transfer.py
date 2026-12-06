"""Bound the influence of a chronological donor prior on a receiver's 2D probability."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
PREVIOUS = ROOT / "dongtan_validation_optimization_20261205" / "cross"
ARCHIVE = ROOT / "dongtan_experiment_closeout_20261205" / "transfer" / "results"
sys.path.insert(0, str(PREVIOUS))
from run_fixed_cohort_transfer import (  # noqa: E402
    MINING_ORDER, Replay, _paired_14day_interval, _top_hits, eligible_events, mass_for,
)

RECEIVER = "6306"
RADIUS = 100
LIMIT = 1.25
FAMILIES = {"static": "static", "lagged_front": "end0"}
DONORS = tuple(MINING_ORDER[:-1])
SCORE_KEYS = ["family", "threshold", "event_id", "group"]


def project_ratio(reference, candidate):
    """Find a clipped odds multiplier with mean one under the reference field."""
    old_ratio = candidate / reference
    if np.min(old_ratio) >= 1 / LIMIT and np.max(old_ratio) <= LIMIT:
        return candidate
    log_ratio = np.log(old_ratio)
    cap = np.log(LIMIT)
    lo = float(log_ratio.min() - cap)
    hi = float(log_ratio.max() + cap)
    for _ in range(44):
        centre = (lo + hi) / 2
        prob = reference * np.exp(np.clip(log_ratio - centre, -cap, cap))
        if prob.sum() > 1:
            lo = centre
        else:
            hi = centre
    result = prob / prob.sum()
    np.testing.assert_allclose(result.sum(), 1.0, atol=1e-13)
    ratio = result / reference
    assert ratio.min() >= 1 / LIMIT - 1e-10 and ratio.max() <= LIMIT + 1e-10
    return result


def donor_fields(replay, portfolio, threshold):
    pooled = replay.transfer(RECEIVER, portfolio, RADIUS, threshold)
    residual = [replay.transfer(RECEIVER, (face,), RADIUS, threshold) for face in portfolio]
    stacked = np.array([r - np.median(r) for r in residual])
    return pooled, np.median(stacked, axis=0)


def evaluate(replay, group, portfolio, choices, threshold, family, pooled, consensus):
    geom = replay.geometry[RADIUS][RECEIVER]
    rows = eligible_events(replay.events[RECEIVER], threshold)
    lag_rule = FAMILIES[family]
    alpha, half = choices[(family, threshold)]
    output = []
    for day, cases in rows.groupby("day", sort=True):
        state = replay.base(RECEIVER, RADIUS, family, lag_rule, day)
        if state is None:
            continue
        offset, source, _, asof, _ = state
        if source == "daily":
            assert asof <= day - pd.Timedelta(days=2)
        count, recent, kernel = replay.state(RECEIVER, RADIUS, day)
        cells = geom["support_index"][cases["cell"].to_numpy()]
        baseline, _ = mass_for(offset, pooled, kernel, count, recent, 0, 0)
        raw_pool, weight = mass_for(offset, pooled, kernel, count, recent, alpha, half)
        raw_median, _ = mass_for(offset, consensus, kernel, count, recent, alpha, half)
        variants = {
            "pooled_original": raw_pool,
            "pooled_bounded": project_ratio(baseline, raw_pool),
            "median": raw_median,
            "median_bounded": project_ratio(baseline, raw_median),
        }
        base_nll = -np.log(baseline[cells])
        base_hit = _top_hits(baseline, cells, 0.20)
        base_hit05 = _top_hits(baseline, cells, 0.05)
        metadata = cases[["event_id", "energy_j"]].assign(
            day=day, prior_cd=count, recent_cd=recent, source=source, asof=asof,
            initial_400m=bool(replay.daily.loc[day, "in_primary_scope"]) if day in replay.daily.index else False,
            baseline_nll=base_nll, baseline_hit20=base_hit, baseline_hit05=base_hit05,
        )
        for policy, field in variants.items():
            nll = -np.log(field[cells])
            output.append(metadata.assign(policy=policy, nll=nll, delta=nll-base_nll,
                hit20=_top_hits(field, cells, 0.20), hit05=_top_hits(field, cells, 0.05),
                max_cell_ratio=float(np.max(field/baseline)), min_cell_ratio=float(np.min(field/baseline)),
                tv_from_base=0.5*np.abs(field-baseline).sum(), effective_alpha=weight))
    return pd.concat(output, ignore_index=True).assign(group=group, threshold=threshold,
        donor_faces=",".join(portfolio), family=family)


def summarize(output):
    frames = [
        output.assign(window="all"), output.loc[output["prior_cd"].lt(10)].assign(window="early"),
        output.loc[output["prior_cd"].ge(10)].assign(window="mature"),
        output.loc[output["initial_400m"]].assign(window="initial_400m"),
    ]
    keys = ["family", "threshold", "group", "window", "policy"]
    stats = []
    for labels, cases in pd.concat(frames, ignore_index=True).groupby(keys, sort=True):
        c = cases.reset_index(drop=True)
        delta = c["delta"]
        interval = _paired_14day_interval(c, c["day"].min(), delta)
        lower, upper = interval if interval is not None else (np.nan, np.nan)
        stats.append(dict(zip(keys, labels), events=len(c), days=c["day"].nunique(),
            base_nll=c["baseline_nll"].mean(), new_nll=c["nll"].mean(), delta=delta.mean(),
            interval_lo=lower, interval_hi=upper, worst_single_loss=delta.max(),
            hurt_at_least_0p1=int(delta.gt(0.1).sum()), improved=int(delta.lt(-1e-9).sum()),
            worsened=int(delta.gt(1e-9).sum()), hit20=c["hit20"].sum(), base_hit20=c["baseline_hit20"].sum(),
            hit05=c["hit05"].sum(), base_hit05=c["baseline_hit05"].sum(),
            mean_field_tv=c["tv_from_base"].mean(), max_cell_ratio=c["max_cell_ratio"].max(),
            min_cell_ratio=c["min_cell_ratio"].min()))
    return pd.DataFrame(stats)


def assert_replication(output):
    previous = pd.read_csv(ARCHIVE / "event_scores.csv", dtype={"face": str})
    previous = previous.loc[~previous["group"].str.endswith("_retuned")].set_index(SCORE_KEYS).sort_index()
    current = output.loc[output["policy"].eq("pooled_original")].set_index(SCORE_KEYS).sort_index()
    assert previous.index.equals(current.index)
    for col in ("nll", "baseline_nll", "prior_cd", "hit20"):
        np.testing.assert_allclose(current[col], previous[col], rtol=0, atol=1e-11)
    bound = output["policy"].str.endswith("bounded")
    assert output.loc[bound, "delta"].abs().max() <= np.log(LIMIT) + 1e-10
    return len(current)


def write_protocol(out):
    frozen = ARCHIVE / "frozen_choices.csv"
    code = Path(__file__).resolve()
    protocol = {
        "test_receiver": RECEIVER, "transfers": list(DONORS), "radius_m": RADIUS,
        "order": list(MINING_ORDER), "fixed_before_new_scores": True,
        "base": "same geometry, target face history and D-2 front as archived comparison",
        "stage_weight": "original choices fixed by earlier folds; no new fitting to 6306 labels",
        "bounded_limits": [1/LIMIT, LIMIT],
        "bounded_scale_reason": "For every cell, limit transferred mass loss and gain to factor 1.25. This is a fixed exploratory engineering tolerance, not an optimized value.",
        "consensus": "pointwise median of donor log residuals, after removing each donor's spatial median; fits use earlier events only",
        "scoring_windows": ["all", "early prior_cd < 10", "mature prior_cd >= 10", "existing initial_400m"],
        "paired_timing": "actual day minus two-day front; static retains identical own history as geometry baseline",
        "uncertainty": "archived paired 14-day blocks",
        "output_scope": "known historical 6306 receiver, exploratory follow-up; independent prospective validation still unavailable",
        "reference_choices_path": str(frozen),
        "reference_choices_sha256": hashlib.sha256(frozen.read_bytes()).hexdigest(),
        "runner_sha256": hashlib.sha256(code.read_bytes()).hexdigest(),
    }
    (out/"protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    write_protocol(out)
    replay = Replay()
    train_pools = [("all_frozen", DONORS)] + [
        (f"drop_{face}_frozen", tuple(donor for donor in DONORS if donor != face)) for face in DONORS
    ]
    frozen = pd.read_csv(ARCHIVE / "frozen_choices.csv").query("group == 'all_frozen'")
    choices = {(r.family, r.threshold):(float(r.alpha), int(r.half)) for r in frozen.itertuples()}
    assert len(choices) == 4
    assert all(replay.events[x]["day"].max() < replay.events[RECEIVER]["day"].min() for x in DONORS)
    scores = []
    for threshold in ("cd", "d"):
        for group, portfolio in train_pools:
            pooled, med = donor_fields(replay, portfolio, threshold)
            for family in FAMILIES:
                scores.append(evaluate(replay, group, portfolio, choices, threshold, family, pooled, med))
            print(f"{threshold}, {group} processed", flush=True)
    output = pd.concat(scores, ignore_index=True)
    replicated = assert_replication(output)
    stats = summarize(output)
    focused = stats.query("family == 'lagged_front' and window == 'early'")
    risk = focused.groupby(["threshold", "policy"], as_index=False).agg(
        omission_worst_delta=("delta", "max"), omission_best_delta=("delta", "min"),
        worst_single_loss=("worst_single_loss", "max"),
        scenarios_worse=("delta", lambda a: int(a.gt(0).sum())),
        hit05_min=("hit05","min"), hit05_max=("hit05","max"),
    )
    output.to_csv(out / "event_scores.csv", index=False)
    stats.to_csv(out / "summary.csv", index=False)
    focused.to_csv(out / "early_lagged_donor_comparison.csv", index=False)
    risk.to_csv(out / "early_lagged_scenario_envelope.csv", index=False)
    result = {"reproduced_pooled_reference_rows": replicated,
              "event_level_rows": len(output), "score_summary_rows": len(stats),
              "reference_scores_and_probability_bounds_verified": True,
              "measured_bounded_max_event_loss": float(output.loc[output["policy"].str.endswith("bounded"),"delta"].max()),
              "algebraic_ceiling": float(np.log(LIMIT))}
    (out / "verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(focused[["threshold", "group", "policy", "events", "delta", "worst_single_loss", "hit20", "hit05"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(limits=1):
        main(parser.parse_args().out.resolve())

