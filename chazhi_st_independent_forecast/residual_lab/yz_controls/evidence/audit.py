"""Summarize held-out YZ pairs and approximate event-cluster planning scales."""

from dataclasses import dataclass
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import pandas as pd


HERE = Path(__file__).resolve().parent
RESIDUAL = HERE.parents[1]
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
SCENARIO_EFFECTS = (0.01, 0.02, 0.03, 0.05, 0.10)
NORMAL_80_POWER = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(0.8)


@dataclass(frozen=True)
class Window:
    label: str
    subdir: str
    cohort: str | None
    totals: tuple[int, int]


WINDOWS = (
    Window("6306_strong_strict", "6306", "strict", (254, 137)),
    Window("6306_strong_report_assisted", "6306", "report_assisted", (313, 139)),
    Window("6306_early_strict", "6306_early", "strict", (254, 137)),
    Window("6306_early_report_assisted", "6306_early", "report_assisted", (313, 139)),
    Window("6306_forward", "6306_forward", "forward", (110, 32)),
    Window("1208", "1208", None, (120, 105)),
)


def read(path):
    return pd.read_csv(path, dtype={"event_id": str})


def load(window):
    root = RESIDUAL / window.subdir
    if window.cohort is None:
        events = read(root / "event_scores.csv")
        rates = read(root / "daily_scores.csv").rename(columns={"count": "n_cd"})
        paired = read(root / "paired.csv")
        paired = paired.loc[paired.metric.eq("density_nll")].rename(columns={"block_rule": "block", "delta": "difference"})
    else:
        events = read(root / "events.csv")
        rates = read(root / "paired_daily.csv")
        rates = rates.loc[rates.cohort.eq(window.cohort)]
        paired = read(root / "paired_intervals.csv")
        paired = paired.loc[paired.cohort.eq(window.cohort) & paired.metric.eq("density_nll_per_event")]
        if window.cohort != "report_assisted":
            events = events.loc[events.in_strict.eq(1)]
    events = events.loc[events.arm.isin(("triple", "dual"))]
    rates = rates.loc[rates.arm.eq("dual"), ["date", "n_cd"]].set_index("date").sort_index()
    pairs = events.pivot(index=KEYS, columns="arm", values=["density_nll", "hit_1", "hit_2p5"])
    actual = pairs.groupby(level="date").size().reindex(rates.index, fill_value=0)
    if (len(rates), len(pairs)) != window.totals or pairs.isna().any().any() or not rates.index.is_unique:
        raise ValueError(f"Unexpected or incomplete common support for {window.label}")
    if not actual.eq(rates.n_cd).all():
        raise ValueError(f"Event sets and daily support differ for {window.label}")
    paired = paired.loc[paired.candidate.eq("triple") & paired.reference.eq("dual")].set_index("block")
    return pairs, rates, paired


def audit(window):
    pairs, rates, archives = load(window)
    scores = pairs["density_nll"]
    diff = scores.triple - scores.dual
    dates = pd.to_datetime(diff.index.get_level_values("date"))
    origin = pd.Timestamp(rates.index.min())
    hits = {}
    for metric in ("hit_1", "hit_2p5"):
        change = pairs[metric].triple - pairs[metric].dual
        hits.update({f"{metric}_gained": change.gt(0).sum(), f"{metric}_lost": change.lt(0).sum()})
    summaries, plans, by_block = [], [], []
    for rule, labels in (("month", dates.strftime("%Y-%m")), ("14d", (dates - origin).days // 14)):
        grouped = pd.Series(diff.to_numpy()).groupby(labels).agg(total="sum", events="size")
        count = len(grouped)
        mean_events = len(pairs) / count
        equal_mean_variance = (grouped.total - diff.mean() * grouped.events).std(ddof=1) / mean_events
        archive = archives.loc[rule]
        if abs(archive.difference - diff.mean()) > 1e-10 or archive.blocks != count:
            raise ValueError(f"Archived paired spatial result diverges for {window.label} {rule}")
        identity = {"window": window.label, "block_rule": rule}
        summaries.append({**identity, "origin": origin.date().isoformat(), "days": len(rates), "events": len(pairs),
                          "active_blocks": count, "blocks_improved": grouped.total.lt(0).sum(),
                          "blocks_tied": grouped.total.eq(0).sum(), "delta_nll_per_event": diff.mean(),
                          "lower": archive.lower, "upper": archive.upper,
                          "approx_mde_80pct": NORMAL_80_POWER * equal_mean_variance / sqrt(count), **hits})
        for block, row in grouped.iterrows():
            by_block.append({**identity, "block": block, "events": row.events,
                             "sum_delta_nll": row.total, "mean_delta_nll": row.total / row.events})
        for effect in SCENARIO_EFFECTS:
            k = ceil((NORMAL_80_POWER * equal_mean_variance / effect) ** 2)
            plans.append({**identity, "planning_effect_nll_per_event": effect, "historical_active_blocks": count,
                          "historical_events_per_active_block": mean_events,
                          "ratio_estimator_block_sd": equal_mean_variance,
                          "approx_active_blocks": k, "approx_events_at_historical_rate": round(k * mean_events)})
    return summaries, plans, by_block


def main():
    parts = [audit(window) for window in WINDOWS]
    for filename, tables in zip(("evidence_summary", "planning_scenarios", "paired_blocks"), zip(*parts), strict=True):
        pd.DataFrame([row for table in tables for row in table]).to_csv(HERE / f"{filename}.csv", index=False)


if __name__ == "__main__":
    main()
