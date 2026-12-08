"""Reproduce direct and inverse physical-volume coverage on paired frozen forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
BUDGET = HERE.parents[1] / "dongtan_reinforcement_20261207" / "budget"
MODELS = ("paper_triview", "recent_59")
TARGETS = (50, 70, 80, 85, 90, 95)
MAIN_DATES = ("2023-01-01", "2024-01-18")
FIXED_BUDGETS = (0.5, 1, 2, 3, 5, 7.5, 10)
EXPECTED = {"evaluation": 139, "extension": 10}


def verify_direct_coverage(paired, split, archived):
    for model in MODELS:
        for budget in FIXED_BUDGETS:
            expected = int(archived.loc[(split, model), f"hits_at_{budget:g}"])
            assert paired[model].le(budget + 1e-11).sum() == expected


def block_coverage(paired, day_blocks, calendar_blocks):
    """Use the same paired block multiplicities across both forecast arms."""
    sizes = len(calendar_blocks)
    block_index = pd.Index(calendar_blocks).get_indexer(day_blocks)
    if not len(paired) or len(block_index) != len(paired) or (block_index < 0).any():
        raise ValueError("Each paired event must belong to a declared calendar block")
    rng = np.random.default_rng(630607)
    draws = rng.integers(sizes, size=(10_000, sizes))
    row_offsets = np.arange(len(draws))[:, None] * sizes
    block_counts = np.bincount((draws + row_offsets).ravel(), minlength=draws.size).reshape(draws.shape)
    weights = block_counts[:, block_index]
    nonempty = weights.sum(axis=1) > 0
    weights = weights[nonempty]
    ordering = [np.argsort(paired[model].to_numpy()) for model in MODELS]
    values = [paired[model].to_numpy()[index] for model, index in zip(MODELS, ordering)]
    totals = [weights[:, index].cumsum(axis=1) for index in ordering]
    n = weights.sum(axis=1)

    results = {}
    for rate in TARGETS:
        needed = (rate * n + 99) // 100
        draws = [value[(total < needed[:, None]).sum(axis=1)] for value, total in zip(values, totals)]
        results[rate] = np.quantile(draws[0] - draws[1], [0.025, 0.975])
    return results


def inverse_coverage(paired, split):
    intervals = {}
    if split == "evaluation":
        calendar = pd.date_range(*MAIN_DATES)
        event_days = paired.index.get_level_values("day")
        intervals["month"] = block_coverage(paired, event_days.to_period("M"), calendar.to_period("M").unique())
        event_blocks = (event_days - calendar[0]).days // 14
        calendar_blocks = ((calendar - calendar[0]).days // 14).unique()
        intervals["block14"] = block_coverage(paired, event_blocks, calendar_blocks)

    ordered = {model: np.sort(paired[model].to_numpy()) for model in MODELS}
    for rate in TARGETS:
        needed = (rate * len(paired) + 99) // 100
        result = {}
        for model in MODELS:
            result[f"{model}_volume_pct"] = float(ordered[model][needed - 1])
        limits = {}
        for period, values in intervals.items():
            lo, hi = values[rate]
            limits[f"{period}_delta_lwr_pp"], limits[f"{period}_delta_upr_pp"] = lo, hi
        yield {"split": split, "n_events": len(paired), "coverage_pct": rate, "events_required": needed,
               **result, "triview_minus_kde_pp": result["paper_triview_volume_pct"] - result["recent_59_volume_pct"],
               **limits}


def main(out=HERE):
    raw = pd.read_csv(BUDGET / "event_ranks.csv", parse_dates=["day"])
    archived = pd.read_csv(BUDGET / "summary.csv").query("band == 'C+D'").set_index(["split", "model"])
    selected = raw.loc[raw.split.isin(EXPECTED) & raw.model.isin(MODELS)]
    rows = []
    for split, cases in selected.groupby("split"):
        paired = cases.pivot(index=["day", "event_id"], columns="model", values="minimum_pct")
        assert len(paired) == EXPECTED[split] and not paired.isna().any(axis=None)
        assert paired.index.get_level_values("event_id").is_unique and cases.band.isin([2, 3]).all()
        assert paired.gt(0).all(axis=None) and paired.le(100).all(axis=None)
        verify_direct_coverage(paired, split, archived)
        rows.extend(inverse_coverage(paired, split))
    table = pd.DataFrame(rows)
    assert len(table) == len(EXPECTED) * len(TARGETS)
    print(table.round(4).to_string(index=False))
    out.mkdir(parents=True, exist_ok=True)
    table.astype(object).where(table.notna(), None).to_csv(out / "inverse_coverage.csv", index=False,
                                                          encoding="utf-8-sig")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    main(parser.parse_args().out)
