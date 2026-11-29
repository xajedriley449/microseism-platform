"""Summarize the volume replay and paired conditional and joint losses."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from space_replay import BUDGETS, HERE, KEYS, PROJECT


def load_evaluation(name):
    directory = HERE / name
    events = pd.read_csv(directory / "evaluation_events.csv", dtype={"event_id": str})
    nested = pd.read_csv(directory / "evaluation_nested.csv", dtype={"event_id": str})
    lock = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
    names = {"fixed": 0.0, "local": 1.0, "equal": 0.5, **lock}
    arms = {arm: events.loc[events.local_weight.eq(weight)].set_index(KEYS).sort_index() for arm, weight in names.items()}
    arms["nested_core"] = nested.set_index(KEYS).sort_index()
    anchor = arms["local"]
    for table in arms.values():
        if not table.index.is_unique or not table.index.equals(anchor.index):
            raise ValueError("Replay arms do not share identical XYZ event keys")
    for metric in ("hit_1", "realized_1"):
        np.testing.assert_array_equal(arms["nested_core"][metric], arms["fixed"][metric])
    return arms


def anchor_daily(name, cohort):
    if cohort == "report_assisted":
        path = PROJECT / "replacement_check/6306_daily.csv"
    else:
        path = PROJECT / "results/daily.csv"
    daily = pd.read_csv(path, dtype={"site": str})
    daily = daily.loc[daily.site.eq(name) & daily.space.eq("local_marked") & daily["count"].eq("independent")]
    if daily.date.duplicated().any():
        raise ValueError("Duplicate joint scores for the frozen local-bandwidth model")
    return daily.set_index("date").sort_index()


def paired_interval(values, block):
    dates = pd.to_datetime(values.index)
    bins = dates.strftime("%Y-%m") if block == "month" else (dates - dates.min()).days // 14
    grouped = values.groupby(bins).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(63061208)
    draws = rng.integers(0, len(grouped), size=(5000, len(grouped)))
    sums, counts = grouped[draws].sum(axis=1).T
    lower, upper = np.quantile(sums / counts, [0.025, 0.975])
    return {"block": block, "blocks": len(grouped), "delta": values.mean(), "lower": lower, "upper": upper}


def compare(name, cohort, arms):
    reference = arms["local"]
    date_index = reference.index.get_level_values("date")
    daily = anchor_daily(name, cohort)
    np.testing.assert_array_equal(pd.Series(1, index=date_index).groupby(level=0).sum().reindex(daily.index, fill_value=0),
                                  daily.n_cd)
    summary, pairs, changes, joint = [], [], [], []
    for arm, table in arms.items():
        row = {"site": name, "cohort": cohort, "arm": arm, "days": len(daily), "events": len(table)}
        if "mass_nll" in table:
            delta = table.mass_nll - reference.mass_nll
            daily_delta = delta.groupby(level="date").sum().reindex(daily.index, fill_value=0)
            row.update(local_weight=table.local_weight.iloc[0], density_nll=table.density_nll.mean(),
                       joint_nll=(daily.joint_nll + daily_delta).mean())
            joint.append(pd.DataFrame({"site": name, "cohort": cohort, "arm": arm, "n_cd": daily.n_cd,
                                       "joint_nll": daily.joint_nll + daily_delta}).reset_index())
            for block in ("month", "14d"):
                pairs.append({"site": name, "cohort": cohort, "arm": arm, "reference": "local", "metric": "joint_nll",
                              **paired_interval(daily_delta, block)})
        for label, _ in BUDGETS:
            outcome = f"hit_{label}"
            row[outcome] = table[outcome].sum()
            volumes = table[f"realized_{label}"].groupby(level="date").first()
            row[f"realized_{label}_min"] = volumes.min()
            row[f"realized_{label}_max"] = volumes.max()
            against = {"local": reference, "fixed": arms["fixed"]}
            for baseline_name, baseline in against.items():
                difference = table[outcome] - baseline[outcome]
                changed = difference[difference.ne(0)].rename("hit_change").reset_index()
                changes.append(changed.assign(site=name, cohort=cohort, arm=arm, reference=baseline_name, budget=label))
                for block in ("month", "14d"):
                    pairs.append({"site": name, "cohort": cohort, "arm": arm, "reference": baseline_name,
                                  "metric": outcome, "gained": (difference > 0).sum(), "lost": (difference < 0).sum(),
                                  **paired_interval(difference.droplevel(KEYS[1:]), block)})
        summary.append(row)
    return pd.DataFrame(summary), pd.DataFrame(pairs), pd.concat(changes), pd.concat(joint)


def cross_count_and_space(joint_daily):
    keys = ["site", "cohort", "date", "n_cd"]
    rates = pd.read_csv(HERE / "count/daily.csv", dtype={"site": str})
    rates = rates.loc[rates.window.isin(("common", "report_assisted"))].copy()
    rates["cohort"] = rates.window.replace({"common": "strict"})
    wide = rates.pivot(index=keys, columns="method", values="count_nll")
    unique_spaces = joint_daily.loc[joint_daily.arm.isin(("fixed", "equal", "local"))]
    if wide.isna().any().any() or len(wide) * 3 != len(unique_spaces):
        raise ValueError("Incomplete cross-product of frozen count rates and spatial fields")
    joined = unique_spaces.merge(wide, on=keys, validate="many_to_one")
    if len(joined) != len(unique_spaces):
        raise ValueError("Counts and spatial fields differ in dates or actual counts")
    space_contribution = joined.joint_nll - joined.daily_advance
    for method in wide.columns:
        joined[method] += space_contribution
    columns = [*keys, "arm", *wide.columns]
    long = joined[columns].melt(id_vars=[*keys, "arm"], value_vars=wide.columns,
                                var_name="count_arm", value_name="joint_nll")
    return long.groupby(["site", "cohort", "count_arm", "arm"], as_index=False).agg(
        days=("date", "size"), events=("n_cd", "sum"), joint_nll=("joint_nll", "mean"))


def main():
    outputs = []
    for name, cohort in (("6306", "strict"), ("6306", "report_assisted"), ("1208", "strict")):
        arms = load_evaluation(name)
        if cohort == "strict":
            arms = {arm: table.loc[table.in_strict.eq(1)] for arm, table in arms.items()}
        outputs.append(compare(name, cohort, arms))
    tables = [pd.concat(frames, ignore_index=True) for frames in zip(*outputs)]
    labels = ("space_summary", "space_pairs", "changed_hits", "joint_daily")
    with np.errstate(invalid="ignore"):
        for name, table in zip(labels, tables, strict=True):
            table.to_csv(HERE / f"{name}.csv", index=False)
    cross_count_and_space(tables[-1]).to_csv(HERE / "joint_count_space_matrix.csv", index=False)
    print(pd.concat([group[0] for group in outputs], ignore_index=True).to_string(index=False))


if __name__ == "__main__":
    main()
