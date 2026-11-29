"""Pair residual XYZ ensembles with 6306 held-out and archived forecasts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
VOXELS = ["ix", "iy", "iz"]
HITS = ("hit_1", "hit_2p5")
METRICS = ("mass_nll", "density_nll", *HITS)
OLD_EVENTS = PROJECT / "replacement_check/6306_events.csv"
OLD_STRICT_EVENTS = PROJECT / "results/events.csv"
STRICT_DAILY = PROJECT / "results/daily.csv"
EXPANDED_DAILY = PROJECT / "replacement_check/6306_daily.csv"
EXPECTED = {"strict": (254, 137), "report_assisted": (313, 139), "forward": (110, 32)}
FORWARD_START = "2023-09-01"
ARCHIVE_ARMS = {"legacy_d2_refit": "T_D2_refit", "legacy_frozen_d2": "T_frozen_D2"}
ENSEMBLES = ("ensemble", "ensemble_p", "mean_p", "mean_probability", "all_seeds", "mean_density")


def read(path):
    return pd.read_csv(path, dtype={"site": str, "event_id": str, "seed": str, "arm": str})


def index_events(rows, name):
    missing = set([*KEYS, *METRICS]) - set(rows)
    if missing:
        raise ValueError(f"{name} lacks event columns {sorted(missing)}")
    if rows[KEYS].isna().any().any() or rows.duplicated(KEYS).any():
        raise ValueError(f"{name} has missing or duplicate event keys")
    pd.to_datetime(rows.date, format="%Y-%m-%d")
    data = rows.set_index(KEYS).sort_index()
    if not np.isfinite(data[list(METRICS)].to_numpy(dtype=float)).all() or not data[list(HITS)].isin([0, 1]).all().all():
        raise ValueError(f"{name} has non-finite scores or non-binary volume hits")
    if (data.hit_1 > data.hit_2p5).any():
        raise ValueError(f"{name} has non-nested 1% and 2.5% forecast sets")
    return data


def input_ensembles(events):
    if "arm" not in events or "in_strict" not in events:
        raise ValueError("Input must provide arm and in_strict columns")
    names = events.arm.str.strip().str.lower().str.replace("-", "_", regex=False)
    seed = events.get("seed", pd.Series("", index=events.index)).fillna("").str.strip().str.lower()
    tables, labels = {}, {}
    for arm in ("prior", "dual", "triple", "main"):
        tag_names = [value for tag in ENSEMBLES for value in (f"{arm}_{tag}", f"{arm}__{tag}", f"{tag}_{arm}")]
        explicit = names.isin(tag_names) | (names.eq(arm) & seed.isin(ENSEMBLES))
        chosen = explicit if explicit.any() else names.eq(arm) & seed.isin(("", "prior", "deterministic", "baseline"))
        if not chosen.any():
            if arm == "main":
                continue
            raise ValueError(f"Missing {arm} ensemble (raw seed scores are not averaged)")
        tables[arm] = index_events(events.loc[chosen], arm)
        labels[arm] = sorted(set(events.loc[chosen, "arm"]))
    return tables, labels


def daily_anchor(cohort):
    if cohort in ("strict", "forward"):
        raw = read(STRICT_DAILY).query("site == '6306' and count == 'independent' and space == 'main'")
        if cohort == "forward":
            raw = raw.loc[raw.date.ge(FORWARD_START)]
    else:
        raw = read(EXPANDED_DAILY).query("count == 'independent' and space == 'T_D2_refit'")
        raw = raw.rename(columns={"log_score": "count_nll"})
    if raw.date.duplicated().any() or (len(raw), raw.n_cd.sum()) != EXPECTED[cohort]:
        raise ValueError(f"Frozen daily rates do not match the expected 6306 {cohort} denominator")
    daily = raw.set_index("date").sort_index()[["n_cd", "mu_cd", "count_nll", "joint_nll"]]
    expected = daily.mu_cd - daily.n_cd * np.log(daily.mu_cd) + gammaln(daily.n_cd + 1)
    np.testing.assert_allclose(expected, daily.count_nll, rtol=0, atol=1e-10)
    return daily.rename(columns={"joint_nll": "legacy_joint_nll"})


def validate_events(tables, forward):
    expanded = read(OLD_EVENTS)
    references = {name: index_events(expanded.loc[expanded.space.eq(label)], name) for name, label in ARCHIVE_ARMS.items()}
    strict_old = read(OLD_STRICT_EVENTS).query("site == '6306' and space == 'main'")
    strict = index_events(strict_old, "legacy strict")
    reference = references["legacy_d2_refit"]
    flag = reference.index.isin(strict.index)
    if (flag.sum(), len(flag)) != (137, 139) or not reference.loc[flag].index.equals(strict.index):
        raise ValueError("Archived strict events are not the expected subset of the expanded source")
    np.testing.assert_allclose(reference.loc[flag, list(METRICS)], strict[list(METRICS)], rtol=0, atol=1e-9)
    if forward:
        use = flag & (reference.index.get_level_values("date") >= FORWARD_START)
        references = {name: old.loc[use] for name, old in references.items()}
        reference = references["legacy_d2_refit"]
        flag = flag[use]
        if len(reference) != EXPECTED["forward"][1]:
            raise ValueError("Unexpected event support after the forward-sensitivity cutoff")
    log_volume = reference.density_nll - reference.mass_nll
    for name, model in tables.items():
        if not model.index.equals(reference.index):
            missing = list(reference.index.difference(model.index)[:3])
            extra = list(model.index.difference(reference.index)[:3])
            raise ValueError(f"{name} event alignment failed: examples missing={missing}, extra={extra}")
        indicator = model.in_strict.astype(str).str.strip().str.lower().map({
            "true": True, "false": False, "1": True, "0": False, "1.0": True, "0.0": False})
        if indicator.isna().any():
            raise ValueError(f"{name} has invalid strict-cohort flags")
        np.testing.assert_array_equal(indicator.to_numpy(), flag, err_msg=name)
    merged = {**tables, **references}
    for name, model in merged.items():
        if not model.index.equals(reference.index):
            raise ValueError(f"{name} rows differ from the common event support")
        np.testing.assert_allclose(model.density_nll - model.mass_nll, log_volume, rtol=0, atol=2e-5, err_msg=name)
    return merged, flag


def shared_factorials(reference, anchor):
    cells = reference.reset_index().groupby(["date", *VOXELS]).size()
    observed = cells.groupby(level="date").sum().reindex(anchor.index, fill_value=0)
    np.testing.assert_array_equal(observed, anchor.n_cd)
    by_cell = gammaln(cells + 1).groupby(level="date").sum().reindex(anchor.index, fill_value=0)
    return by_cell - gammaln(anchor.n_cd + 1)


def interval(values, dates, origin, block):
    days = pd.to_datetime(dates)
    labels = days.strftime("%Y-%m") if block == "month" else (days - origin).days // 14
    grouped = pd.Series(values).groupby(labels).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(63061208)
    sample = rng.integers(0, len(grouped), size=(5000, len(grouped)))
    sums, sizes = grouped[sample].sum(axis=1).T
    lo, hi = np.quantile(sums / sizes, [0.025, 0.975])
    return {"block": block, "blocks": len(grouped), "difference": np.mean(values), "lower": lo, "upper": hi}


def compare(cohort, arms):
    anchor = daily_anchor(cohort)
    factorial = shared_factorials(arms["legacy_d2_refit"], anchor)
    origin = pd.Timestamp(anchor.index.min())
    daily, summary, by_name = [], [], {}
    for name, table in arms.items():
        space_loss = table.mass_nll.groupby(level="date").sum().reindex(anchor.index, fill_value=0.0)
        days = anchor.assign(spatial_mass_nll=space_loss, factorial_correction=factorial,
                             joint_nll=anchor.count_nll + factorial + space_loss)
        if name == "legacy_d2_refit":
            np.testing.assert_allclose(days.joint_nll, days.legacy_joint_nll, rtol=0, atol=1e-9)
        by_name[name] = days.joint_nll
        daily.append(days.drop(columns="legacy_joint_nll").reset_index().assign(cohort=cohort, arm=name))
        summary.append({"cohort": cohort, "arm": name, "days": len(days), "events": len(table),
                        "mean_joint_nll": days.joint_nll.mean(), "mean_count_nll": days.count_nll.mean(),
                        "mean_event_density_nll": table.density_nll.mean(),
                        "hit_1": int(table.hit_1.sum()), "hit_2p5": int(table.hit_2p5.sum())})
    pairs, changed = [], []
    for candidate in ("prior", "dual", "triple", "main"):
        if candidate not in arms:
            continue
        references = [*ARCHIVE_ARMS]
        if candidate in ("dual", "triple"):
            references.extend(ref for ref in ("prior", "main") if ref in arms)
        if candidate == "triple":
            references.append("dual")
        for reference in references:
            identity = {"cohort": cohort, "candidate": candidate, "reference": reference}
            event_dates = arms[candidate].index.get_level_values("date")
            contrasts = {
                "joint_nll_per_day": (by_name[candidate] - by_name[reference], anchor.index, "", ""),
                "density_nll_per_event": (arms[candidate].density_nll - arms[reference].density_nll, event_dates, "", ""),
            }
            for metric in HITS:
                difference = arms[candidate][metric] - arms[reference][metric]
                gained, lost = int(difference.gt(0).sum()), int(difference.lt(0).sum())
                contrasts[metric] = (difference, event_dates, gained, lost)
                changed.append(difference[difference.ne(0)].rename("hit_change").reset_index().assign(**identity, budget=metric))
            for metric, (difference, dates, gained, lost) in contrasts.items():
                for block in ("14d", "month"):
                    result = interval(difference.to_numpy(), dates, origin, block)
                    pairs.append({**identity, "metric": metric, "n": len(difference), "gained": gained, "lost": lost, **result})
    return pd.DataFrame(summary), pd.concat(daily), pd.DataFrame(pairs), pd.concat(changed)


def evaluate(events, *, forward=False):
    tables, labels = input_ensembles(events)
    merged, strict_flag = validate_events(tables, forward)
    if forward:
        return compare("forward", merged), labels
    strict = compare("strict", {name: table.loc[strict_flag] for name, table in merged.items()})
    expanded = compare("report_assisted", merged)
    return tuple(pd.concat((one, two), ignore_index=True) for one, two in zip(strict, expanded, strict=True)), labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--forward", action="store_true", help="Score only strict holdout dates from 2023-09-01")
    args = parser.parse_args()
    output = (args.output or HERE / ("6306_forward" if args.forward else "6306")).resolve()
    if not output.is_relative_to(HERE):
        raise ValueError("Write evaluation artifacts inside residual_lab")
    events = (args.events or output / "events.csv").resolve()
    tables, labels = evaluate(read(events), forward=args.forward)
    output.mkdir(parents=True, exist_ok=True)
    for stem, table in zip(("paired_summary", "paired_daily", "paired_intervals", "hit_changes"), tables, strict=True):
        table.to_csv(output / f"{stem}.csv", index=False)
    sources = (events, OLD_EVENTS, OLD_STRICT_EVENTS, STRICT_DAILY, EXPANDED_DAILY)
    audit = {"inputs_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
             "ensemble_labels": labels, "count_model": "frozen_daily_advance",
             "paired_resamples": 5000, "comparison_seed": 63061208,
             "forward_start": FORWARD_START if args.forward else None}
    (output / "paired_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(tables[0].to_string(index=False))


if __name__ == "__main__":
    main()
