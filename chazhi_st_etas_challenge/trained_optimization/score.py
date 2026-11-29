"""Evaluate trained neural forecasts against the original and Route 3 on the frozen event keys."""

from argparse import ArgumentParser
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import compare as audit


COUNT_SOURCES = (HERE / "count/daily_forecasts.csv", HERE / "count/online/daily_forecasts.csv")


def merge_all(counts, spaces, count_truth, space_truth, count_paths, space_paths):
    a, b = [counts], [spaces]
    for path in count_paths:
        new, _ = audit.add_new(counts.iloc[:0].copy(), spaces.iloc[:0].copy(), count_truth, space_truth,
                               path, HERE / "unused_space.csv")
        a.append(new[audit.COUNT_KEYS + ["n_cd", "mu"]])
    files = []
    for path in space_paths:
        _, new = audit.add_new(counts.iloc[:0].copy(), spaces.iloc[:0].copy(), count_truth, space_truth,
                               HERE / "unused_count.csv", path)
        b.append(new[audit.SPACE_KEYS + audit.IDENTITY + ["mass_nll", "hit_1", "hit_2p5"]])
        files.append(str(path.relative_to(HERE)))
    combined = audit.add_new(pd.concat(a, ignore_index=True), pd.concat(b, ignore_index=True), count_truth, space_truth,
                             HERE / "unused_count.csv", HERE / "unused_space.csv")
    return (*combined, files)


def pair_vs_route3(table, metrics, spatial=False):
    output = []
    for (site, cohort), group in table.groupby(["site", "cohort"]):
        keys = ["date", "event_id"] if spatial else ["date"]
        ref = group[group.method == "route3"].set_index(keys)
        for method, candidate in group[group.method != "route3"].groupby("method"):
            aligned = candidate.set_index(keys).join(ref, how="inner", lsuffix="_model", rsuffix="_route3")
            for metric in metrics:
                observed = aligned[[f"{metric}_model", f"{metric}_route3"]].dropna()
                if observed.empty:
                    continue
                diff = observed.iloc[:, 0].to_numpy() - observed.iloc[:, 1].to_numpy()
                dates = observed.index.get_level_values("date")
                interval = audit.paired_blocks(dates, diff)
                output.append({"site": site, "cohort": cohort, "method": method, "metric": metric,
                               "pairs": len(diff), "model_score": observed.iloc[:, 0].mean(),
                               "route3_score": observed.iloc[:, 1].mean(), "delta": diff.mean(), **interval})
    return pd.DataFrame(output)


def score_joint(counts, spaces, truths, spatial_methods):
    rows = []
    for (site, cohort), truth in truths.groupby(["site", "cohort"]):
        if truth.n_cd.sum() == 0:
            continue
        c = counts[(counts.site == site) & (counts.cohort == cohort)]
        s = spaces[(spaces.site == site) & (spaces.cohort == cohort)]
        count_heads = [audit.COUNT_REF[site], "route3", "optimized_count_overall", "neural_adaptive", "original_mlp_count_mix"]
        space_heads = [audit.SPACE_REF[site], "route3", *sorted(spatial_methods & set(s.method))]
        for field in space_heads:
            cut = s[s.method == field].groupby("date", as_index=False).mass_nll.agg(
                spatial_sum="sum", spatial_events="size",
            )
            day = truth.merge(cut, on="date", how="left", validate="one_to_one").fillna({"spatial_sum": 0, "spatial_events": 0})
            if not np.array_equal(day.spatial_events, day.n_cd):
                continue
            for head in count_heads:
                x = c[c.method == head][["date", "nll"]]
                joined = day.merge(x, on="date", validate="one_to_one")
                if len(joined) != len(day):
                    continue
                joined["method"] = head + " × " + field
                joined["joint_nll"] = joined.nll + joined.spatial_sum + joined.factorial_correction
                rows.append(joined)
    full = pd.concat(rows, ignore_index=True)
    grouped = full.groupby(["site", "cohort", "method"], as_index=False).agg(
        days=("date", "size"), count_nll=("nll", "mean"), daily_space_nll=("spatial_sum", "mean"),
        joint_nll=("joint_nll", "mean"),
    )
    pairs = pair_vs_route3(full.assign(method=full.method.replace({"route3 × route3": "route3"})), ["joint_nll"])
    return full, grouped, pairs


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--space", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    for path in [*COUNT_SOURCES, *args.space]:
        if not path.is_file():
            raise FileNotFoundError(path)
    count_baseline, space_baseline, truth_c, truth_s = audit.load_frozen()
    counts, spaces, paths = merge_all(count_baseline, space_baseline, truth_c, truth_s, COUNT_SOURCES,
                                      [path.resolve() for path in args.space])
    new_space = set(spaces.method) - set(space_baseline.method)
    counts_summary, spaces_summary = audit.summaries(counts, spaces)
    daily, js, jp = score_joint(counts, spaces, truth_c, new_space)
    outputs = {"count_summary": counts_summary.reset_index(), "space_summary": spaces_summary.reset_index(),
               "count_vs_route3": pair_vs_route3(counts, ["nll", "abs_error", "brier_ge1_poisson"]),
               "space_vs_route3": pair_vs_route3(spaces, ["mass_nll", "hit_1", "hit_2p5"], spatial=True),
               "joint_summary": js, "joint_vs_route3": jp, "joint_daily": daily,
               "count_forecasts": counts, "space_forecasts": spaces}
    args.output.mkdir(parents=True, exist_ok=True)
    with np.errstate(invalid="ignore"):
        for name, table in outputs.items():
            table.to_csv(args.output / f"{name}.csv", index=False)
    receipt = {"count_files": [str(path.relative_to(HERE)) for path in COUNT_SOURCES],
               "spatial_files": paths, "spatial_methods": sorted(new_space), "count_rows": len(counts),
               "spatial_rows": len(spaces), "joint_rows": len(daily)}
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(receipt)


if __name__ == "__main__":
    main()
