"""Pair the historical count, location, and joint forecasts on verified release keys."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import gammaln


OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parent
ARCHIVE = WORKSPACE / "chazhi_st_event_process/results/v5_end_to_end"
SITES = ("6306", "1208")
COUNT_REF = {"6306": "HM_D2", "1208": "H0_thesis"}
SPACE_REF = {"6306": "T_D2", "1208": "XYZ_thesis"}
MAX_SAMPLE = {("6306", "common"): (254, 137), ("6306", "report_assisted"): (313, 139),
              ("1208", "common"): (120, 105), ("1208", "zero_stress_57"): (57, 0),
              ("1208", "zero_stress_56"): (56, 0)}
COUNT_KEYS = ["site", "cohort", "method", "date"]
SPACE_KEYS = COUNT_KEYS + ["event_id"]
IDENTITY = ["source_row", "ix", "iy", "iz", "voxel_volume_m3"]


def read(path):
    return pd.read_csv(path, dtype={"site": str, "event_id": str})


def poisson_nll(mu, n):
    return mu - n * np.log(mu) + gammaln(n + 1.0)


def old_counts(site, daily):
    reference = "T_D2_refit_HM" if site == "6306" else "XYZ_MS_HM"
    ref_name = "HM_D2" if site == "6306" else "HM_archive"
    method_map = {reference: ref_name, "own_raw_dynamic": "route3", "own_history9": "History9",
                  "own_unscaled": "route3_unscaled", "own_advance_recent": "route3_advance_recent",
                  "matched_kde_stat": "prior_stat_count"}
    hist = daily[daily.method.isin(method_map)].copy()
    hist["method"] = hist.method.map(method_map)
    return hist.rename(columns={"mu_cd": "mu"})[COUNT_KEYS + ["n_cd", "mu"]]


def paper_counts(site, truth):
    if site == "6306":
        table = read(WORKSPACE / "chazhi_6306_new6/results/new6_hm_scale_calibration_v1/daily_predictions.csv")
        table = table.rename(columns={"catalog_count": "n_cd"})
        names = {"HM": "HM_thesis_D0", "HM_scaled": "HM_thesis_D0_scaled"}
    else:
        table = read(WORKSPACE / "chazhi_1208_new6/results/new6_count_heads_v1/daily_predictions.csv")
        names = {"H0": "H0_thesis"}
        # Include a validation-only common scale as a sensitivity; the thesis uses raw H0.
        h0 = table[table.method == "H0"].groupby(["split", "date"], as_index=False).agg(
            mu=("mu", "mean"), n_cd=("n_cd", "first"),
        )
        val = h0[h0.split == "validation"]
        h0["mu"] *= val.n_cd.sum() / val.mu.sum()
        h0["method"] = "H0_validation_scaled"
        table = pd.concat([table, h0], ignore_index=True)
        names["H0_validation_scaled"] = "H0_validation_scaled"
    source = table[(table.split == "evaluation") & table.method.isin(names)].copy()
    if source.groupby(["date", "method"]).n_cd.nunique().max() != 1:
        raise ValueError(f"Paper count labels differ across seeds for {site}")
    grouped = source.groupby(["date", "method"], as_index=False).agg(mu=("mu", "mean"), n_cd=("n_cd", "first"))
    grouped["method"] = grouped.method.map(names)
    joined = grouped.merge(truth, on="date", suffixes=("", "_truth"))
    if not np.array_equal(joined.n_cd, joined.n_cd_truth):
        raise ValueError(f"Paper and replay counts differ in {site}")
    return joined[COUNT_KEYS + ["n_cd", "mu"]]


def old_spaces(site, events):
    method_map = {"own_raw_dynamic": "route3", "own_rawJ": "route3_rawJ",
                  "ConvGRU_two_band_HM": "ConvGRU_2band", "ConvGRU_four_band_HM": "ConvGRU_4band",
                  "matched_kde_stat": "KDE_matched", "T_D2_refit_HM": "T_D2", "XYZ_MS_HM": "XYZ_MS",
                  "mix_fs_stat": "KDE_multi_scale", "recent_shift_stat": "KDE_recent_shift"}
    source = events[events.method.isin(method_map)].copy()
    source["method"] = source.method.map(method_map)
    return source[SPACE_KEYS + IDENTITY + ["mass_nll", "hit_1", "hit_2p5"]]


def paper_spaces(site, events):
    if site == "6306":
        path = WORKSPACE / "chazhi_6306_new6/results/new6_thesis_budget_coverage_v1/event_metrics.csv"
        table = read(path)
        table = table[(table.split == "evaluation") & (table.method == "T") & (table.view == "XYZ")]
        assert not table.duplicated(["date", "event_id", "budget"]).any()
        lookup = table[table.budget == 0.01][["date", "event_id", "source_row", "density_nll", "hit"]].rename(
            columns={"hit": "hit_1"},
        ).merge(table[table.budget == 0.025][["date", "event_id", "hit"]].rename(columns={"hit": "hit_2p5"}),
                on=["date", "event_id"], validate="one_to_one")
        out = events.merge(lookup, on=["date", "event_id", "source_row"], validate="many_to_one")
        out["mass_nll"] = out.density_nll - np.log(out.voxel_volume_m3)
        out["method"] = "T_thesis_D0"
    else:
        path = OUT / "reference_1208_spatial.csv"
        if not path.is_file():
            return pd.DataFrame(columns=SPACE_KEYS + IDENTITY + ["mass_nll", "hit_1", "hit_2p5"])
        replay = read(path).drop(columns="site")
        replay["method"] = replay.method.replace({"XYZ": "XYZ_thesis", "XYZ_MS": "XYZ_MS_replayed"})
        out = events.merge(replay, on=["date", "event_id"] + IDENTITY, validate="one_to_many")
    return out[SPACE_KEYS + IDENTITY + ["mass_nll", "hit_1", "hit_2p5"]]


def load_frozen():
    counts, spaces, all_truths, event_truths = [], [], [], []
    for site in SITES:
        daily = read(ARCHIVE / site / "all_daily.csv")
        events = read(ARCHIVE / site / "event_scores.csv")
        for cohort, (expected_days, expected_events) in MAX_SAMPLE.items():
            if cohort[0] != site:
                continue
            name = cohort[1]
            part = daily[daily.cohort == name]
            if part.groupby("date").n_cd.nunique().max() != 1:
                raise ValueError(f"Disagreement about frozen observed counts: {site}/{name}")
            small = events[(events.cohort == name) & (events.method == "own_raw_dynamic")]
            truth = part.drop_duplicates("date")[["site", "cohort", "date", "n_cd", "factorial_correction"]]
            if (len(truth), int(truth.n_cd.sum()), len(small)) != (expected_days, expected_events, expected_events):
                raise ValueError(f"Frozen sample dimensions are different: {site}/{name}")
            all_truths.append(truth)
            if expected_events:
                event_truths.append(small[["site", "cohort", "date", "event_id"] + IDENTITY])
            counts.append(old_counts(site, part))
            if expected_events:
                count_truth = truth.drop(columns="factorial_correction")
                event_truth = event_truths[-1]
                counts.append(paper_counts(site, count_truth))
                spaces.append(old_spaces(site, events[events.cohort == name]))
                paper = paper_spaces(site, event_truth)
                if not paper.empty:
                    spaces.append(paper)
    return pd.concat(counts), pd.concat(spaces), pd.concat(all_truths), pd.concat(event_truths)


def add_new(counts, spaces, truths, events, count_path, space_path):
    if count_path.is_file():
        forecast = read(count_path).rename(columns={"window": "cohort"})
        joined = forecast[COUNT_KEYS + ["n_cd", "mu"]].merge(
            truths.drop(columns="factorial_correction"), on=["site", "cohort", "date"],
            suffixes=("", "_truth"), validate="many_to_one",
        )
        if len(joined) != len(forecast) or not np.array_equal(joined.n_cd, joined.n_cd_truth):
            raise ValueError("ETAS count keys disagree with canonical labels")
        counts = pd.concat([counts, joined.drop(columns="n_cd_truth")])
    if space_path.is_file():
        prediction = read(space_path)
        columns = SPACE_KEYS + IDENTITY + ["mass_nll", "hit_1", "hit_2p5"]
        joined = prediction[columns].merge(events, on=["site", "cohort", "date", "event_id"] + IDENTITY,
                                          validate="many_to_one")
        if len(joined) != len(prediction):
            raise ValueError("ETAS spatial keys or exact geometry disagree with canonical labels")
        spaces = pd.concat([spaces, joined])
    if counts.duplicated(COUNT_KEYS).any() or spaces.duplicated(SPACE_KEYS).any():
        raise ValueError("Duplicate model prediction key")
    if (counts.mu <= 0).any() or not np.isfinite(counts.mu.to_numpy()).all():
        raise ValueError("Invalid mean count forecast")
    if (spaces.mass_nll < 0).any() or not np.isfinite(spaces.mass_nll.to_numpy()).all():
        raise ValueError("Invalid event probability mass forecast")
    counts["nll"] = poisson_nll(counts.mu, counts.n_cd)
    counts["abs_error"] = (counts.mu - counts.n_cd).abs()
    counts["p_ge1_poisson"] = -np.expm1(-counts.mu)
    counts["brier_ge1_poisson"] = (counts.p_ge1_poisson - (counts.n_cd >= 1)) ** 2
    spaces["density_nll"] = spaces.mass_nll + np.log(spaces.voxel_volume_m3)
    return counts, spaces


def paired_blocks(dates, differences):
    index = pd.DatetimeIndex(pd.to_datetime(dates))
    offsets = (index - pd.Timestamp("1970-01-01")).days
    periods = (offsets // 14, index.to_period("M"))
    output = {}
    for name, keys in zip(("14d", "month"), periods, strict=True):
        _, inverse = np.unique(keys, return_inverse=True)
        count = np.bincount(inverse)
        output[f"blocks_{name}"] = len(count)
        if len(count) < 4:
            output[f"lower_{name}"], output[f"upper_{name}"] = np.nan, np.nan
            continue
        sums = np.bincount(inverse, weights=differences)
        picks = np.random.default_rng(1186306).integers(0, len(count), size=(5000, len(count)))
        draws = sums[picks].sum(axis=1) / count[picks].sum(axis=1)
        output[f"lower_{name}"], output[f"upper_{name}"] = np.quantile(draws, [0.025, 0.975])
    return output


def summaries(counts, spaces):
    base = ["site", "cohort", "method"]
    a = counts.groupby(base).agg(days=("date", "size"), nll=("nll", "mean"), mae=("abs_error", "mean"),
                                 brier_ge1_poisson=("brier_ge1_poisson", "mean"), observed=("n_cd", "sum"),
                                 forecast=("mu", "sum"))
    zero = counts[counts.n_cd == 0].groupby(base).mu.agg(zero_days="size", zero_average_mu="mean")
    active = counts[counts.n_cd > 0].groupby(base).nll.mean().rename("active_nll")
    b = spaces.groupby(base).agg(events=("event_id", "size"), event_days=("date", "nunique"),
                                 mass_nll=("mass_nll", "mean"), density_nll=("density_nll", "mean"),
                                 hit_1=("hit_1", "mean"), hit_2p5=("hit_2p5", "mean"),
                                 hit_1_support=("hit_1", "count"), hit_2p5_support=("hit_2p5", "count"))
    return a.join(zero).join(active), b


def compare_pairs(rows, metrics, extra_keys=()):
    results = []
    keys = ["date", *extra_keys]
    for (site, cohort), group in rows.groupby(["site", "cohort"]):
        methods = {name: members.set_index(keys) for name, members in group.groupby("method")}
        for left, right in combinations(sorted(methods), 2):
            if left.startswith(("HM", "T_", "XYZ", "H0", "History")) and not right.startswith(("HM", "T_", "XYZ", "H0", "History")):
                left, right = right, left
            joined = methods[left].join(methods[right], how="inner", lsuffix="_left", rsuffix="_right")
            for metric in metrics:
                match = joined[[f"{metric}_left", f"{metric}_right"]].dropna()
                if match.empty:
                    continue
                diff = match.iloc[:, 0].to_numpy() - match.iloc[:, 1].to_numpy()
                date_index = match.index.get_level_values("date")
                result = {"site": site, "cohort": cohort, "candidate": left, "reference": right,
                          "metric": metric, "paired": len(match), "paired_dates": date_index.nunique(),
                          "candidate_score": match.iloc[:, 0].mean(), "reference_score": match.iloc[:, 1].mean(),
                          "delta": diff.mean(), **paired_blocks(date_index, diff)}
                results.append(result)
    return pd.DataFrame(results)


def joint_forecasts(counts, spaces, truths):
    rows = []
    for (site, cohort), truth in truths.groupby(["site", "cohort"]):
        if int(truth.n_cd.sum()) == 0:
            continue
        count = counts[(counts.site == site) & (counts.cohort == cohort)]
        space = spaces[(spaces.site == site) & (spaces.cohort == cohort)]
        space_controls = ("T_thesis_D0", "KDE_multi_scale") if site == "6306" else (
            "XYZ_MS_replayed", "KDE_matched", "KDE_recent_shift", "ConvGRU_2band",
        )
        schemes = [SPACE_REF[site], "route3", *space_controls]
        schemes += sorted(method for method in space.method.unique() if method.startswith("etas"))
        count_controls = ("HM_thesis_D0_scaled",) if site == "6306" else ("HM_archive",)
        count_heads = [COUNT_REF[site], "route3", "etas_selected", *count_controls]
        for field in schemes:
            selected = space[space.method == field]
            totals = selected.groupby("date").mass_nll.agg(spatial_nll_sum="sum", predicted_events="size")
            if len(selected) != truth.n_cd.sum():
                continue
            terms = truth.merge(totals.reset_index(), how="left", on="date")
            terms[["spatial_nll_sum", "predicted_events"]] = terms[["spatial_nll_sum", "predicted_events"]].fillna(0)
            if not np.array_equal(terms.predicted_events, terms.n_cd):
                raise ValueError(f"All events must be matched by date for joint score: {site}/{cohort}/{field}")
            for head in count_heads:
                rate = count[count.method == head][["date", "nll"]]
                if len(rate) != len(terms):
                    continue
                joined = terms.merge(rate, on="date", validate="one_to_one")
                joined["method"] = head + " × " + field
                joined["joint_nll"] = joined.nll + joined.spatial_nll_sum + joined.factorial_correction
                rows.append(joined)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=Path, default=OUT / "count/daily_forecasts.csv")
    parser.add_argument("--space", type=Path, default=OUT / "spatial/event_scores.csv")
    parser.add_argument("--output", type=Path, default=OUT / "results")
    args = parser.parse_args()
    counts, spaces, truths, event_truths = load_frozen()
    counts, spaces = add_new(counts, spaces, truths, event_truths, args.count, args.space)
    a, b = summaries(counts, spaces)
    joint = joint_forecasts(counts, spaces, truths)
    args.output.mkdir(parents=True, exist_ok=True)
    tables = {"count_summary": a.reset_index(), "space_summary": b.reset_index(),
              "count_pairs": compare_pairs(counts, ["nll", "abs_error", "brier_ge1_poisson"]),
              "space_pairs": compare_pairs(spaces, ["mass_nll", "hit_1", "hit_2p5"], ["event_id"]),
              "count_forecasts": counts.sort_values(COUNT_KEYS), "event_forecasts": spaces.sort_values(SPACE_KEYS),
              "joint_forecasts": joint}
    if not joint.empty:
        tables["joint_summary"] = joint.groupby(["site", "cohort", "method"], as_index=False).agg(
            days=("date", "size"), count_nll=("nll", "mean"), space_nll_sum=("spatial_nll_sum", "mean"),
            joint_nll=("joint_nll", "mean"),
        )
        tables["joint_pairs"] = compare_pairs(joint, ["joint_nll"])
    for name, frame in tables.items():
        frame.to_csv(args.output / f"{name}.csv", index=False)
    audit = {"etas_count_loaded": args.count.is_file(), "etas_space_loaded": args.space.is_file(),
             "paper_1208_ensemble_replayed": (OUT / "reference_1208_spatial.csv").is_file(),
             "count_rows": len(counts), "space_rows": len(spaces), "joint_rows": len(joint),
             "scope": "historical replay on common verified labels; no forecast or parameter refitting"}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(audit)


if __name__ == "__main__":
    main()
