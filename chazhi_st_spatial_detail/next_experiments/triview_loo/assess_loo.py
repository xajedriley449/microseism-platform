"""Independently verify and score four held-out XYZ projection experiments."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import gammaln


HERE = Path(__file__).resolve().parent
COMMON = HERE.parent / "triview_transfer"
sys.path.insert(0, str(COMMON))
from score_fold import independent_pair, keys_equal


THRESHOLDS = {"6306": 10_000.0, "1208": 10_000.0, "7303": 5_000.0, "7304": 5_000.0}
REQUIRED = ("reference_3d", "stat_joint", "xy_only", "xz_only", "yz_only", "triview")
PROFILE_ARMS = ("tri_xy_anchor", "tri_xy_half")
CNN_ARMS = ("xy_cnn", "xz_cnn", "yz_cnn", "triview_cnn")
BALANCING_EXPERTS = ("xy_only", "xz_only", "yz_only", "triview")
LOSSES = ("xyz_nll", "xy_nll", "xz_nll", "yz_nll", "z_nll")
COMPOSITE = "donor_objective_nll"
BUDGETS = ("hit_1", "hit_2p5", "hit_5", "hit_10")
METRICS = (*LOSSES, COMPOSITE, *BUDGETS)
SMALL_WORSENING = .02
LAGS = np.arange(8, 1, -1, dtype="timedelta64[D]")


def study_edges(edges):
    first, last = edges[[0, -1]]
    return first + 20 * np.arange(int(np.ceil((last - first) / 20 - 1e-12)) + 1)


def input_keys(path, threshold):
    with np.load(path, allow_pickle=False) as data:
        dates = np.asarray(data["dates"], dtype="datetime64[D]")
        eligible, known = data["eligible"].astype(bool), data["known"].astype(bool)
        if (eligible.shape != dates.shape or known.ndim != 2 or known.shape[0] != len(dates)
                or np.isnat(dates).any() or np.any(np.diff(dates) <= np.timedelta64(0, "D"))):
            raise ValueError(f"Invalid target date or H7 flag support in {path}")
        antecedents = dates[:, None] - LAGS[None]
        indices = np.searchsorted(dates, antecedents).clip(max=len(dates) - 1)
        window = known[indices] & (dates[indices] == antecedents)[..., None]
        scoreable = eligible & window.any(axis=(1, 2))
        event_day = np.asarray(data["event_day"], dtype=int)
        energy = np.asarray(data["event_energy"], dtype=float)
        mask = (energy >= threshold) & scoreable[event_day]
        xyz = np.asarray(data["event_xyz"], dtype=float)[mask]
        axes = tuple(study_edges(data[f"edges_{axis}"]) for axis in "xyz")
        cells = []
        for axis, edge in zip(xyz.T, axes, strict=True):
            if np.any(~np.isfinite(axis) | (axis < edge[0]) | (axis > edge[-1])):
                raise ValueError(f"Qualifying target event lies beyond the 20 m scoring grid in {path}")
            cells.append(np.searchsorted(edge, axis, side="right").clip(1, len(edge) - 1) - 1)
        events = pd.DataFrame({"date": dates[event_day[mask]].astype(str), "event_id": data["event_id"][mask].astype(str),
                               "ix": cells[0], "iy": cells[1], "iz": cells[2]})
    kept = dates[scoreable].astype(str)
    counts = events.groupby("date").size().reindex(kept, fill_value=0).to_numpy()
    days = pd.DataFrame({"date": kept, "events": counts,
                         "history_known_days": window[scoreable].any(axis=2).sum(axis=1),
                         "history_fully_known": window[scoreable].all(axis=(1, 2))})
    details = {"archive_days": len(dates), "eligible_before_history_gate": int(eligible.sum()),
               "scoreable_days_after_history_gate": len(kept), "grid_shape_xyz": "×".join(str(len(edge) - 1) for edge in axes)}
    return days, events, details


def read_scores(folder):
    types = {"date": str, "event_id": str, "model": str}
    return tuple(pd.read_csv(folder / name, dtype=types) for name in ("day_scores.csv", "event_scores.csv"))


def score_frames(folder, cnn_folder=None):
    daily, events = read_scores(folder)
    if cnn_folder is not None:
        cnn_daily, cnn_events = read_scores(cnn_folder)
        if set(cnn_daily.model) != set(CNN_ARMS) or set(cnn_events.model) != set(CNN_ARMS):
            raise ValueError(f"{cnn_folder} does not have the four matched CNN arms")
        daily = pd.concat([daily, cnn_daily], ignore_index=True)
        events = pd.concat([events, cnn_events], ignore_index=True)
    if not {"date", "model", "events", "expected_count", "history_known_days"}.issubset(daily):
        raise ValueError(f"Incomplete daily score schema in {folder}")
    if not {"date", "event_id", "model", *LOSSES, *BUDGETS}.issubset(events):
        raise ValueError(f"Incomplete event score schema in {folder}")
    if daily.duplicated(["model", "date"]).any() or events.duplicated(["model", "date", "event_id"]).any():
        raise ValueError(f"Repeated forecast-score keys in {folder}")
    arms = tuple(dict.fromkeys(daily.model))
    if not set(REQUIRED).issubset(arms) or set(events.model) != set(arms):
        raise ValueError(f"Expected all mandatory arms with equivalent event support in {folder}, received {arms}")
    losses = events[list(LOSSES)].to_numpy(float)
    if not np.isfinite(losses).all() or np.any(losses < -1e-8):
        raise ValueError(f"Invalid log loss in {folder}")
    if not events[list(BUDGETS)].isin([0, 1]).all().all() or (np.diff(events[list(BUDGETS)].to_numpy(int), axis=1) < 0).any():
        raise ValueError(f"Volume budgets are invalid or nonnested in {folder}")
    events[COMPOSITE] = .4 * events.xyz_nll + .2 * (events.xy_nll + events.xz_nll + events.yz_nll)
    return daily, events, arms


def verify(site, daily, events, arms, input_path):
    expected_days, expected_events, details = input_keys(input_path, THRESHOLDS[site])
    actual = daily.loc[daily.model.eq("reference_3d")]
    count = actual[["date", "expected_count"]]
    means = daily.expected_count.to_numpy(float)
    if not np.isfinite(means).all() or np.any(means < 0):
        raise ValueError(f"{site} has an invalid expected count")
    if "count_nll" in daily:
        actual_counts = daily.events.to_numpy(int)
        log_mean = np.log(means, where=means > 0, out=np.zeros_like(means))
        if np.any((means == 0) & (actual_counts > 0)):
            raise ValueError(f"{site} assigns zero count risk on an event date")
        np.testing.assert_allclose(daily.count_nll, means - actual_counts * log_mean + gammaln(actual_counts + 1),
                                   atol=1e-9, rtol=0)
    if "volume_through_pct" in events:
        n_cells = np.prod([int(n) for n in details["grid_shape_xyz"].split("×")])
        rank = events.volume_through_pct.to_numpy(float) * n_cells / 100 - 1
        rounded = np.rint(rank).astype(np.int64)
        if np.any((rounded < 0) | (rounded >= n_cells)) or not np.allclose(rank, rounded, atol=1e-7, rtol=0):
            raise ValueError(f"{site} reports invalid ranked volume")
        for budget, frac in zip(BUDGETS, (.01, .025, .05, .1), strict=True):
            if not np.array_equal(events[budget].to_numpy(bool), rounded / n_cells < frac):
                raise ValueError(f"{site} disagrees with its declared cell-overlap budget in {budget}")
    days = ["date", "events", "history_known_days"]
    if "history_fully_known" in daily:
        days.append("history_fully_known")
    keys = ["date", "event_id", *(index for index in ("ix", "iy", "iz") if index in events)]
    for arm in arms:
        subset = daily.loc[daily.model.eq(arm)]
        keys_equal(subset, expected_days, days, f"{site}/{arm} held dates, H7 counts and observations")
        frame = events.loc[events.model.eq(arm)]
        keys_equal(frame, expected_events, keys, f"{site}/{arm} independent XYZ event and date keys")
        if arm in (*REQUIRED, *CNN_ARMS, *PROFILE_ARMS, "tri_balanced", "tri_bounded"):
            keys_equal(count, subset, ["date", "expected_count"], f"{site}/{arm} fixed head expected counts")
    for upper, lower in (("xyz_nll", "xy_nll"), ("xyz_nll", "xz_nll"), ("xyz_nll", "yz_nll"),
                         ("xz_nll", "z_nll"), ("yz_nll", "z_nll")):
        if np.any(events[lower].to_numpy() > events[upper].to_numpy() + 1e-6):
            raise ValueError(f"{site} reported event probabilities disagree with marginalization ({upper}, {lower})")
    profiles = set(PROFILE_ARMS).intersection(arms)
    if profiles:
        if profiles != set(PROFILE_ARMS):
            raise ValueError(f"{site} exported only one member of the fixed XY profile pair")
        supports = {arm: frame.set_index(["date", "event_id"]).sort_index()
                    for arm, frame in events.groupby("model", sort=False)}
        xy, tri = supports["xy_only"], supports["triview"]
        anchor, half = (supports[arm] for arm in PROFILE_ARMS)
        for profile in (anchor, half):
            np.testing.assert_allclose(profile.xy_nll, xy.xy_nll, rtol=0, atol=2e-6)
        np.testing.assert_allclose(anchor.xyz_nll, tri.xyz_nll - tri.xy_nll + xy.xy_nll, rtol=0, atol=2e-6)
        expected_half = -np.logaddexp(-xy[list(LOSSES)], -anchor[list(LOSSES)]) + np.log(2)
        np.testing.assert_allclose(half[list(LOSSES)], expected_half, rtol=0, atol=2e-6)
    if "tri_bounded" in arms:
        point = events.pivot(index=["date", "event_id"], columns="model", values=["xyz_nll", "xy_nll"])
        mix = -np.logaddexp(-point.xs("triview", axis=1, level="model"),
                           -point.xs("xz_only", axis=1, level="model")) + np.log(2)
        bounded = point.xs("tri_bounded", axis=1, level="model")
        xy_baseline = point.xs("xy_only", axis=1, level="model").xy_nll
        np.testing.assert_allclose(bounded.xyz_nll - bounded.xy_nll,
                                   mix.xyz_nll - mix.xy_nll, rtol=0, atol=2e-6)
        lower = np.minimum(mix.xy_nll, xy_baseline) - 2e-6
        upper = np.maximum(mix.xy_nll, xy_baseline) + 2e-6
        if ((bounded.xy_nll < lower) | (bounded.xy_nll > upper)).any():
            raise ValueError(f"{site} bounded risk is outside the interpolation's horizontal mass interval")
    return {"site": site, "threshold_j": THRESHOLDS[site], "event_keys_verified": True,
            "voxel_indices_exported": len(keys) == 5, "marginal_probability_order_verified": True,
            "test_start": expected_days.date.iloc[0], "test_end": expected_days.date.iloc[-1],
            "scored_events": len(expected_events), "positive_days": int(expected_days.events.gt(0).sum()),
            "both_bands_complete_days": int(expected_days.history_fully_known.sum()),
            "ranked_volume_budgets_verified": "volume_through_pct" in events,
            "fixed_xy_profile_checked": bool(profiles), "bounded_xy_profile_checked": "tri_bounded" in arms,
            **details}


def verify_fit(site, folder, input_path, audit):
    manifest = folder / "fit.json"
    if not manifest.is_file():
        return
    fit = json.loads(manifest.read_text(encoding="utf-8"))
    scope, sources = fit["scope"], set(fit["sources"])
    if fit["target"] != site or sorted(fit["history_lags_days"]) != list(range(2, 9)):
        raise ValueError(f"{site} fit manifest has inconsistent target or history lags")
    if fit["threshold_j"] != THRESHOLDS[site] or fit["test_days"] != audit["scoreable_days_after_history_gate"]:
        raise ValueError(f"{site} fit manifest has inconsistent outcome threshold or test dates")
    donors = set(THRESHOLDS) - {site}
    cutoff = fit.get("exclusive_archive_launch_guard")
    if scope == "whole_face":
        if sources != donors or cutoff is not None:
            raise ValueError(f"{site} fit manifest does not isolate the held-out workface")
    elif scope == "archive_forward":
        expected = (pd.Timestamp(audit["test_start"]) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        if cutoff != expected:
            raise ValueError(f"{site} archive-forward date guard does not match independent support")
        available = set()
        for donor in donors:
            donor_days, _, _ = input_keys(input_path.parent / f"{donor}.npz", THRESHOLDS[donor])
            if (donor_days.date.lt(cutoff) & donor_days.events.gt(0)).any():
                available.add(donor)
        if sources != available:
            raise ValueError(f"{site} archive-forward fit manifest has inconsistent donors")
    else:
        raise ValueError(f"Unknown fold scope {scope}")
    audit.update(fit_scope=scope, manifest_donors="|".join(sorted(sources)),
                 manifest_exclusive_archive_date=cutoff, fit_manifest_verified=True)


def verify_cnn_fit(site, folder, audit):
    fit = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    donors = set(THRESHOLDS) - {site}
    if audit.get("fit_scope") != "whole_face" or fit["target"] != site or set(fit["sources"]) != donors:
        raise ValueError(f"{site} CNN does not share the audited whole-face source support")
    if set(fit["source_validation_first_date"]) != donors:
        raise ValueError(f"{site} CNN validation does not cover all donors")
    trials = pd.DataFrame(fit["trials"])
    if (set(trials.model) != set(CNN_ARMS) or set(trials.outer_target) != {site}
            or not all(set(values) == donors for values in trials.donors)):
        raise ValueError(f"{site} CNN trial roles do not isolate the held-out target")
    seeds = trials.groupby("model").seed.apply(frozenset)
    if seeds.nunique() != 1 or trials.duplicated(["model", "seed"]).any():
        raise ValueError(f"{site} CNN trial seeds do not match across view arms")
    audit.update(cnn_fit_verified=True, cnn_seeds=len(seeds.iloc[0]))


def verify_balanced(site, folder, events, audit):
    fit = json.loads((folder / "balanced_fit.json").read_text(encoding="utf-8"))
    experts = tuple(fit.get("experts", BALANCING_EXPERTS))
    weights = np.asarray(fit["weights"], dtype=float)
    if experts != BALANCING_EXPERTS or weights.shape != (len(experts),) or np.any(weights < 0):
        raise ValueError(f"{site} has invalid multi-view balancing weights or experts")
    np.testing.assert_allclose(weights.sum(), 1.0, rtol=0, atol=1e-8)
    source = fit["source"]
    if len(audit.get("manifest_donors", "").split("|")) == 1:
        if "fixed" not in source or not np.allclose(weights, [.15, .25, .15, .45]):
            raise ValueError(f"{site} one-donor balancing branch must use predeclared fixed weights")
    elif "Out-of-fold donor" not in source:
        raise ValueError(f"{site} balancing manifest lacks held-donor selection")
    probabilities = {}
    for arm in (*experts, "tri_balanced"):
        scores = events.loc[events.model.eq(arm)].sort_values(["date", "event_id"])
        probabilities[arm] = np.exp(-scores[list(LOSSES)].to_numpy(float))
    expected = sum(weight * probabilities[expert] for expert, weight in zip(experts, weights, strict=True))
    np.testing.assert_allclose(probabilities["tri_balanced"], expected, rtol=1e-6, atol=1e-10)
    audit.update(balanced_weights_verified=True, balanced_weight_provenance=source)
    return dict(zip(experts, weights, strict=True))


def verify_examples(site, folder, input_path, daily, events, arms, balancing=None):
    cases = sorted((folder / "cases").glob("*.npz"))
    if not cases:
        return []
    kept = daily.loc[daily.model.eq("reference_3d"), "date"].sort_values().to_numpy()
    expected_dates = kept[np.rint((len(kept) - 1) * np.array([.15, .5, .85])).astype(int)]
    if [case.stem for case in cases] != list(expected_dates):
        raise ValueError(f"{site} saved cases disagree with the predeclared score-calendar quantiles")
    rows = []
    with np.load(input_path, allow_pickle=False) as raw:
        dates = raw["dates"].astype("datetime64[D]")
        known = raw["known"].astype(bool)
        event_id, event_day, energy, xyz = (raw[k] for k in ("event_id", "event_day", "event_energy", "event_xyz"))
        axes = [study_edges(raw[f"edges_{axis}"]) for axis in "xyz"]
    for case in cases:
        with np.load(case, allow_pickle=False) as artifact:
            date = np.datetime64(case.stem, "D")
            if str(artifact["date"].item()) != case.stem:
                raise ValueError(f"{site} case {case.name} has an incorrect issue date")
            for axis, edge in zip("xyz", axes, strict=True):
                np.testing.assert_array_equal(artifact[f"edges_{axis}"], edge)
            truth = (dates[event_day] == date) & (energy >= THRESHOLDS[site])
            np.testing.assert_array_equal(artifact["obs_id"], event_id[truth])
            np.testing.assert_allclose(artifact["obs_xyz"], xyz[truth], atol=1e-10, rtol=0)
            ages = (date - dates[event_day]).astype(int)
            bands = (energy >= THRESHOLDS[site]).astype(int)
            admissible = (ages >= 2) & (ages <= 8) & (energy >= 100) & known[event_day, bands]
            cols = list("xyz")
            keys_equal(pd.DataFrame(artifact["past_xyz"], columns=cols), pd.DataFrame(xyz[admissible], columns=cols),
                       cols, f"{site}/{case.stem} displayed D−8..D−2 history")
            if set(PROFILE_ARMS).issubset(arms):
                xy, tri = artifact["xy_only"], artifact["triview"]
                base_xy, tri_xy = (field.sum(axis=2, keepdims=True, dtype=float) for field in (xy, tri))
                anchor, half = (artifact[arm] for arm in PROFILE_ARMS)
                np.testing.assert_allclose(anchor, tri * (base_xy / tri_xy), rtol=2e-6, atol=1e-10)
                np.testing.assert_allclose(half, .5 * (xy + anchor), rtol=2e-6, atol=1e-10)
                for profile in (anchor, half):
                    np.testing.assert_allclose(profile.sum(axis=2, keepdims=True, dtype=float),
                                               base_xy, rtol=2e-6, atol=1e-10)
            if balancing is not None:
                expected = sum(weight * artifact[expert] for expert, weight in balancing.items())
                np.testing.assert_allclose(artifact["tri_balanced"], expected, rtol=2e-6, atol=1e-10)
            if "tri_bounded" in arms:
                base_xy = artifact["xy_only"].sum(axis=2, keepdims=True, dtype=float)
                mix = .5 * (artifact["triview"].astype(float) + artifact["xz_only"])
                mix_xy = mix.sum(axis=2, keepdims=True)
                tv = .5 * np.abs(mix_xy - base_xy).sum()
                share = min(1., .02 / tv) if tv > 0 else 1.
                expected_xy = base_xy + share * (mix_xy - base_xy)
                bounded = artifact["tri_bounded"]
                np.testing.assert_allclose(bounded, mix * (expected_xy / mix_xy), rtol=2e-6, atol=1e-10)
                if .5 * np.abs(bounded.sum(axis=2, keepdims=True, dtype=float) - base_xy).sum() > .02000001:
                    raise ValueError(f"{site} case {case.name} violates the 2 percentage-point XY TV budget")
            for arm in arms:
                if arm not in artifact:
                    if arm in CNN_ARMS:
                        continue
                    raise ValueError(f"{site} case {case.name} lacks required field {arm}")
                mass = artifact[arm]
                if mass.shape != tuple(len(axis) - 1 for axis in axes) or np.any(mass < 0):
                    raise ValueError(f"{site} case {case.name} has invalid field {arm}")
                np.testing.assert_allclose(mass.sum(dtype=float), 1.0, rtol=0, atol=2e-6)
                frame = events.loc[events.model.eq(arm) & events.date.eq(case.stem)].set_index("event_id")
                if truth.any() and {"ix", "iy", "iz"}.issubset(frame):
                    ix, iy, iz = frame.loc[event_id[truth], ["ix", "iy", "iz"]].to_numpy(int).T
                    expected = np.column_stack([mass[ix, iy, iz], mass.sum(axis=2)[ix, iy],
                                                mass.sum(axis=1)[ix, iz], mass.sum(axis=0)[iy, iz],
                                                mass.sum(axis=(0, 1))[iz]])
                    computed = frame.loc[event_id[truth], list(LOSSES)].to_numpy(float)
                    np.testing.assert_allclose(-np.log(expected), computed, rtol=0, atol=5e-5)
                rows.append({"site": site, "date": case.stem, "model": arm, "events": int(truth.sum()),
                             "visible_history_events": int(admissible.sum()), "case_fields_verified": True})
    return rows


def summarize(site, daily, events, arms):
    macro = events.groupby(["model", "date"], as_index=False)[list(METRICS)].mean()
    rows = []
    for arm in arms:
        days = daily.loc[daily.model.eq(arm)]
        points = events.loc[events.model.eq(arm)]
        means = macro.loc[macro.model.eq(arm)]
        rows.append({"site": site, "model": arm, "threshold_j": THRESHOLDS[site], "scored_days": len(days),
                     "positive_days": len(means), "events": len(points),
                     **{loss: points[loss].mean() for loss in (*LOSSES, COMPOSITE)},
                     **{loss + "_macro_day": means[loss].mean() for loss in (*LOSSES, COMPOSITE)},
                     **{key: int(points[key].sum()) for key in BUDGETS},
                     **{key + "_rate": points[key].mean() for key in BUDGETS}})
    return rows, macro


def comparisons(site, daily, events, macro, arms):
    start, end = pd.Timestamp(daily.date.min()), pd.Timestamp(daily.date.max())
    ordered = [*REQUIRED, *(name for name in arms if name not in REQUIRED)]
    rows = []
    for unit, frame, keys in (("event", events, ["date", "event_id"]), ("positive_day", macro, ["date"])):
        grouped = {model: part.sort_values(keys, ignore_index=True) for model, part in frame.groupby("model", sort=False)}
        for ref, arm in combinations(ordered, 2):
            base, alternative = grouped[ref], grouped[arm]
            pd.testing.assert_frame_equal(base[keys], alternative[keys])
            for metric in METRICS:
                delta, lower, upper, blocks, status = independent_pair(base, alternative, metric, start, end, unit)
                lower_better = metric in (*LOSSES, COMPOSITE)
                if lower_better:
                    substantial = "improved" if upper < 0 else "worsened" if lower > 0 else "crosses_zero_or_sparse"
                else:
                    substantial = "improved" if lower > 0 else "worsened" if upper < 0 else "crosses_zero_or_sparse"
                rows.append({"site": site, "threshold_j": THRESHOLDS[site], "unit": unit, "comparison": arm,
                             "reference": ref, "metric": metric, "n": len(base), "delta": delta,
                             "q025": lower, "q975": upper, "blocks": blocks, "status": status, "direction": substantial,
                             "descriptive_small_worsening_le_0p02_nat_event": lower_better and unit == "event"
                             and bool(1e-12 < delta <= SMALL_WORSENING + 1e-12)})
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=HERE / "inputs")
    parser.add_argument("--fits", type=Path, default=HERE / "fits")
    parser.add_argument("--cnn-fits", type=Path, help="Optional whole-workface CNN scores staged separately.")
    parser.add_argument("--output", type=Path, default=HERE / "assessment")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    complete = [site for site in THRESHOLDS if (args.fits / site / "event_scores.csv").is_file()
                and (args.fits / site / "day_scores.csv").is_file()]
    if args.cnn_fits is not None:
        complete = [site for site in complete if all((args.cnn_fits / site / name).is_file()
                    for name in ("event_scores.csv", "day_scores.csv", "fit.json"))]
    if not complete or (not args.partial and len(complete) != len(THRESHOLDS)):
        raise FileNotFoundError(f"Expected four completed score folders in {args.fits}. Available: {complete}")
    args.output.mkdir(parents=True, exist_ok=True)
    audits, scores, pairs, examples = [], [], [], []
    for site in complete:
        folder, input_path = args.fits / site, args.inputs / f"{site}.npz"
        cnn = args.cnn_fits / site if args.cnn_fits is not None else None
        daily, events, arms = score_frames(folder, cnn)
        audit = verify(site, daily, events, arms, input_path)
        verify_fit(site, folder, input_path, audit)
        if cnn is not None:
            verify_cnn_fit(site, cnn, audit)
        balancing = verify_balanced(site, folder, events, audit) if "tri_balanced" in arms else None
        examples.extend(verify_examples(site, folder, input_path, daily, events, arms, balancing))
        audits.append(audit)
        results, macro = summarize(site, daily, events, arms)
        scores.extend(results)
        pairs.extend(comparisons(site, daily, events, macro, arms))
    pd.DataFrame(scores).to_csv(args.output / "summary.csv", index=False)
    table = pd.DataFrame(pairs)
    table.to_csv(args.output / "paired_14d.csv", index=False)
    pd.DataFrame(audits).to_csv(args.output / "support_audit.csv", index=False)
    if examples:
        pd.DataFrame(examples).to_csv(args.output / "case_audit.csv", index=False)
    headline = table.loc[table.unit.eq("event") & table.metric.eq("xyz_nll") & table.comparison.str.startswith("triview")]
    headline.to_csv(args.output / "xyz_primary_contrasts.csv", index=False)
    profiles = table.loc[table.unit.eq("event") & table.metric.eq("xyz_nll")
                         & table.comparison.isin((*PROFILE_ARMS, "tri_balanced", "tri_bounded"))]
    if not profiles.empty:
        profiles.to_csv(args.output / "xyz_profile_contrasts.csv", index=False)
    cnn = table.loc[table.unit.eq("event") & table.metric.eq("xyz_nll") & table.comparison.isin(CNN_ARMS)]
    if not cnn.empty:
        cnn.to_csv(args.output / "xyz_cnn_contrasts.csv", index=False)
    metadata = {"folds": complete, "source_selection": "Score frozen donor-fitted predictions; target scores never select a model.",
                "history": "Evaluation on eligible issue dates with at least one available lag-band observation in D−8..D−2.",
                "spatial_grid": "20 m local XYZ cells. Source NPZ edge origin is retained, with upper edge rounded up.",
                "orientation": "Comparison minus reference. NLL lower and hits higher are better.",
                "intervals": "Paired fixed 14-calendar-day blocks, anchored to first evaluated date; 5000 resamples per fold. Intervals are unadjusted for multiple comparisons.",
                "descriptive_only": "Positive NLL deltas at or below 0.02 nat/event are flagged descriptively. No equivalence inference.",
                "primary": "XYZ event-weighted NLL differences. Marginal NLLs, volume-hit budgets and positive-day macros are supplemental.",
                "donor_selection_metric": "0.4 XYZ plus 0.2 each for XY, XZ and YZ event NLL. Weighted objective is tabulated for completeness.",
                "pooling": "Each face has a fixed label threshold and its own coordinate grid. Do not pool location NLL across axes or faces."}
    (args.output / "assessment_protocol.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(headline[["site", "reference", "comparison", "delta", "q025", "q975"]].round(4).to_string(index=False))
    print(f"Assessed {len(complete)} held-out faces in {args.output}")


if __name__ == "__main__":
    main()
