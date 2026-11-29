"""Evaluate local bandwidths while retaining the frozen v4 KDE inputs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent.parent
RESULTS = PROJECT / "results"
KDE_PROJECT = WORKSPACE / "chazhi_st_event_process"
ANCHOR = KDE_PROJECT / "results/v4_energy_attribution"
COHORTS = WORKSPACE / "chazhi_st_release_benchmark/cohorts"
sys.path.insert(0, str(KDE_PROJECT))
sys.path.insert(0, str(ANCHOR))
sys.path.insert(0, str(PROJECT.parent))

from catalog import load_site
from frozen_v3 import load_frozen
from kernel_adaptation import rescale_frozen, scales_from_history
from replay import paired_interval
from run_attribution import canonical_index, tight_volume


SITES = ("6306", "1208")
EXPECTED = {"6306": {"validation": (119, 33), "evaluation": (254, 137)},
            "1208": {"validation": (31, 56), "evaluation": (120, 105)}}
GLOBAL = (1.0, 0.8, 1.25, 2 / 3, 1.5)
LOCAL = (0.15, 0.25, 0.35, 0.5, 0.65)
KEYS = ["date", "event_id"]
COORDS = ["ix", "iy", "iz"]
V4_PLAIN = "v4_unweighted"
V4_MARKED = "v4_marked"
RAW_ARMS = {V4_PLAIN: "unweighted", V4_MARKED: "raw_dynamic"}
COMPARISONS = (
    ("local", "global"), ("local", V4_PLAIN), ("global", V4_PLAIN),
    ("local", "locally_shuffled"), ("local_marked", "global_marked"),
    ("local_marked", V4_MARKED), ("local_marked", "T_D2_refit"),
    ("local_marked", "XYZ_MS"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_fingerprints():
    paths = [
        PROJECT / "方案.md", Path(__file__), PROJECT / "kernel_adaptation.py",
        PROJECT.parent / "replay.py", ANCHOR / "frozen_v3.py", ANCHOR / "run_attribution.py",
        COHORTS / "days.csv", COHORTS / "events.csv", COHORTS / "manifest.json",
    ]
    for name in SITES:
        paths.extend(ANCHOR / name / item for item in ("event_scores.csv", "daily_scores.csv"))
    return {path.relative_to(WORKSPACE).as_posix(): sha(path) for path in paths}


def get_site(name):
    site = load_site(name)
    frozen = load_frozen(site)
    source_by_id, _ = canonical_index(site)
    return site, frozen, source_by_id


def cohort(site, split):
    daily_indices = np.flatnonzero(site.strict & (site.split == split))
    event_days = site.times.astype(int)
    high = (site.energy_j >= 10000) & np.isin(event_days, daily_indices)
    selected = np.flatnonzero(high)
    if (len(daily_indices), len(selected)) != EXPECTED[site.name][split]:
        raise ValueError(f"Cohort changed for {site.name}/{split}")
    event_indices = {day: selected[event_days[selected] == day] for day in np.unique(event_days[selected])}
    dates = [site.dates[day].isoformat() for day in daily_indices]
    return dates, event_indices


def bandwidths(frozen):
    settings = frozen.settings["all"]
    return (settings.sigma_xy, settings.sigma_xy, settings.sigma_z)


def history(frozen, day):
    arms = frozen.day(day, tuple(RAW_ARMS.values()))
    base = arms["unweighted"].base
    ids = base.source_indices[1:]
    if np.any(frozen.site.times[ids] >= day) or np.any(frozen.site.times[ids] < day - 9):
        raise ValueError("Out-of-window history in frozen components")
    return arms, frozen.site.xyz[ids], base.weight[1:]


def select():
    validation = []
    selected = {}
    for name in SITES:
        site, frozen, _ = get_site(name)
        dates, events = cohort(site, "validation")
        widths = bandwidths(frozen)
        losses = {method: np.zeros(len(params)) for method, params in (("global", GLOBAL), ("local", LOCAL))}
        log_volume = 0.0
        for day, indices in events.items():
            arms, xyz, weights = history(frozen, day)
            base = arms["unweighted"]
            cells = site.voxels[indices]
            log_volume += sum(np.log(np.diff(axis)[cells[:, k]]).sum() for k, axis in enumerate(site.edges))
            for i, factor in enumerate(GLOBAL):
                predicted = rescale_frozen(base, site, widths, factor).at_cells(cells)
                losses["global"][i] -= np.log(predicted).sum()
            for i, alpha in enumerate(LOCAL):
                factors = scales_from_history(xyz, weights, widths, alpha)
                predicted = rescale_frozen(base, site, widths, factors).at_cells(cells)
                losses["local"][i] -= np.log(predicted).sum()
        selected[name] = {}
        event_count = sum(map(len, events.values()))
        for method, params in (("global", GLOBAL), ("local", LOCAL)):
            best_index = int(np.argmin(losses[method]))
            selected[name][method] = params[best_index]
            for i, (value, total) in enumerate(zip(params, losses[method], strict=True)):
                validation.append({"site": name, "method": method, "parameter": value, "chosen": i == best_index,
                                   "days": len(dates), "events": event_count, "mass_nll": total / event_count,
                                   "density_nll": (total + log_volume) / event_count})
        print(f"{name} validation selected {selected[name]}", flush=True)
    pd.DataFrame(validation).to_csv(RESULTS / "validation.csv", index=False)
    lock = {"selected": selected, "files": source_fingerprints()}
    (RESULTS / "selection.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def event_archive(site, events):
    source = pd.read_csv(ANCHOR / site.name / "event_scores.csv", dtype={"event_id": str})
    source = source[source["split"].eq("evaluation") & source["in_common"].eq(1)]
    method_names = {"unweighted": V4_PLAIN, "raw_dynamic": V4_MARKED}
    if site.name == "6306":
        method_names["T_D2_refit"] = "T_D2_refit"
    else:
        method_names["XYZ_MS"] = "XYZ_MS"
    expected = {str(site.event_ids[i]) for indices in events.values() for i in indices}
    frames = []
    for original, label in method_names.items():
        rows = source[source["method"].eq(original)].copy()
        if rows.duplicated(KEYS).any() or set(rows["event_id"]) != expected:
            raise ValueError(f"Archive event mismatch for {site.name}/{original}")
        frames.append(rows.assign(method=label))
    keep = [*KEYS, "source_row", *COORDS, "method", "mass_nll", "density_nll",
            "hit_1", "hit_2p5", "realized_1", "realized_2p5"]
    return pd.concat(frames, ignore_index=True)[keep].set_index(["method", "date", "event_id"])


def check_anchor(model, cells, volume, original, volume_checks):
    nll = -np.log(model.at_cells(cells))
    np.testing.assert_allclose(nll, original["mass_nll"], rtol=0, atol=1e-8)
    np.testing.assert_allclose(nll + np.log(volume), original["density_nll"], rtol=0, atol=1e-8)
    if volume_checks is not None:
        for budget, label in ((0.01, "1"), (0.025, "2p5")):
            hits, realized = volume_checks[budget]
            np.testing.assert_array_equal(hits, original[f"hit_{label}"].to_numpy(bool))
            np.testing.assert_allclose(realized, original[f"realized_{label}"], rtol=0, atol=1e-12)


def evaluation_events(site, frozen, source_by_id, parameters, events):
    archive = event_archive(site, events)
    widths = bandwidths(frozen)
    modes = (("global", "unweighted"), ("local", "unweighted"), ("global_marked", "raw_dynamic"),
             ("local_marked", "raw_dynamic"), ("locally_shuffled", "unweighted"))
    results = []
    scale_rows = []
    anchor_check_days = {list(events)[i] for i in (0, len(events) // 2, len(events) - 1)}
    for progress, (day, indices) in enumerate(events.items(), 1):
        issue = site.dates[day].isoformat()
        cells = site.voxels[indices]
        volume = np.prod([np.diff(axis)[cells[:, k]] for k, axis in enumerate(site.edges)], axis=0)
        ids = [str(site.event_ids[i]) for i in indices]
        base_rows = pd.DataFrame([source_by_id[key] for key in ids])[[*KEYS, "source_row", *COORDS]]
        base_rows[["source_row", *COORDS]] = base_rows[["source_row", *COORDS]].astype(int)
        original, xyz, weights = history(frozen, day)
        factors = scales_from_history(xyz, weights, widths, parameters["local"])
        rng = np.random.default_rng([419, int(site.name), site.dates[day].toordinal()])
        by_mode = {"global": parameters["global"], "global_marked": parameters["global"],
                   "local": factors, "local_marked": factors, "locally_shuffled": rng.permutation(factors)}
        scale_rows.append({"site": site.name, "date": issue, "history_events": len(factors),
                           "p10": np.quantile(factors, 0.1) if len(factors) else 1.0,
                           "median": np.median(factors) if len(factors) else 1.0,
                           "p90": np.quantile(factors, 0.9) if len(factors) else 1.0})
        archived_by_arm = {}
        keys = pd.MultiIndex.from_arrays([[issue] * len(ids), ids], names=KEYS)
        for arm in archive.index.get_level_values("method").unique():
            archived = archive.loc[arm].reindex(keys).reset_index()
            np.testing.assert_array_equal(archived[["source_row", *COORDS]], base_rows[["source_row", *COORDS]])
            results.append(archived.assign(method=arm))
            if arm in RAW_ARMS:
                original_model = original[RAW_ARMS[arm]]
                ranks = None
                if day in anchor_check_days:
                    ranks = tight_volume(original_model.density_field(), cells, site.edges, site.name == "6306")
                check_anchor(original_model, cells, volume, archived, ranks)
                archived_by_arm[RAW_ARMS[arm]] = archived
        for mode, base_arm in modes:
            model = rescale_frozen(original[base_arm], site, widths, by_mode[mode])
            nll = -np.log(model.at_cells(cells))
            rows = base_rows.assign(method=mode, mass_nll=nll, density_nll=nll + np.log(volume))
            if mode != "locally_shuffled":
                if model is original[base_arm]:
                    for col in ("hit_1", "hit_2p5", "realized_1", "realized_2p5"):
                        rows[col] = archived_by_arm[base_arm][col].to_numpy()
                else:
                    ranks = tight_volume(model.density_field(), cells, site.edges, site.name == "6306")
                    for budget, label in ((0.01, "1"), (0.025, "2p5")):
                        hits, realized = ranks[budget]
                        rows[f"hit_{label}"] = hits.astype(int)
                        rows[f"realized_{label}"] = realized
            results.append(rows)
        if progress % 20 == 0:
            print(f"{site.name} {progress}/{len(events)} positive days scored", flush=True)
    return pd.concat(results, ignore_index=True).assign(site=site.name), pd.DataFrame(scale_rows)


def join_counts(site, dates, events):
    scores = pd.read_csv(ANCHOR / site.name / "daily_scores.csv")
    scores = scores[scores["cohort"].eq("common") & scores["method"].eq("unweighted")].set_index("date")
    if not scores.index.is_unique or set(scores.index) != set(dates):
        raise ValueError("Archived common HM count support differs")
    base = scores.loc[dates, ["n_cd", "mu_cd", "count_nll", "factorial_correction"]]
    output = []
    for method, group in events.groupby("method", sort=True):
        by_day = group.groupby("date")["mass_nll"]
        np.testing.assert_array_equal(by_day.size().reindex(dates, fill_value=0), base["n_cd"])
        daily = base.assign(site=site.name, method=method, space_nll_sum=by_day.sum().reindex(dates, fill_value=0.0))
        daily["joint_nll"] = daily["count_nll"] + daily["space_nll_sum"] + daily["factorial_correction"]
        if method == V4_PLAIN:
            np.testing.assert_allclose(daily["joint_nll"], scores.loc[dates, "joint_nll"], rtol=0, atol=1e-8)
        output.append(daily.reset_index())
    return pd.concat(output, ignore_index=True)


def summaries(events, daily):
    out = events.groupby(["site", "method"], as_index=False).agg(
        events=("event_id", "size"), density_nll=("density_nll", "mean"),
        hit_1=("hit_1", lambda x: x.sum(min_count=1)),
        hit_2p5=("hit_2p5", lambda x: x.sum(min_count=1)),
    )
    totals = daily.groupby(["site", "method"], as_index=False).agg(days=("date", "size"), joint_nll=("joint_nll", "mean"))
    return out.merge(totals, on=["site", "method"], validate="one_to_one")


def paired(events, daily):
    records, months = [], []
    for name, by_site in events.groupby("site", sort=True):
        event_parts = {method: group.set_index(KEYS) for method, group in by_site.groupby("method")}
        day_parts = {method: group.set_index("date") for method, group in daily[daily["site"].eq(name)].groupby("method")}
        for candidate, reference in COMPARISONS:
            if reference not in event_parts:
                continue
            new, old = event_parts[candidate].align(event_parts[reference], join="left", axis=0)
            event_delta = new["density_nll"] - old["density_nll"]
            day_delta = day_parts[candidate]["joint_nll"] - day_parts[reference]["joint_nll"]
            if event_delta.isna().any() or day_delta.isna().any():
                raise ValueError("Unmatched paired scores")
            event_month = event_delta.index.get_level_values("date").str[:7]
            (event_low, event_high), blocks = paired_interval(event_delta.to_numpy(), event_month)
            (day_low, day_high), _ = paired_interval(day_delta.to_numpy(), day_delta.index.str[:7])
            record = {"site": name, "candidate": candidate, "reference": reference, "event_months": blocks,
                      "density_delta": event_delta.mean(), "density_low": event_low, "density_high": event_high,
                      "joint_delta": day_delta.mean(), "joint_low": day_low, "joint_high": day_high}
            for label in ("1", "2p5"):
                hits = new[f"hit_{label}"] - old[f"hit_{label}"]
                if hits.notna().all():
                    record[f"gained_{label}"] = int(hits.gt(0).sum())
                    record[f"lost_{label}"] = int(hits.lt(0).sum())
            records.append(record)
            monthly = event_delta.groupby(event_month).agg(["size", "mean"]).rename_axis("month").reset_index()
            months.append(monthly.assign(site=name, candidate=candidate, reference=reference))
    return pd.DataFrame(records), pd.concat(months, ignore_index=True)


def evaluate():
    lock = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    if lock["files"] != source_fingerprints():
        raise ValueError("Frozen selection inputs changed")
    all_events, all_days, all_scales = [], [], []
    for name in SITES:
        site, frozen, shared = get_site(name)
        dates, events = cohort(site, "evaluation")
        scores, scales = evaluation_events(site, frozen, shared, lock["selected"][name], events)
        daily = join_counts(site, dates, scores)
        all_events.append(scores)
        all_days.append(daily)
        all_scales.append(scales)
        print(f"{name}: exact anchor scores checked on {sum(map(len, events.values()))} events", flush=True)
    event_scores = pd.concat(all_events, ignore_index=True)
    daily_scores = pd.concat(all_days, ignore_index=True)
    pairs, months = paired(event_scores, daily_scores)
    outputs = {"event_scores": event_scores, "daily_scores": daily_scores, "pairs": pairs, "monthly": months,
               "scale_diagnostics": pd.concat(all_scales, ignore_index=True), "summary": summaries(event_scores, daily_scores)}
    for name, frame in outputs.items():
        frame.fillna("").to_csv(RESULTS / f"{name}.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "evaluate"))
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "select":
        select()
    else:
        evaluate()


if __name__ == "__main__":
    main()
