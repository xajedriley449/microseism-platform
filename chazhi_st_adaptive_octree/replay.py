"""Select and evaluate two historical catalogue intensity models."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from partitions import partition, score


PROJECT = Path(__file__).resolve().parent
WORKSPACE = PROJECT.parent
RESULTS = PROJECT / "results"
BENCHMARK = WORKSPACE / "chazhi_st_release_benchmark"
COHORTS = BENCHMARK / "cohorts"
ATTRIBUTION = WORKSPACE / "chazhi_st_event_process/results/v4_energy_attribution"
SITES = ("6306", "1208")
SCHEMES = ("regular", "octree")
PARAMETERS = (4, 8, 16, 32)
BUDGETS = (0.01, 0.025, 0.05, 0.10)
BUDGET_LABELS = ("1", "2p5", "5", "10")
JITTER_SEEDS = (317, 619, 907)
KEYS = ["site", "date", "event_id"]
INDEX_COLUMNS = ["ix", "iy", "iz"]
MATCH_COLUMNS = ["source_row", *INDEX_COLUMNS]
EVENT_COLUMNS = [*KEYS, *MATCH_COLUMNS]
COHORT_SIZE = {"6306": ((119, 33), (254, 137)), "1208": ((31, 56), (120, 105))}


@dataclass
class Mine:
    site: str
    shape: tuple
    edges: tuple
    days: pd.DataFrame
    events: pd.DataFrame
    events_by_day: dict

    def targets(self, split):
        days = self.days[self.days["split"].eq(split)].set_index("date")
        events = self.events[self.events["is_cd"].eq(1) & self.events["date"].isin(days.index)]
        expected = COHORT_SIZE[self.site][split == "evaluation"]
        if (len(days), len(events)) != expected:
            raise ValueError(f"Unexpected cohort for {self.site} {split}: {len(days)}, {len(events)}")
        daily_counts = events.groupby("date").size().reindex(days.index, fill_value=0)
        np.testing.assert_array_equal(daily_counts, days["target_cd_count"].to_numpy())
        return days, events[EVENT_COLUMNS]

    def history(self, issue):
        point_batches, weight_batches = [], []
        for lag in range(1, 10):
            history_day = (issue - timedelta(days=lag)).isoformat()
            indices = self.events_by_day.get(history_day)
            if indices is None:
                continue
            point_batches.append(indices)
            weight_batches.append(np.full(len(indices), 2.0 ** (-(lag - 1) / 3.0)))
        if not point_batches:
            return np.empty((0, 3), dtype=int), np.empty(0, dtype=float)
        return np.concatenate(point_batches), np.concatenate(weight_batches)


def load_mines():
    manifest = json.loads((COHORTS / "manifest.json").read_text(encoding="utf-8"))
    days = pd.read_csv(COHORTS / "days.csv", dtype={"site": str})
    events = pd.read_csv(COHORTS / "events.csv", dtype={"site": str, "event_id": str})
    if events.duplicated(KEYS).any() or days.duplicated(["site", "date"]).any():
        raise ValueError("Shared catalogue has duplicate keys")
    local_time = pd.to_datetime(events["timestamp"], format="ISO8601", utc=True).dt.tz_convert("Asia/Shanghai")
    np.testing.assert_array_equal(local_time.dt.strftime("%Y-%m-%d"), events["date"])
    for site in SITES:
        cfg = manifest["sites"][site]
        shape = tuple(cfg["shape_xyz"])
        edges = []
        for size, (left, right) in zip(shape, cfg["domain_bounds_xyz_m"], strict=True):
            axis_edges = left + 5.0 * np.arange(size + 1)
            axis_edges[-1] = right
            if np.any(np.diff(axis_edges) <= 0):
                raise ValueError(f"Invalid {site} axis bounds")
            edges.append(axis_edges)
        np.testing.assert_allclose(np.prod([axis[-1] - axis[0] for axis in edges]), cfg["volume_m3"])
        site_events = events[events["site"].eq(site)].copy()
        indices = site_events[INDEX_COLUMNS].to_numpy(int)
        if np.any(indices < 0) or np.any(indices >= np.asarray(shape)):
            raise ValueError(f"Out-of-domain {site} indices")
        by_day = {
            key: group[INDEX_COLUMNS].to_numpy(int)
            for key, group in site_events.groupby("date", sort=False)
        }
        site_days = days[days["site"].eq(site) & days["event_process_strict"].eq(1)].copy()
        yield Mine(site, shape, tuple(edges), site_days, site_events, by_day)


def historical_jitter(indices, issue, seed, mine):
    random = np.random.default_rng([seed, issue.toordinal(), int(mine.site)])
    offsets = random.normal(scale=[2.0, 2.0, 1.0], size=indices.shape)
    shifted = indices + np.rint(offsets).astype(int)
    return np.clip(shifted, 0, np.asarray(mine.shape) - 1)


def score_events(mine, targets, candidates, jitter_seed=None):
    outputs = []
    for day, group in targets.groupby("date", sort=True):
        issue = date.fromisoformat(day)
        history_indices, weights = mine.history(issue)
        if jitter_seed is not None:
            history_indices = historical_jitter(history_indices, issue, jitter_seed, mine)
        target_indices = group[INDEX_COLUMNS].to_numpy(int)
        target_widths = [np.diff(axis)[target_indices[:, k]] for k, axis in enumerate(mine.edges)]
        voxel_volume = np.prod(target_widths, axis=0)
        for method, parameter in candidates:
            boxes, box_weights = partition(mine.shape, history_indices, weights, method, parameter)
            evaluated = score(
                boxes, box_weights, mine.edges, target_indices, BUDGETS, ceil=mine.site == "6306",
            )
            frame = group.copy()
            frame["method"] = method
            frame["parameter"] = parameter
            frame["jitter_seed"] = jitter_seed
            frame["history_events"] = len(history_indices)
            frame["leaves"] = len(boxes)
            frame["density_nll"] = evaluated["density_nll"]
            frame["mass_nll"] = evaluated["density_nll"] - np.log(voxel_volume)
            for k, budget_label in enumerate(BUDGET_LABELS):
                frame[f"hit_{budget_label}"] = evaluated["hits"][:, k].astype(int)
                frame[f"realized_{budget_label}"] = evaluated["realized_budgets"][k]
            outputs.append(frame)
    return pd.concat(outputs, ignore_index=True)


def locked_digests():
    files = (
        PROJECT / "方案.md", Path(__file__), PROJECT / "partitions.py",
        COHORTS / "days.csv", COHORTS / "events.csv", COHORTS / "manifest.json",
    )
    return {str(p.relative_to(WORKSPACE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def select():
    arms = [(method, parameter) for method in SCHEMES for parameter in PARAMETERS]
    output = []
    chosen = {}
    for mine in load_mines():
        days, events = mine.targets("validation")
        scores = score_events(mine, events, arms)
        metrics = scores.groupby(["site", "method", "parameter"], as_index=False).agg(
            events=("event_id", "size"), density_nll=("density_nll", "mean"),
        )
        metrics["days"] = len(days)
        output.append(metrics)
        best_first = metrics.sort_values(["density_nll", "parameter"], ascending=[True, False])
        chosen[mine.site] = {
            row.method: int(row.parameter) for row in best_first.drop_duplicates("method").itertuples()
        }
        print(f"{mine.site}: validation selected {chosen[mine.site]}", flush=True)
    pd.concat(output, ignore_index=True).to_csv(RESULTS / "validation.csv", index=False)
    lock = {"parameters": chosen, "hashes": locked_digests()}
    (RESULTS / "selection.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def matched_reference(targets, scores):
    scores = targets.merge(scores, on=EVENT_COLUMNS, how="left", validate="one_to_one")
    if not np.isfinite(scores[["density_nll", "mass_nll"]].to_numpy()).all():
        raise ValueError("Archived reference does not match the event keys and coordinates")
    return scores


def read_reference(mine, targets):
    folder = ATTRIBUTION / mine.site
    archived = pd.read_csv(folder / "event_scores.csv", dtype={"event_id": str})
    archived = archived[archived["in_common"].eq(1) & archived["split"].eq("evaluation")].assign(site=mine.site)
    labels = {"AB": "kde_ab_v4", "unweighted": "kde_all_v4", "raw_dynamic": "marked_v4"}
    if mine.site == "6306":
        labels["T_D2_refit"] = "t_d2_refit"
    else:
        labels["KDE_AB_40_5"] = "kde_40_5_1208"
        labels["XYZ_MS"] = "xyz_ms_1208"
    references = []
    for arm, label in labels.items():
        rows = archived[archived["method"].eq(arm)].drop(columns="method")
        paired = matched_reference(targets, rows).assign(method=label)
        references.append(paired)
    references = pd.concat(references, ignore_index=True)
    if mine.site == "6306":
        full = pd.read_csv(BENCHMARK / "t_6306/event_scores.csv", dtype={"event_id": str})
        full = full[
            full["method"].eq("T_D2_refit") & full["seed"].eq("mean_p")
            & full["view"].eq("XYZ") & full["split"].eq("evaluation")
        ].assign(site=mine.site)
        reference = references["method"].eq("t_d2_refit")
        for budget, budget_label in zip(BUDGETS, BUDGET_LABELS, strict=True):
            rows = full[full["budget"].eq(budget)]
            paired = matched_reference(targets, rows)
            np.testing.assert_allclose(references.loc[reference, "mass_nll"], paired["mass_nll"])
            references.loc[reference, f"hit_{budget_label}"] = paired["hit"].to_numpy()
            references.loc[reference, f"realized_{budget_label}"] = paired["realized_budget"].to_numpy()
    return references


def daily_joint(mine, days, scores):
    original = pd.read_csv(ATTRIBUTION / mine.site / "daily_scores.csv")
    original = original[original["cohort"].eq("common") & original["method"].eq("AB")].set_index("date")
    if not original.index.is_unique or set(days.index) != set(original.index):
        raise ValueError(f"Archived common day mismatch for {mine.site}")
    original = original.reindex(days.index)
    np.testing.assert_array_equal(original["n_cd"], days["target_cd_count"])
    tables = []
    for method, events in scores.groupby("method", sort=False):
        space = events.groupby("date")["mass_nll"].sum().reindex(days.index, fill_value=0.0)
        out = original[["n_cd", "mu_cd", "count_nll", "factorial_correction"]].copy()
        out["space_nll_sum"] = space
        out["joint_nll"] = out["count_nll"] + out["factorial_correction"] + space
        out["site"] = mine.site
        out["method"] = method
        if method == "kde_ab_v4":
            np.testing.assert_allclose(out["joint_nll"], original["joint_nll"])
        tables.append(out.reset_index())
    return pd.concat(tables, ignore_index=True)


def paired_interval(values, months):
    month_values = pd.DataFrame({"values": values, "month": months}).groupby("month")["values"]
    counts = month_values.count().to_numpy()
    sums = month_values.sum().to_numpy()
    draws = np.random.default_rng(71023).integers(len(sums), size=(10000, len(sums)))
    samples = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return np.quantile(samples, (0.025, 0.975)), len(sums)


def paired_metrics(scores, daily):
    comparisons = []
    keyed = scores.set_index(KEYS)
    adaptive = keyed[keyed["method"].eq("octree")]
    for reference in scores["method"].unique():
        if reference == "octree":
            continue
        baseline = keyed[keyed["method"].eq(reference)].reindex(adaptive.index)
        delta = adaptive["density_nll"] - baseline["density_nll"]
        month_keys = adaptive.index.get_level_values("date").str[:7]
        interval, num_months = paired_interval(delta, month_keys)
        delta_by_day = (
            daily[daily["method"].eq("octree")].set_index("date")["joint_nll"]
            - daily[daily["method"].eq(reference)].set_index("date")["joint_nll"]
        )
        day_interval, _ = paired_interval(delta_by_day.to_numpy(), delta_by_day.index.str[:7])
        record = {
            "site": daily["site"].iat[0], "candidate": "octree", "reference": reference,
            "events": len(delta), "months_with_events": num_months,
            "delta_density_nll": delta.mean(), "density_lower": interval[0], "density_upper": interval[1],
            "delta_joint_nll": delta_by_day.mean(), "joint_lower": day_interval[0], "joint_upper": day_interval[1],
        }
        for label in BUDGET_LABELS:
            col = f"hit_{label}"
            if col in baseline and baseline[col].notna().all():
                diff = adaptive[col] - baseline[col]
                record[f"gained_{label}"] = diff.gt(0).sum()
                record[f"lost_{label}"] = diff.lt(0).sum()
        comparisons.append(record)
    return pd.DataFrame(comparisons)


def summarize(scores, daily):
    output = []
    for method, events in scores.groupby("method", sort=False):
        by_day = daily[daily["method"].eq(method)]
        summary = {
            "site": events["site"].iat[0], "method": method, "events": len(events), "days": len(by_day),
            "density_nll": events["density_nll"].mean(), "joint_nll": by_day["joint_nll"].mean(),
        }
        for label in BUDGET_LABELS:
            hit = events[f"hit_{label}"]
            if hit.notna().all():
                summary[f"hit_{label}"] = int(hit.sum())
        output.append(summary)
    return pd.DataFrame(output)


def evaluate():
    lock = json.loads((RESULTS / "selection.json").read_text(encoding="utf-8"))
    if lock["hashes"] != locked_digests():
        raise ValueError("Frozen selection inputs have changed")
    outputs = {name: [] for name in ("event_scores", "daily_scores", "summary", "paired", "monthly", "jitter")}
    for mine in load_mines():
        days, events = mine.targets("evaluation")
        chosen = list(lock["parameters"][mine.site].items())
        scores = score_events(mine, events, chosen)
        references = read_reference(mine, events)
        scores = pd.concat([scores, references], ignore_index=True)
        daily = daily_joint(mine, days, scores)
        outputs["event_scores"].append(scores)
        outputs["daily_scores"].append(daily)
        outputs["summary"].append(summarize(scores, daily))
        outputs["paired"].append(paired_metrics(scores, daily))
        month = scores.assign(month=scores["date"].str[:7])
        outputs["monthly"].append(month.groupby(["site", "month", "method"], as_index=False).agg(
            events=("event_id", "size"), density_nll=("density_nll", "mean"),
        ))
        for seed in JITTER_SEEDS:
            shuffled = score_events(mine, events, chosen, jitter_seed=seed)
            jitter_summary = summarize(shuffled, daily_joint(mine, days, shuffled))
            outputs["jitter"].append(jitter_summary.assign(jitter_seed=seed))
        print(f"{mine.site}: paired all {len(days)} days and {len(events)} events", flush=True)
    for name, frames in outputs.items():
        pd.concat(frames, ignore_index=True).to_csv(RESULTS / f"{name}.csv", index=False)
    archive_files = [BENCHMARK / "t_6306/event_scores.csv"]
    for site in SITES:
        archive_files.extend(ATTRIBUTION / site / name for name in ("event_scores.csv", "daily_scores.csv"))
    fingerprints = {str(p.relative_to(WORKSPACE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in archive_files}
    (RESULTS / "references.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "evaluate"])
    args = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if args.stage == "select":
        select()
    else:
        evaluate()


if __name__ == "__main__":
    main()
