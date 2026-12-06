"""Evaluate paired new6 spatial ablations on the frozen continuous-coordinate event keys."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spatial_metric_repair import (  # noqa: E402
    VIEWS, domain_axes, measures, point_to_selected_regions, stable_budget_mask, view_edges,
)

OUT = ROOT / "results/new6_t_gap_ablation_v1"
CANONICAL = ROOT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
EVENTS = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
FROZEN_RESULTS = ROOT / "imported_results/triview_joint_field_v1"
ALIGNED_METRICS = CANONICAL.with_name("spatial_daily_metrics.csv")
BUDGETS = (0.05, 0.10)
SPLITS = {"validation": ("2022-01-01", "2022-12-31", 36),
          "evaluation": ("2023-01-01", "2024-01-18", 139)}
AXES = {"XYZ": (0, 1, 2), "XY": (1, 2), "XZ": (0, 2), "YZ": (0, 1)}
MARGINAL_AXES = {"XY": 0, "XZ": 1, "YZ": 2}
METRICS = ("density_nll", "hit_5", "hit_10", "distance_5_m", "distance_10_m")


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    temporary.replace(path)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def evaluation_days(edges):
    source = {(e["source_row"], e["event_id"]): e for e in read_csv(EVENTS)}
    days = defaultdict(list)
    seen = set()
    for e in read_csv(CANONICAL):
        key = e["source_row"], e["event_id"]
        if key in seen:
            raise ValueError(f"Duplicate canonical event {key}")
        seen.add(key)
        original = source[key]
        point = tuple(float(e[f"{axis}_m"]) for axis in "zyx")
        original_point = tuple(float(original[column]) for column in ("z_m", "local_y_m", "local_x_m"))
        if point != original_point or int(original["energy_band"]) < 2:
            raise ValueError(f"Canonical event does not match the event catalog: {key}")
        first, last, _ = SPLITS[e["split"]]
        if original["timestamp"][:10] != e["date"] or not first <= e["date"] <= last:
            raise ValueError(f"Canonical event has an invalid split or date: {key}")
        cells = tuple(int(e[f"i{axis}"]) for axis in "zyx")
        for value, index, bounds in zip(point, cells, edges[::-1]):
            canonical_index = min(len(bounds) - 2, np.searchsorted(bounds, value, side="right") - 1)
            if not bounds[0] <= value <= bounds[-1] or index != canonical_index:
                raise ValueError(f"Canonical event has an invalid index: {key}")
        days[e["split"], e["date"]].append((key, int(original["energy_band"]), cells, point))
    for split, (_, _, event_count) in SPLITS.items():
        actual = [day for (s, _), day in days.items() if s == split]
        expected_days = 29 if split == "validation" else 107
        if (len(actual), sum(map(len, actual))) != (expected_days, event_count):
            raise ValueError(f"Unexpected denominator for {split}")
    return dict(sorted(days.items()))


class SpatialScorer:
    def __init__(self, edges, device):
        self.edges = {view: tuple(torch.as_tensor(e, device=device) for e in view_edges(view, *edges)) for view in VIEWS}
        self.measure = {view: torch.as_tensor(m, device=device) for view, m in measures(*edges).items()}
        self.device = device

    def view(self, probability, view, events):
        measure = self.measure[view]
        axes = AXES[view]
        cells = tuple(torch.tensor([e[2][axis] for e in events], device=self.device) for axis in axes)
        points = torch.tensor([[e[3][axis] for e in events] for axis in axes], dtype=torch.float64, device=self.device)
        density = probability / measure
        nll = -density[cells].clamp_min(1e-300).log()
        order = torch.argsort(density.flatten(), descending=True, stable=True)
        cumulative = measure.flatten()[order].cumsum(0)
        cutoffs = (torch.searchsorted(cumulative, measure.sum() * cumulative.new_tensor(BUDGETS)) + 1).tolist()
        flat = order[:cutoffs[-1]]
        selected = tuple(flat // math.prod(probability.shape[axis + 1:]) % size
                         for axis, size in enumerate(probability.shape))
        squared_distance = torch.zeros((cutoffs[-1], len(events)), dtype=torch.float64, device=self.device)
        members = torch.ones_like(squared_distance, dtype=torch.bool)
        for index, targets, coordinate, edge in zip(selected, cells, points, self.edges[view]):
            members &= index[:, None] == targets
            low, high = edge[index, None], edge[index + 1, None]
            squared_distance += torch.maximum(low - coordinate, coordinate - high).clamp_min(0).square()
        hit_5, hit_10 = (members[:count].any(0).to(torch.float64) for count in cutoffs)
        distance_5, distance_10 = (squared_distance[:count].amin(0).sqrt() for count in cutoffs)
        return torch.stack((nll, hit_5, hit_10, distance_5, distance_10), 1).cpu().numpy()

    def score(self, probability, events):
        p = probability.to(torch.float64)
        total = float(p.sum())
        if not np.isfinite(total) or abs(total - 1.0) > 2e-5:
            raise ValueError(f"Invalid probability normalization: {total}")
        p /= total
        marginals = {view: p.sum(axis) for view, axis in MARGINAL_AXES.items()}
        return {view: self.view(q, view, events) for view, q in {"XYZ": p, **marginals}.items()}


def check_metrics(device):
    edges = tuple(np.array(e, dtype=np.float64) for e in ((0, 5, 10, 15), (0, 5, 10), (0, 5, 5.93)))
    weights = measures(*edges)
    p = weights["XYZ"].copy()
    p[1, 1, 1] *= 2
    p /= p.sum()
    events = [("a", 2, (1, 1, 1), (5.5, 6., 7.)), ("b", 3, (0, 0, 2), (1., 1., 11.))]
    scores = SpatialScorer(edges, device).score(torch.as_tensor(p, device=device), events)
    for view in VIEWS:
        axes = AXES[view]
        other = tuple(sorted(set(range(3)) - set(axes)))
        q = p if not other else p.sum(other)
        for budget_index, budget in enumerate(BUDGETS):
            mask = stable_budget_mask(q, weights[view], budget)
            for row, (_, _, cell, point) in zip(scores[view], events):
                index = tuple(cell[axis] for axis in axes)
                expected_nll = -np.log(q[index] / weights[view][index])
                expected_distance = point_to_selected_regions(np.asarray(point)[list(axes)], mask, view_edges(view, *edges))
                np.testing.assert_allclose(row[[0, 1 + budget_index, 3 + budget_index]],
                                           [expected_nll, mask[index], expected_distance], atol=1e-12, rtol=1e-12)


def check_frozen_fields(device, edges, days):
    dates = ("2023-04-17", "2023-06-09")
    fields = defaultdict(list)
    for r in read_csv(FROZEN_RESULTS / "fields_manifest.csv"):
        if r["arm"] == "T" and r["split"] == "evaluation" and r["date"] in dates:
            fields[r["date"]].append(r)
    expected = {(r["date"], r["view"], float(r["budget"])): r for r in read_csv(ALIGNED_METRICS)
                if r["split"] == "evaluation" and r["date"] in dates and float(r["wT"]) == 1.0}
    scorer = SpatialScorer(edges, device)
    for date in dates:
        if {int(r["seed"]) for r in fields[date]} != {42, 43, 44}:
            raise ValueError(f"Frozen field seeds are incomplete on {date}")
        probabilities = []
        for field in fields[date]:
            path = ROOT.parent / "chazhi_6306_new4" / field["path"]
            with np.load(path) as data:
                probabilities.append(data["probability"].astype(np.float64))
        p = np.mean(probabilities, axis=0)
        scores = scorer.score(torch.as_tensor(p, device=device), days["evaluation", date])
        for view, values in scores.items():
            totals = values.sum(0)
            for i, budget in enumerate(BUDGETS):
                row = expected[date, view, budget]
                np.testing.assert_allclose(totals[[0, 1 + i, 3 + i]],
                                           [float(row[k]) for k in ("nll_sum", "hits", "distance_sum_m")],
                                           atol=1e-8, rtol=0.0)


def number_row(row):
    return np.array([float(row[k]) for k in METRICS])


def report(rows, contrasts, seeds):
    summaries = defaultdict(list)
    by_key = {}
    for r in rows:
        split, arm, seed, view = (r[k] for k in ("split", "arm", "seed", "view"))
        key = (split, arm, seed, view, r["date"], r["source_row"], r["event_id"])
        if key in by_key:
            raise ValueError(f"Duplicate result event: {key}")
        by_key[key] = r
        level = "D" if int(r["energy_band"]) == 3 else "C"
        for subset in ("CD", level):
            summaries[split, arm, seed, view, subset].append(number_row(r))

    names = ("split", "arm", "seed", "view", "subset")
    means = {key: np.mean(vals, axis=0) for key, vals in summaries.items()}
    summary = [{**dict(zip(names, key)), "events": len(summaries[key]), **dict(zip(METRICS, values))}
               for key, values in means.items()]
    scopes = sorted({(split, arm, view, subset) for split, arm, _, view, subset in means})
    for split, arm, view, subset in scopes:
        keys = [(split, arm, seed, view, subset) for seed in seeds]
        if len({len(summaries[key]) for key in keys}) != 1:
            raise ValueError("Seed denominators disagree")
        summary.append({**dict(zip(names, (split, arm, "mean", view, subset))), "events": len(summaries[keys[0]]),
                        **dict(zip(METRICS, np.mean([means[key] for key in keys], axis=0)))})
    write_csv(OUT / "metrics_by_seed.csv", summary)

    paired, bootstrap = [], []
    for split, (first, last, _) in SPLITS.items():
        months = np.arange(np.datetime64(first, "M"), np.datetime64(last, "M") + np.timedelta64(1, "M"))
        month_index = {str(month): i for i, month in enumerate(months)}
        rng = np.random.default_rng(20261121)
        draws = rng.integers(len(months), size=(2000, len(months)))
        for left, right in contrasts:
            for view in VIEWS:
                for subset in ("CD", "C", "D"):
                    diffs = []
                    for seed in seeds:
                        lkey, rkey = (split, left, seed, view, subset), (split, right, seed, view, subset)
                        values = means[lkey] - means[rkey]
                        diffs.append(values)
                        paired.append({"split": split, "contrast": f"{left}-{right}", "view": view, "subset": subset,
                                       "seed": seed, "events": len(summaries[lkey]), **dict(zip(METRICS, values))})
                    paired.append({**paired[-1], "seed": "mean", **dict(zip(METRICS, np.mean(diffs, axis=0)))})
                for_seed = []
                for seed in seeds:
                    sums = np.zeros((len(months), len(METRICS)))
                    counts = np.zeros(len(months), dtype=int)
                    for (_, _, _, _, day, source_row, event_id), event in (
                        (k, r) for k, r in by_key.items() if k[:4] == (split, left, seed, view)
                    ):
                        other = by_key[split, right, seed, view, day, source_row, event_id]
                        m = month_index[day[:7]]
                        sums[m] += number_row(event) - number_row(other)
                        counts[m] += 1
                    n = counts[draws].sum(1)
                    valid = n > 0
                    for_seed.append(sums[draws[valid]].sum(1) / n[valid, None])
                sample = np.mean(for_seed, axis=0)
                for metric, values in zip(METRICS, sample.T):
                    low, median, high = np.quantile(values, [0.025, 0.5, 0.975])
                    bootstrap.append({"split": split, "contrast": f"{left}-{right}", "view": view, "subset": "CD",
                                      "metric": metric, "q025": low, "median": median, "q975": high,
                                      "effective_resamples": len(values), "calendar_months": len(months)})
    write_csv(OUT / "paired_metrics.csv", paired)
    write_csv(OUT / "monthly_bootstrap.csv", bootstrap)
    return paired, bootstrap


def verify_context(ctx, days, experiment):
    dates = {str(date): i for i, date in enumerate(ctx["xy"].days)}
    for split in SPLITS:
        actual_days = {dates[day] for stage, day in days if stage == split}
        if actual_days != set(experiment.valid_days(ctx["xy"], split)):
            raise ValueError(f"Unexpected active date set for {split}")
    for (_, day), evaluations in days.items():
        actual = {(str(e[3]), str(e[8])): (int(e[0]), (int(e[2]), int(e[1])), (float(e[6]), float(e[5]), float(e[4])))
                  for e in ctx["xy"].events[dates[day]] if e[0] >= 2}
        expected = {key: (band, (cells[2], cells[1]), point) for key, band, cells, point in evaluations}
        if actual != expected:
            raise ValueError(f"Training and evaluation event keys, coordinates or XY indices disagree on {day}")
    return dates


def probability(model, batch, static, device):
    with torch.inference_mode(), torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return model(batch, static, chunk=5, use_checkpoint=False)[0].exp()


def evaluate_one(experiment, ctx, dates, model, arm, seed, days, scorer):
    output = []
    device = scorer.device
    for (split, day), events in days.items():
        batch, static = experiment.prediction_inputs(ctx, arm, dates[day], device)
        metrics = scorer.score(probability(model, batch, static, device), events)
        for view, scores in metrics.items():
            for ((source_row, event_id), band, _, _), values in zip(events, scores):
                output.append({"split": split, "arm": arm, "seed": seed, "view": view, "date": day,
                               "source_row": source_row, "event_id": event_id, "energy_band": band,
                               **dict(zip(METRICS, map(float, values)))})
    return output


def expected_keys(days):
    return {(split, date, key[0], key[1], view): band for (split, date), events in days.items()
            for key, band, _, _ in events for view in VIEWS}


def verified_rows(rows, expected, arm, seed):
    keys = {(r["split"], r["date"], r["source_row"], r["event_id"], r["view"]): int(r["energy_band"]) for r in rows}
    if keys != expected or len(rows) != len(expected):
        raise ValueError(f"Incorrect event denominator for {arm} seed {seed}")
    if any(r["arm"] != arm or str(r["seed"]) != str(seed) or not np.isfinite(number_row(r)).all() for r in rows):
        raise ValueError(f"Incorrect run identity or nonfinite scores for {arm} seed {seed}")
    return [{**r, "seed": seed} for r in rows]


def check_reproduction(arm, seed, checkpoint):
    reference_arm = {"T": "T", "D_xy_xz": "D"}[arm]
    original = FROZEN_RESULTS / "checkpoints" / f"{reference_arm}_seed{seed}_best.pt"
    reference = torch.load(original, map_location="cpu", weights_only=False)
    model, previous = checkpoint["model"], reference["model"]
    return {"arm": arm, "seed": seed, "reference_arm": reference_arm, "reference_checkpoint_sha256": sha256(original),
            "epoch_equal": checkpoint["epoch"] == reference["epoch"],
            "validation_nll_difference": checkpoint["validation_nll"] - reference["validation_nll"],
            "model_tensors_bitwise_equal": model.keys() == previous.keys() and all(torch.equal(p, previous[k]) for k, p in model.items())}


def write_stage_summary(paired, intervals, contrasts):
    lines = ["# 三视图共同场的采动、静态层序与双视图配对实验", "",
             "正式配对以同种子 T 重训为参照。空间指标使用 139 个评价期 C+D 事件和连续坐标重建的索引。",
             "覆盖用真实体积预算。距离为全事件到选区的距离，命中事件距离为零。", "",
             "| 评价期 XYZ 对照 | 密度 NLL 差 | NLL 月块 95% 区间 | 5% 覆盖差 | 5% 距离差 | 10% 覆盖差 | 10% 距离差 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for left, right in contrasts:
        label = f"{left}-{right}"
        row = next(r for r in paired if r["split"] == "evaluation" and r["contrast"] == label
                   and r["seed"] == "mean" and r["view"] == "XYZ" and r["subset"] == "CD")
        interval = next(r for r in intervals if r["split"] == "evaluation" and r["contrast"] == label
                        and r["view"] == "XYZ" and r["metric"] == "density_nll")
        lines.append(f"| {label} | {row['density_nll']:+.6f} | [{interval['q025']:+.6f}, {interval['q975']:+.6f}] | "
                     f"{100 * row['hit_5']:+.2f} 个百分点 | {row['distance_5_m']:+.3f} m | "
                     f"{100 * row['hit_10']:+.2f} 个百分点 | {row['distance_10_m']:+.3f} m |")
    lines.extend(["", "层序输入反映 170 号孔沿 Z 的厚度占比代理。采动输入包含目标日实绩代理。",
                  "该评价期已用于既有研究。按月重采样区间描述当前样本的配对差异。",
                  "全部投影、验证期、C/D 分项见 CSV。", ""])
    (OUT / "阶段小结.md").write_text("\n".join(lines), encoding="utf8")


def evaluate_trained_models(device, edges, days):
    import run_new6_t_gap_training as experiment

    training = OUT / "training"
    protocol_file = training / "protocol.json"
    protocol_hash = sha256(protocol_file)
    complete = json.loads((training / "completion.json").read_text(encoding="utf8"))
    if (complete["protocol_hash"] != protocol_hash or not complete["validation_selection_verified"]
            or not complete["source_hashes_unchanged"] or complete["formal_runs"] != len(experiment.ARMS) * len(experiment.SEEDS)):
        raise ValueError("Training did not finish under the verified selection protocol")
    manifest = {"training_protocol_sha256": protocol_hash, "event_catalog_sha256": sha256(EVENTS),
                "canonical_keys_sha256": sha256(CANONICAL), "domain_sha256": sha256(DOMAIN),
                "scorer_sha256": sha256(Path(__file__)), "device": str(device), "torch": torch.__version__,
                "budgets": list(BUDGETS), "metric_preflight": "same metrics as NumPy reference and two aligned frozen dates",
                "split_events": {s: count for s, (_, _, count) in SPLITS.items()}}
    ctx = experiment.context()
    dates = verify_context(ctx, days, experiment)
    scorer = SpatialScorer(edges, device)
    expected = expected_keys(days)
    all_rows, reproductions = [], []
    for arm in experiment.ARMS:
        for seed in experiment.SEEDS:
            checkpoint = training / "checkpoints" / f"{arm}_seed{seed}_best.pt"
            cp = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if cp["arm"] != arm or cp["seed"] != seed or cp["protocol_hash"] != protocol_hash:
                raise ValueError(f"Mismatched checkpoint identity: {checkpoint}")
            if arm in ("T", "D_xy_xz"):
                reproductions.append(check_reproduction(arm, seed, cp))
            stamp = {**manifest, "checkpoint_sha256": sha256(checkpoint), "best_epoch": cp["epoch"],
                     "selection_protocol_hash": cp["protocol_hash"]}
            path = OUT / "evaluation" / f"{arm}_seed{seed}.csv"
            stamp_path = path.with_suffix(".json")
            started = time.perf_counter()
            if (path.exists() and stamp_path.exists() and json.loads(stamp_path.read_text(encoding="utf8"))
                    == {**stamp, "event_metrics_sha256": sha256(path)}):
                rows = verified_rows(read_csv(path), expected, arm, seed)
            else:
                model = experiment.build_model(arm, seed, device)
                model.load_state_dict(cp["model"])
                model.eval()
                rows = verified_rows(evaluate_one(experiment, ctx, dates, model, arm, seed, days, scorer), expected, arm, seed)
                write_csv(path, rows)
                write_json(stamp_path, {**stamp, "event_metrics_sha256": sha256(path)})
                del model
            all_rows.extend(rows)
            print(f"Evaluated {arm} seed {seed}: {len(rows)} event-view scores in {time.perf_counter() - started:.1f}s", flush=True)
    contrasts = tuple(("T", arm) for arm in experiment.ARMS if arm != "T")
    write_csv(OUT / "original_checkpoint_reproduction.csv", reproductions)
    write_csv(OUT / "event_metrics.csv", all_rows)
    pairs, intervals = report(all_rows, contrasts, experiment.SEEDS)
    write_stage_summary(pairs, intervals, contrasts)
    write_json(OUT / "evaluation_protocol.json", manifest)
    write_json(OUT / "completion.json", {"status": "completed_and_stopped", "formal_runs": len(experiment.ARMS) * len(experiment.SEEDS),
                                        "evaluated_event_view_rows": len(all_rows), "event_denominators": manifest["split_events"],
                                        "event_catalog_unchanged": sha256(EVENTS) == manifest["event_catalog_sha256"],
                                        "selection": "validation-only matched training", "next_action": "none"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    edges = domain_axes(DOMAIN)
    days = evaluation_days(edges)
    check_metrics(device)
    check_frozen_fields(device, edges, days)
    print(f"Metric parity passed: {sum(map(len, days.values()))} canonical events, {len(days)} dates", flush=True)
    if args.check_only:
        return
    evaluate_trained_models(device, edges, days)


if __name__ == "__main__":
    main()
