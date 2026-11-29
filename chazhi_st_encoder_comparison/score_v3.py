"""Freeze and evaluate the versioned temporal/3D experiment using CPU scoring."""

from __future__ import annotations

import argparse
import itertools

import numpy as np

from external_1208_data import EXTERNAL, load_external
from replay_data import EXPECTED as EXPECTED_6306
from replay_data import LOOKBACK, ROOT, SEEDS, load_replay, read_rows
from score_1208_review import Split, read_json, sha256
from spatial_metrics import Grid, density_nll, kde_mass, mix_mass, paired_monthly_interval, select_fusion_weight
from train_encoders import OUT as ORIGINAL_6306
from train_encoders import write_csv, write_json


OUT = ROOT / "results/paired_v3_temporal_volume"
SPLITS = ("validation", "evaluation")
NEW = ("attention", "diagonal_ssm", "volume_conv")
BASE = ("convgru", "stack_cnn")
KDE = "equal_kde"
BUDGETS = (0.05, 0.10)
BANDWIDTH_Z = {"1208": 5, "6306": 80}
SITE_NAME = {"1208": "石拉乌素 1208", "6306": "东滩 6306"}
LABELS = {"convgru": "ConvGRU", "stack_cnn": "九日堆叠 CNN", "temporal_conv": "轻量时间卷积",
          "attention": "时间自注意力", "diagonal_ssm": "对角状态空间", "volume_conv": "原生 XYZ 体素卷积",
          KDE: "等权历史 KDE"}


def label(name):
    return f"KDE 融合 {LABELS[name[7:]]}" if name.startswith("fusion_") else LABELS.get(name, name)


class Split6306(Split):
    def __init__(self, replay, grid, name):
        self.grid = grid
        self.name = name
        self.dates = tuple(replay.dates[replay.days[name]])
        self.indices, self.points, self.targets = [], [], []
        self.history = {}
        for day, date in zip(replay.days[name], self.dates, strict=True):
            events = [event for event in replay.events[int(day)] if event.band >= 2]
            points = np.array([event.xyz[::-1] for event in events])
            indices = grid.indices(points)
            if not np.array_equal(indices, [event.cell for event in events]):
                raise ValueError(f"Invalid nested 6306 event indices on {date}")
            self.indices.append(tuple(indices.T))
            self.points.append(points)
            self.targets.extend((str(date), event.event_id, int(event.source_row), *map(int, cell))
                                for event, cell in zip(events, indices, strict=True))
            points = [e.xyz[::-1] for events_at_date in replay.events[int(day) - LOOKBACK:int(day)]
                      for e in events_at_date if e.band < 2]
            self.history[date] = {"AB": np.asarray(points, dtype=np.float64).reshape(-1, 3)}
        if (len(self.dates), len(self.targets)) != EXPECTED_6306[name] or len({k[1] for k in self.targets}) != len(self.targets):
            raise ValueError(f"Unexpected 6306 cohort for {name}")


def load_splits(site, names):
    if site == "1208":
        data, geo, dates = load_external()
        grid = Grid(tuple(getattr(geo, f"{axis}_edges") for axis in "zyx"))
        spans = data.config["splits"]
        return {name: Split(data, grid, dates[name], name) for name in names}, spans, data.checks
    replay = load_replay()
    grid = Grid(tuple(getattr(replay.geometry, f"{axis}_edges") for axis in "zyx"))
    spans = {"validation": ("2022-01-01", "2022-12-31"), "evaluation": ("2023-01-01", "2024-01-18")}
    return {name: Split6306(replay, grid, name) for name in names}, spans, replay.sha256


class Runs:
    def __init__(self, site):
        self.site = site
        self.output = OUT / site
        self.previous = EXTERNAL if site == "1208" else ORIGINAL_6306
        self.baseline = BASE if site == "1208" else (*BASE, "temporal_conv")
        self.arms = (*self.baseline, *NEW)

    def directory(self, arm, seed):
        parent = self.output if arm in NEW else self.previous
        return parent / "training" / f"{arm}_seed{seed}"

    def field_path(self, arm, seed, split):
        name = "fields.npz" if self.site == "6306" and arm in self.baseline else f"{split}_fields.npz"
        return self.directory(arm, seed) / name

    def read_fields(self, arm, seed, split):
        path = self.field_path(arm, seed, split.name)
        if path.name != "fields.npz":
            return split.fields(path)
        with np.load(path, allow_pickle=False) as archive:
            dates = archive["dates"]
            matches = np.searchsorted(dates, split.dates)
            if np.any(matches >= len(dates)) or not np.array_equal(dates[matches], split.dates):
                raise ValueError(f"Frozen 6306 archive lacks canonical dates in {path}")
            fields = archive["mass"][matches]
        totals = fields.sum(axis=(1, 2, 3), dtype=np.float64)
        if (fields.shape != (len(dates[matches]), *split.grid.shape) or not np.isfinite(fields).all()
                or np.min(fields) < 0 or not np.allclose(totals, 1, rtol=0, atol=2e-5)):
            raise ValueError(f"Invalid archived forecast probability in {path}")
        return fields, totals

    def validation_provenance(self):
        previous_protocol = self.previous / ("training_protocol.json" if self.site == "1208" else "protocol.json")
        training_protocol = self.output / "training_protocol.json"
        paths = [OUT / "protocol.md", training_protocol, previous_protocol, self.output / "archive_costs.csv",
                 self.output / "issue_eligibility.csv", self.output / "issued_dates.csv", ROOT / "score_v3.py",
                 ROOT / "score_1208_review.py", ROOT / "spatial_metrics.py", ROOT / "external_1208_data.py",
                 ROOT / "replay_data.py"]
        archived_hash = read_json(previous_protocol)["protocol_sha256"]
        training_hash = read_json(training_protocol)["protocol_sha256"]
        completions = {}
        for arm, seed in itertools.product(self.arms, SEEDS):
            note = self.directory(arm, seed) / "completion.json"
            paths.extend((note, self.field_path(arm, seed, "validation")))
            run = read_json(note)
            protocol = training_hash if arm in NEW else archived_hash
            expected = dict(arm=arm, seed=seed, protocol_sha256=protocol)
            if arm in NEW:
                expected["site"] = self.site
            if run["identity"] != expected:
                raise ValueError(f"Invalid run identity in {note}")
            completions[arm, seed] = run
        for seed in SEEDS:
            initial = {completions[arm, seed].get("common_initial_sha256") for arm in self.arms}
            initial.discard(None)
            if len(initial) != 1 or any("common_initial_sha256" not in completions[arm, seed] for arm in NEW):
                raise ValueError(f"Shared decoder/fusion initializations differ at seed {seed}")
        return training_hash, {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}, completions

    def evaluation_provenance(self, selection_hash, completions, split):
        hashes = {}
        day_index = read_rows(self.output / "issued_dates.csv")
        eligibility = read_rows(self.output / "issue_eligibility.csv")
        days = [row["date"] for row in day_index]
        if (days != [r["date"] for r in eligibility if r["issued"] == "1"]
                or [int(r["index"]) for r in day_index] != list(range(len(days)))
                or not set(split.dates).issubset(days)):
            raise ValueError("The all-day forecast ledger disagrees with issue eligibility or pairing dates")
        offsets = {date: i for i, date in enumerate(days)}
        for arm, seed in itertools.product(self.arms, SEEDS):
            path = self.field_path(arm, seed, "evaluation")
            hashes[path.relative_to(ROOT).as_posix()] = digest = sha256(path)
            if arm in NEW:
                receipt_path = self.directory(arm, seed) / "evaluation_receipt.json"
                receipt = read_json(receipt_path)
                if (receipt["identity"] != completions[arm, seed]["identity"]
                        or receipt["selection_sha256"] != selection_hash or receipt["evaluation_fields_sha256"] != digest
                        or receipt["issue_count"] != len(days)):
                    raise ValueError(f"Held-out provenance mismatch in {receipt_path}")
                hashes[receipt_path.relative_to(ROOT).as_posix()] = sha256(receipt_path)
                all_days = self.directory(arm, seed) / "all_issued_mass.npy"
                hashes[all_days.relative_to(ROOT).as_posix()] = issued_hash = sha256(all_days)
                if receipt["all_issued_mass_sha256"] != issued_hash:
                    raise ValueError(f"All-day forecast checksum mismatch in {all_days}")
                mass = np.load(all_days, mmap_mode="r", allow_pickle=False)
                if mass.shape != (len(days), *split.grid.shape):
                    raise ValueError(f"All-day forecast grid shape mismatch in {all_days}")
                with np.load(path, allow_pickle=False) as archive:
                    archive_mass = archive["mass"]
                    if not np.array_equal(archive["dates"], split.dates) or not all(
                            np.array_equal(archive_mass[i], mass[offsets[d]]) for i, d in enumerate(split.dates)):
                        raise ValueError(f"Scored fields differ from the original all-day issue archive for {path}")
        return hashes, len(days), len(eligibility)


def select(runs, split, training_hash, inputs, catalog_audit):
    candidate = ("AB", 40, BANDWIDTH_Z[runs.site])
    kde, fallback = split.kde_event_nll(candidate)
    atlas = np.concatenate([split.grid.volume[indices] for indices in split.indices])
    validation_metrics, fusion, candidates = {}, {}, []
    for arm in runs.arms:
        ensemble = np.zeros(len(split.targets), dtype=np.float64)
        for seed in SEEDS:
            fields, totals = runs.read_fields(arm, seed, split)
            ensemble += np.concatenate([f[idx].astype(np.float64) / s
                                        for f, s, idx in zip(fields, totals, split.indices, strict=True)]) / len(SEEDS)
        neural = density_nll(ensemble, atlas)
        validation_metrics[arm] = float(neural.mean())
        weight, values = select_fusion_weight(kde, neural)
        fusion[arm] = {"neural_weight": weight, "validation_density_nll": values[weight]}
        candidates.extend(dict(method=arm, neural_weight=w, validation_density_nll=value, selected=w == weight)
                          for w, value in values.items())
    benchmark = min(BASE, key=lambda arm: (validation_metrics[arm], arm != "stack_cnn"))
    frozen = dict(stage="validation_only", evaluation_used_for_selection=False, site=runs.site,
                  training_protocol_sha256=training_hash, validation_input_sha256=inputs, catalogue_input_audit=catalog_audit,
                  validation_event_queue_sha256=split.queue_hash(), validation_days=len(split.dates),
                  validation_events=len(split.targets), validation_density_nll=validation_metrics,
                  benchmark_architecture=benchmark, kde=dict(group=candidate[0], sigma_xy_m=candidate[1],
                      sigma_z_m=candidate[2], background=1e-4, validation_density_nll=float(kde.mean()),
                      validation_uniform_fallback_days=fallback), fusion=fusion)
    path = runs.output / "selection.json"
    if path.is_file() and read_json(path) != frozen:
        raise ValueError(f"A different validation selection has already been frozen in {path}")
    write_csv(runs.output / "fusion_validation_candidates.csv", candidates)
    if not path.is_file():
        write_json(path, frozen)
    print(f"{runs.site} frozen on {len(split.targets)} validation events. Benchmark: {benchmark}. KDE: {candidate}.", flush=True)


def score_split(runs, split, selection):
    grid = split.grid
    kernel = selection["kde"]
    kde = [kde_mass(grid, split.history[d][kernel["group"]], kernel["sigma_xy_m"], kernel["sigma_z_m"],
                    kernel["background"]) for d in split.dates]
    scores = {KDE: split.rows(KDE, [grid.score(p, x, BUDGETS) for p, x in zip(kde, split.points, strict=True)])}
    for arm in runs.arms:
        ensemble = np.zeros((len(split.dates), *grid.shape), dtype=np.float64)
        for seed in SEEDS:
            fields, totals = runs.read_fields(arm, seed, split)
            day_scores = []
            for i, (field, total, indices) in enumerate(zip(fields, totals, split.indices, strict=True)):
                mass = field.astype(np.float64) / total
                ensemble[i] += mass / len(SEEDS)
                day_scores.append({"density_nll": density_nll(mass[indices], grid.volume[indices])})
            name = f"{arm}_seed{seed}"
            scores[name] = split.rows(name, day_scores)
            for row in scores[name]:
                row.update(hit_5=None, distance_5_m=None, hit_10=None, distance_10_m=None)
            del fields
        scores[arm] = split.rows(arm, [grid.score(p, x, BUDGETS) for p, x in zip(ensemble, split.points, strict=True)])
        weight = selection["fusion"][arm]["neural_weight"]
        fusion = f"fusion_{arm}"
        scores[fusion] = split.rows(fusion, [grid.score(mix_mass(k, p, weight), x, BUDGETS)
                                   for k, p, x in zip(kde, ensemble, split.points, strict=True)])
        del ensemble
        print(f"{runs.site} {split.name} {arm}: scored 3 seeds, ensemble and fusion", flush=True)
    return scores


def summarize(scores):
    summary = []
    for split, methods in scores.items():
        for method, values in methods.items():
            row = dict(split=split, method=method, positive_days=len({r["date"] for r in values}), events=len(values),
                       density_nll=float(np.mean([r["density_nll"] for r in values])))
            for budget in (5, 10):
                hit, distance = f"hit_{budget}", f"distance_{budget}_m"
                row[hit] = sum(v[hit] for v in values) if values[0][hit] is not None else None
                row[distance] = float(np.mean([v[distance] for v in values])) if row[hit] is not None else None
            summary.append(row)
    return summary


def paired_tables(scores, spans, contrasts):
    paired, monthly = [], []
    for split, methods in scores.items():
        first, last = (np.datetime64(d, "M") for d in spans[split])
        months = np.arange(first, last + 1).astype(str)
        for method, reference in contrasts:
            left, right = methods[method], methods[reference]
            keys = [(row["date"], row["event_id"], row["source_row"]) for row in left]
            if keys != [(row["date"], row["event_id"], row["source_row"]) for row in right]:
                raise ValueError("Comparison fields do not resolve to the same ordered events")
            dates = np.array([date for date, *_ in keys])
            a, b = (np.array([row["density_nll"] for row in rows]) for rows in (left, right))
            delta = a - b
            lo, hi = paired_monthly_interval(dates, delta, months) if split == "evaluation" else (None, None)
            scope = dict(split=split, method=method, reference=reference)
            paired.append(dict(**scope, events=len(delta), calendar_months=len(months),
                               active_months=len({date[:7] for date in dates}), delta_nll=float(delta.mean()),
                               ci95_low=lo, ci95_high=hi))
            for month in months:
                present = np.char.startswith(dates, month)
                count = int(present.sum())
                monthly.append(dict(**scope, month=month, events=count,
                                    method_nll=float(a[present].mean()) if count else None,
                                    reference_nll=float(b[present].mean()) if count else None,
                                    delta_nll=float(delta[present].mean()) if count else None))
    return paired, monthly


def positivity(paired, benchmark):
    lookup = {(r["method"], r["reference"]): r for r in paired if r["split"] == "evaluation"}
    outcome = {}
    for arm in NEW:
        neural, kde = (lookup[arm, reference] for reference in (benchmark, KDE))
        seed_favor = sum(lookup[f"{arm}_seed{s}", f"{benchmark}_seed{s}"]["delta_nll"] < 0 for s in SEEDS)
        passed = all(row["delta_nll"] < 0 and row["ci95_high"] < 0 for row in (neural, kde)) and seed_favor >= 2
        outcome[arm] = dict(positive=passed, seeds_better=seed_favor,
                            delta_vs_architecture=neural, delta_vs_kde=kde)
    return outcome


def cost_rows(runs, completions):
    result = []
    archives = {(row["method"], int(row["seed"])): row for row in read_rows(runs.output / "archive_costs.csv")}
    for (arm, seed), run in completions.items():
        measured = (run.get("inference_cuda_ms_per_date") if arm in NEW
                    else float(archives[arm, seed]["inference_cuda_ms_per_date"]))
        result.append(dict(method=arm, seed=seed, source="new" if arm in NEW else "archive",
            parameters=run["parameters"], encoder_parameters=run.get("encoder_parameters"), best_epoch=run["best_epoch"],
            epochs=run["epochs"], seconds=run.get("seconds"), peak_cuda_allocated_mib=run.get("peak_cuda_allocated_mib"),
            forward_cuda_ms_per_date=measured))
    return result


def report(runs, selection, summary, monthly, results, costs, issue_count, calendar_count):
    benchmark = selection["benchmark_architecture"]
    lookup = {(row["split"], row["method"]): row for row in summary}
    val_count, eval_count = (lookup[split, KDE]["events"] for split in SPLITS)
    lines = [f"# {SITE_NAME[runs.site]} · 时序与原生体素历史对照", "",
             f"验证期 {val_count} 个事件确定神经参照为 {label(benchmark)}，等权 KDE 采用各矿此前预定带宽。"
             f"留后 {eval_count} 个 C+D 事件来自已用于历史研究的队列。表中 NLL 按真体积逐事件计算，集成先平均三个种子的质量。", "",
             "| 方法 | 验证 XYZ NLL | 留后 XYZ NLL | 留后 5% 命中 / 均距（m） | 留后 10% 命中 / 均距（m） |",
             "|---|---:|---:|---:|---:|"]
    for arm in (KDE, *runs.arms, *(f"fusion_{arm}" for arm in runs.arms)):
        v, e = (lookup[split, arm] for split in SPLITS)
        lines.append(f"| {label(arm)} | {v['density_nll']:.4f} | {e['density_nll']:.4f} | "
                     f"{e['hit_5']}/{eval_count} / {e['distance_5_m']:.2f} | {e['hit_10']}/{eval_count} / {e['distance_10_m']:.2f} |")
    lines += ["", "## 事前固定的两项参照", "", "差值为新方法减参照。月块区间按完整自然月重抽并以事件数加权。", "",
              "| 新方法 | 对神经参照 ΔNLL [95% 区间] | 对等权 KDE ΔNLL [95% 区间] | 同种子胜出 | 历史阳性 |",
              "|---|---:|---:|---:|---|"]
    def delta_text(row):
        return f"{row['delta_nll']:+.4f} [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]"

    for arm, detail in results.items():
        status = "达到" if detail["positive"] else "未达到"
        lines.append(f"| {label(arm)} | {delta_text(detail['delta_vs_architecture'])} | "
                     f"{delta_text(detail['delta_vs_kde'])} | {detail['seeds_better']}/3 | {status} |")
    lines += ["", "| 留后月份 | C+D 事件 | " + " | ".join(label(arm) + " ΔNLL" for arm in NEW) + " |",
              "|---|---:|---:|---:|---:|"]
    month_rows = {(r["month"], r["method"]): r for r in monthly if r["split"] == "evaluation" and r["reference"] == benchmark}
    for month in sorted({m for m, _ in month_rows}):
        rows = [month_rows[month, arm] for arm in NEW]
        values = [f"{row['delta_nll']:+.4f}" if row["events"] else "—" for row in rows]
        lines.append(f"| {month} | {rows[0]['events']} | " + " | ".join(values) + " |")
    lines += ["", "## 逐种子得分与成本", "", "| 方法 | 种子 | 选中轮次 | 参数 | 训练秒 | 峰值 CUDA MiB | 前向 CUDA ms/日 | 验证 NLL | 留后 NLL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for cost in costs:
        method = cost["method"]
        key = f"{method}_seed{cost['seed']}"
        v, e = (lookup[split, key] for split in SPLITS)
        fmt = lambda n: "—" if n is None else f"{n:.2f}"
        lines.append(f"| {label(method)} | {cost['seed']} | {cost['best_epoch']} | {cost['parameters']:,} | "
                     f"{fmt(cost['seconds'])} | {fmt(cost['peak_cuda_allocated_mib'])} | {fmt(cost['forward_cuda_ms_per_date'])} | "
                     f"{v['density_nll']:.4f} | {e['density_nll']:.4f} |")
    lines += ["", "预算使用不超额的完整物理格。均距包括命中事件，命中事件距离为零。逐种子表以 NLL 核对方向，预算指标对集成计算。",
              f"新模型各归档了 {issue_count}/{calendar_count} 个起报日的原始完整概率场。留后逐事件评分场与对应原始起报场逐格一致。",
              "D−2 是历史可用性假设。范围限于同矿、约 15 m 共同域、已发生事件的条件定位。", "",
              f"复现时在专用项目目录用 `python -B score_v3.py --site {runs.site} --stage select` 冻结验证选择，"
              "待训练入口为该哈希生成留后档案后，将阶段改为 `evaluate`。", ""]
    target = runs.output / "report.md"
    temporary = target.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(target)


def evaluate(runs, splits, spans, training_hash, inputs, catalogue_audit, completions):
    path = runs.output / "selection.json"
    frozen = read_json(path)
    if (frozen["stage"] != "validation_only" or frozen["evaluation_used_for_selection"] is not False
            or frozen["site"] != runs.site or frozen["training_protocol_sha256"] != training_hash
            or frozen["validation_input_sha256"] != inputs or frozen["catalogue_input_audit"] != catalogue_audit
            or frozen["validation_event_queue_sha256"] != splits["validation"].queue_hash()):
        raise ValueError("The frozen validation audit differs from the current analysis inputs")
    frozen_hash = sha256(path)
    eval_inputs, issue_count, calendar_count = runs.evaluation_provenance(frozen_hash, completions, splits["evaluation"])
    scores = {name: score_split(runs, split, frozen) for name, split in splits.items()}
    summary = summarize(scores)
    baseline = frozen["benchmark_architecture"]
    contrasts = (tuple((arm, reference) for arm in NEW for reference in (baseline, KDE))
                 + tuple((arm, KDE) for arm in runs.baseline)
                 + tuple((f"fusion_{arm}", KDE) for arm in runs.arms)
                 + tuple((f"{arm}_seed{seed}", f"{baseline}_seed{seed}") for arm, seed in itertools.product(NEW, SEEDS)))
    paired, monthly = paired_tables(scores, spans, contrasts)
    results = positivity(paired, baseline)
    costs = cost_rows(runs, completions)
    expected = {**frozen["validation_density_nll"], KDE: frozen["kde"]["validation_density_nll"],
                **{f"fusion_{arm}": sel["validation_density_nll"] for arm, sel in frozen["fusion"].items()}}
    for row in summary:
        if row["split"] == "validation" and row["method"] in expected:
            if not np.isclose(row["density_nll"], expected[row["method"]], atol=1e-9, rtol=0):
                raise ValueError(f"Frozen validation density changed for {row['method']}")
    write_csv(runs.output / "event_scores.csv", [row for methods in scores.values() for rows in methods.values() for row in rows])
    write_csv(runs.output / "summary.csv", summary)
    write_csv(runs.output / "paired_nll.csv", paired)
    write_csv(runs.output / "monthly_nll.csv", monthly)
    write_csv(runs.output / "run_costs.csv", costs)
    report(runs, frozen, summary, monthly, results, costs, issue_count, calendar_count)
    write_json(runs.output / "score_audit.json", dict(
        site=runs.site, selection_sha256=frozen_hash, evaluation_inputs_sha256=eval_inputs,
        forecast_calendar_days=calendar_count, original_issued_days_per_run=issue_count,
        event_queue_sha256={name: split.queue_hash() for name, split in splits.items()},
        event_counts={name: len(split.targets) for name, split in splits.items()},
        grid_shape_zyx=splits["evaluation"].grid.shape, grid_volume_m3=splits["evaluation"].grid.total_volume,
        benchmarks=[baseline, KDE], preplanned_contrasts=contrasts, architecture_outcomes=results,
        monthly_resamples=5000, monthly_resample_seed=20261121))
    print(f"{runs.site} historical positive outcomes: " + ", ".join(f"{a}={n['positive']}" for a, n in results.items()), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=tuple(SITE_NAME), required=True)
    parser.add_argument("--stage", choices=("select", "evaluate"), required=True)
    args = parser.parse_args()
    runs = Runs(args.site)
    names = ("validation",) if args.stage == "select" else SPLITS
    splits, spans, catalogue_audit = load_splits(args.site, names)
    training_hash, inputs, completions = runs.validation_provenance()
    if args.stage == "select":
        select(runs, splits["validation"], training_hash, inputs, catalogue_audit)
    else:
        evaluate(runs, splits, spans, training_hash, inputs, catalogue_audit, completions)


if __name__ == "__main__":
    main()
