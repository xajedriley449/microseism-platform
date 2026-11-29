"""Score the locked two-band versus four-band next-day XYZ experiment on CPU."""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
from collections import defaultdict

import numpy as np

from replay_data import CANONICAL, ROOT, SEEDS, domain_edges, read_rows
from score_1208_review import read_json, sha256
from score_v3 import BANDWIDTH_Z, KDE, Runs as ArchivedRuns, SPLITS, load_splits
from spatial_metrics import Grid, density_nll, kde_mass, paired_monthly_interval
from train_encoders import write_csv, write_json


OUT = ROOT / "results/paired_v4_energy_groups"
V3 = ROOT / "results/paired_v3_temporal_volume"
SOURCE_6306 = ROOT.parent / "chazhi_6306_new6"
SOURCE_T_FIELDS = ROOT.parent / "chazhi_6306_new4"
SOURCE_T_MANIFEST = SOURCE_6306 / "imported_results/triview_joint_field_v1/fields_manifest.csv"
SOURCE_T_LAGGED = SOURCE_6306 / "results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
ARMS = ("two_band", "four_band")
FROZEN_GRU = "frozen_convgru"
ACTUAL_T = "history_frozen_t_actual"
LAGGED_T = "history_frozen_t_dminus2"
FRACTIONS = (0.01, 0.025, 0.05, 0.10)
BUDGETS = tuple(f"{fraction * 100:g}" for fraction in FRACTIONS)
BUDGET_METRICS = tuple(metric for percent in BUDGETS for metric in (f"hit_{percent}", f"distance_{percent}_m"))
METRICS = ("density_nll", *BUDGET_METRICS)
SEED_METHODS = tuple(f"{arm}_seed{seed}" for arm, seed in itertools.product(ARMS, SEEDS))
ARM_LABEL = {"two_band": "两档 A+B / C+D", "four_band": "四档 A / B / C / D", KDE: "等权 AB 历史 KDE",
             FROZEN_GRU: "已存同网格 ConvGRU", ACTUAL_T: "历史冻结 T · 目标日实绩",
             LAGGED_T: "历史冻结 T · D−2 输入替换"}


def scoring_inputs(site, grid_m, names):
    splits, spans, catalogue_audit = load_splits(site, names)
    bands = {}
    if site == "1208":
        data = next(iter(splits.values())).data
        for split in splits.values():
            for date in split.dates:
                catalog = data.catalog_days[date]
                bands.update({(date, event): int(band) for event, band in zip(catalog.event_ids, catalog.bands, strict=True)})
        return splits, spans, catalogue_audit, bands

    canonical = {(row["split"], row["date"], row["event_id"]): row for row in read_rows(CANONICAL)}
    if grid_m == 5:
        _, x, y, z = domain_edges()
        grid = Grid((z, y, x))
    for name, split in splits.items():
        if grid_m == 5:
            split.grid = grid
            split.indices = [tuple(grid.indices(points).T) for points in split.points]
        cells = np.concatenate([np.column_stack(idx) for idx in split.indices])
        expected = [canonical[name, day, event] for day, event, *_ in split.targets]
        for target, row, cell in zip(split.targets, expected, cells, strict=True):
            day, event, source_row, *_ = target
            restored = np.array([int(row[axis]) for axis in ("iz", "iy", "ix")])
            if grid_m == 15:
                restored = restored // 3
            if source_row != int(row["source_row"]) or not np.array_equal(cell, restored):
                raise ValueError(f"Canonical target source or cell mismatch at {name}/{day}/{event}")
            bands[day, event] = int(row["energy_band"])
        split.targets = [(*target[:3], *map(int, cell)) for target, cell in zip(split.targets, cells, strict=True)]
    return splits, spans, catalogue_audit, bands


def normalized_field(field, grid, context):
    mass = np.asarray(field, dtype=np.float64)
    z = mass.sum()
    if mass.shape != grid.shape or not np.isfinite(mass).all() or mass.min() < 0 or not np.isclose(z, 1, rtol=0, atol=2e-5):
        raise ValueError(f"Invalid probability mass in {context}")
    return mass / z


def attach_rows(split, method, day_scores, bands):
    rows = split.rows(method, day_scores)
    for row in rows:
        row["energy_band"] = "ABCD"[bands[row["date"], row["event_id"]]]
        for field in BUDGET_METRICS:
            row.setdefault(field, None)
    return rows


def metric_summary(rows):
    result = {"events": len(rows), "density_nll": float(np.mean([row["density_nll"] for row in rows])) if rows else None}
    for percent in BUDGETS:
        hit, distance = f"hit_{percent}", f"distance_{percent}_m"
        result[hit] = sum(row[hit] for row in rows) if rows and rows[0][hit] is not None else None
        result[distance] = float(np.mean([row[distance] for row in rows])) if rows and rows[0][distance] is not None else None
    return result


def summarize(scores, issue_rows, spans):
    summary, daily = [], []
    eligible = {row["date"]: row["issued"] == "1" for row in issue_rows}
    for split, methods in scores.items():
        start, end = (np.datetime64(date, "D") for date in spans[split])
        all_days = np.arange(start, end + 1).astype(str)
        for method, rows in methods.items():
            by_day = defaultdict(list)
            for row in rows:
                by_day[row["date"]].append(row)
            summary.append(dict(split=split, method=method, scored_days=len(by_day), **metric_summary(rows)))
            for date in all_days:
                issue = eligible.get(date) if method.startswith(ARMS) and split == "evaluation" else None
                daily.append(dict(split=split, method=method, date=str(date), issued=issue,
                                  **metric_summary(by_day.get(date, ()))))
    return summary, daily


def paired_tables(scores, spans, contrasts):
    pairs, monthly = [], []
    for split, methods in scores.items():
        first, last = (np.datetime64(date, "M") for date in spans[split])
        months = np.arange(first, last + 1).astype(str)
        for candidate, reference in contrasts:
            left, right = methods[candidate], methods[reference]
            keys = [(row["date"], row["event_id"], row["source_row"]) for row in left]
            if keys != [(row["date"], row["event_id"], row["source_row"]) for row in right]:
                raise ValueError(f"Unmatched scored events in {candidate} vs {reference}")
            dates = np.array([date for date, *_ in keys])
            for metric in METRICS:
                if left[0][metric] is None or right[0][metric] is None:
                    continue
                a, b = (np.array([r[metric] for r in part], dtype=np.float64) for part in (left, right))
                delta = a - b
                lo, hi = paired_monthly_interval(dates, delta, months) if split == "evaluation" else (None, None)
                scope = dict(split=split, method=candidate, reference=reference, metric=metric)
                pairs.append(dict(**scope, events=len(delta), calendar_months=len(months),
                                  delta=float(delta.mean()), ci95_low=lo, ci95_high=hi))
                for month in months:
                    present = np.char.startswith(dates, month)
                    count = int(present.sum())
                    monthly.append(dict(**scope, month=month, events=count,
                                        method_value=float(a[present].mean()) if count else None,
                                        reference_value=float(b[present].mean()) if count else None,
                                        delta=float(delta[present].mean()) if count else None))
    return pairs, monthly


class Archive:
    """Open the validation-only receipt and retrieve untouched probability fields by issue day."""

    def __init__(self, site, grid_m, grid):
        self.site = site
        self.grid_m = grid_m
        self.output = OUT / f"{site}_{grid_m}m"
        plan, protocol_path, selection_path = OUT / "protocol.md", self.output / "training_protocol.json", self.output / "selection.json"
        self.protocol = read_json(protocol_path)
        protocol_sha = self.protocol["protocol_sha256"]
        selection = read_json(selection_path)
        if (selection.get("stage") != "validation_only" or selection.get("evaluation_used_for_selection") is not False
                or (selection.get("site"), selection.get("grid_m")) != (site, grid_m)
                or selection.get("protocol_sha256") != protocol_sha
                or selection.get("paired_contrast") != "four_band minus two_band"
                or selection.get("kde") != {"group": "AB", "sigma_xy_m": 40,
                                               "sigma_z_m": BANDWIDTH_Z[site], "background": 1e-4}):
            raise ValueError("Validation was not frozen against the active protocol before field issuance")
        edges = self.protocol["grid_edges_xyz_m"]
        if list(grid.shape) != self.protocol["grid_shape_zyx"] or not all(np.array_equal(grid.edges[i], edges[axis])
                                                                 for i, axis in enumerate("zyx")):
            raise ValueError("Scoring geometry does not have the exact frozen training cell edges")

        ledger_path = self.output / "issued_dates.csv"
        eligibility_path = self.output / "issue_eligibility.csv"
        ledger = read_rows(ledger_path)
        self.issue_rows = read_rows(eligibility_path)
        self.issue_dates = [row["date"] for row in ledger]
        inherited_issue = V3 / site / "issued_dates.csv"
        inherited_eligibility = V3 / site / "issue_eligibility.csv"
        if (ledger != read_rows(inherited_issue) or self.issue_rows != read_rows(inherited_eligibility)
                or self.issue_dates != [row["date"] for row in self.issue_rows if row["issued"] == "1"]
                or [int(row["index"]) for row in ledger] != list(range(len(ledger)))):
            raise ValueError("The v4 issue ledger differs from the fixed v3 origin-only eligibility")
        self.issue_idx = {date: i for i, date in enumerate(self.issue_dates)}
        if len(self.issue_idx) != len(ledger):
            raise ValueError("Duplicate original issue dates")
        paths = [protocol_path, selection_path, plan, ledger_path, eligibility_path, self.output / "normalization.json", inherited_issue,
                 inherited_eligibility, ROOT / "score_energy_v4.py", ROOT / "score_v3.py",
                 ROOT / "score_1208_review.py", ROOT / "spatial_metrics.py"]
        self.hashes = {str(path): sha256(path) for path in paths}
        if self.protocol.get("plan_sha256") != self.hashes[str(plan)]:
            raise ValueError("Protocol hash differs from the prior registration")

        self.completions, self.heldout = {}, {}
        for arm, seed in itertools.product(ARMS, SEEDS):
            method = f"{arm}_seed{seed}"
            directory = self.output / "training" / method
            files = [directory / name for name in ("completion.json", "best.pt", "history.csv", "validation_fields.npz",
                                                  "evaluation_receipt.json", "all_issued_mass.npy")]
            self.hashes.update({str(path): sha256(path) for path in files})
            completion = read_json(files[0])
            identity = {"protocol_sha256": protocol_sha, "site": site, "grid_m": grid_m, "arm": arm, "seed": seed}
            receipt = read_json(files[4])
            if (completion["identity"] != identity or receipt["identity"] != identity
                    or receipt["selection_sha256"] != self.hashes[str(selection_path)]
                    or receipt["all_issued_mass_sha256"] != self.hashes[str(files[5])]
                    or receipt["issue_count"] != len(self.issue_dates)):
                raise ValueError(f"Frozen selection, field or receipt changed for {method}")
            if completion.get("best_checkpoint_sha256", self.hashes[str(files[1])]) != self.hashes[str(files[1])]:
                raise ValueError(f"Validation-selected checkpoint changed for {method}")
            frozen_run = dict(completion_sha256=self.hashes[str(files[0])], best_checkpoint_sha256=self.hashes[str(files[1])],
                              validation_fields_sha256=self.hashes[str(files[3])], best_epoch=completion["best_epoch"])
            if selection["runs"][method] != frozen_run:
                raise ValueError(f"Validation frozen record no longer matches artifacts for {method}")
            self.completions[method] = completion
            mass = np.load(files[5], mmap_mode="r", allow_pickle=False)
            if mass.shape != (len(ledger), *grid.shape):
                raise ValueError(f"Original issue array shape differs from dates/geometry for {method}")
            self.heldout[method] = mass
        for seed in SEEDS:
            completions = [self.completions[f"{arm}_seed{seed}"] for arm in ARMS]
            counts = [row["parameters"] for row in completions]
            initial = {row["common_initial_sha256"] for row in completions}
            if counts[0] != counts[1] or len(initial) != 1:
                raise ValueError(f"Parameter counts or tensor initializations differ for seed {seed}")

    def fields(self, split):
        if split.name == "validation":
            validation = {}
            for method in SEED_METHODS:
                path = self.output / "training" / method / "validation_fields.npz"
                with np.load(path, allow_pickle=False) as chosen:
                    if (not np.array_equal(chosen["dates"], split.dates)
                            or (mass := chosen["mass"]).shape != (len(split.dates), *split.grid.shape)):
                        raise ValueError(f"Forecast grid or date order differs from validation cohort in {path}")
                    validation[method] = mass
            return validation, {date: i for i, date in enumerate(split.dates)}
        if not set(split.dates).issubset(self.issue_idx):
            raise ValueError("A scoring date lacks a pre-origin issue field")
        return self.heldout, self.issue_idx


class HistoricalReferences:
    def __init__(self, site, grid_m, hashes):
        self.site = site
        self.grid_m = grid_m
        self.hashes = hashes
        self.archived = ArchivedRuns(site)
        if site == "6306" and grid_m == 5:
            self.t_records = defaultdict(list)
            for row in read_rows(SOURCE_T_MANIFEST):
                if row["arm"] == "T":
                    self.t_records[row["split"], row["date"]].append(row)
            self.lagged_nll = {}
            for row in read_rows(SOURCE_T_LAGGED):
                if row["method"] == "T_Dminus2_geometry" and row["view"] == "XYZ" and float(row["budget"]) == 0.05:
                    key = (row["split"], row["date"], row["event_id"], int(row["source_row"]))
                    if key in self.lagged_nll:
                        raise ValueError("Duplicate native archived lagged T score")
                    self.lagged_nll[key] = float(row["density_nll"])
            for path in (SOURCE_T_MANIFEST, SOURCE_T_LAGGED):
                hashes[str(path)] = sha256(path)

    def fixed_fields(self, split):
        if self.grid_m == 5:
            return {}
        arrays = []
        for seed in SEEDS:
            source = self.archived.field_path("convgru", seed, split.name)
            self.hashes[str(source)] = sha256(source)
            mass, totals = self.archived.read_fields("convgru", seed, split)
            arrays.append((mass, totals))
        result = {FROZEN_GRU: arrays}
        if self.site == "6306":
            path = self.archived.previous / "frozen_fields.npz"
            self.hashes[str(path)] = sha256(path)
            with np.load(path, allow_pickle=False) as frozen:
                dates = frozen["dates"]
                ix = np.searchsorted(dates, split.dates)
                if (np.any(ix >= len(dates)) or not np.array_equal(dates[ix], split.dates)
                        or not all(np.array_equal(frozen[f"{axis}_edges"], edge)
                                   for axis, edge in zip("zyx", split.grid.edges, strict=True))):
                    raise ValueError("Original 6306 frozen T archive is not on the v4 cohort geometry")
                result[ACTUAL_T] = frozen["actual"][ix]
                result[LAGGED_T] = frozen["lagged"][ix]
        return result

    def native_actual(self, split, date):
        rows = self.t_records[split.name, date]
        if len(rows) != 3 or {int(row["seed"]) for row in rows} != set(SEEDS):
            raise ValueError(f"Native T actual source requires three seed fields for {date}")
        total = np.zeros(split.grid.shape, dtype=np.float64)
        for row in rows:
            path = SOURCE_T_FIELDS / row["path"]
            contents = path.read_bytes()
            digest = hashlib.sha256(contents).hexdigest()
            if digest != row["sha256"]:
                raise ValueError(f"Native T historical archive hash differs: {path}")
            self.hashes[str(path)] = digest
            with np.load(io.BytesIO(contents), allow_pickle=False) as archived:
                mass = archived["probability"]
                if mass.shape != split.grid.shape or not np.isfinite(mass).all() or mass.min() < 0:
                    raise ValueError(f"Invalid native T field in {path}")
                total += mass
        return normalized_field(total / len(rows), split.grid, f"historical T/{date}")

    def native_lagged_rows(self, split, bands):
        day_scores = []
        start = 0
        for points in split.points:
            keys = [(split.name, date, event, source) for date, event, source, *_ in split.targets[start:start + len(points)]]
            day_scores.append({"density_nll": np.array([self.lagged_nll[key] for key in keys])})
            start += len(points)
        return attach_rows(split, LAGGED_T, day_scores, bands)


def score_split(archive, split, historical, bands):
    grid = split.grid
    fields, offsets = archive.fields(split)
    old = historical.fixed_fields(split)
    scores = defaultdict(list)
    for i, (date, points, indices) in enumerate(zip(split.dates, split.points, split.indices, strict=True)):
        kde = kde_mass(grid, split.history[date]["AB"], 40, BANDWIDTH_Z[archive.site], 1e-4)
        scores[KDE].append(grid.score(kde, points, FRACTIONS))
        for arm in ARMS:
            ensemble = np.zeros(grid.shape, dtype=np.float64)
            for seed in SEEDS:
                method = f"{arm}_seed{seed}"
                mass = normalized_field(fields[method][offsets[date]], grid, f"{method}/{date}")
                scores[method].append({"density_nll": density_nll(mass[indices], grid.volume[indices])})
                ensemble += mass / len(SEEDS)
            scores[arm].append(grid.score(ensemble, points, FRACTIONS))
        if archive.grid_m == 5:
            scores[ACTUAL_T].append(grid.score(historical.native_actual(split, date), points, FRACTIONS))
        else:
            for method, arrays in old.items():
                if method == FROZEN_GRU:
                    mass = sum(values[i].astype(np.float64) / (totals[i] * len(arrays)) for values, totals in arrays)
                else:
                    mass = normalized_field(arrays[i], grid, f"{method}/{date}")
                scores[method].append(grid.score(mass, points, FRACTIONS))
        if (i + 1) % 20 == 0 or i + 1 == len(split.dates):
            print(f"{archive.site}/{archive.grid_m} m {split.name}: scored {i + 1}/{len(split.dates)} event days", flush=True)
    result = {method: attach_rows(split, method, rows, bands) for method, rows in scores.items()}
    if archive.grid_m == 5:
        result[LAGGED_T] = historical.native_lagged_rows(split, bands)
    return result


def run_costs(completions):
    rows = []
    for arm, seed in itertools.product(ARMS, SEEDS):
        note = completions[f"{arm}_seed{seed}"]
        rows.append(dict(method=arm, seed=seed, parameters=note["parameters"],
                         best_epoch=note["best_epoch"], epochs=note["epochs"], seconds=note.get("seconds"),
                         peak_cuda_allocated_mib=note.get("peak_cuda_allocated_mib"),
                         validation_composite_nll=note.get("validation_composite_nll")))
    return rows


def primary_result(paired):
    heldout = {(row["method"], row["reference"], row["metric"]): row for row in paired if row["split"] == "evaluation"}
    primary = heldout["four_band", "two_band", "density_nll"]
    seed_rows = [heldout[f"four_band_seed{seed}", f"two_band_seed{seed}", "density_nll"] for seed in SEEDS]
    seeds_better = sum(row["delta"] < 0 for row in seed_rows)
    meets = primary["ci95_high"] < 0 and seeds_better >= 2
    return dict(**primary, seeds_better=seeds_better, positive_historical=meets)


def score_report(archive, summary, paired, monthly, costs, primary, score_totals):
    lookup = {(row["split"], row["method"]): row for row in summary}
    val_n, eval_n = (lookup[split, KDE]["events"] for split in SPLITS)
    has_new_signal = "达到事前历史改善门槛" if primary["positive_historical"] else "未达到事前历史改善门槛"
    site_label = "石拉乌素 1208" if archive.site == "1208" else "东滩 6306"
    lines = [f"# {site_label} · {archive.grid_m} m 能量分档历史对照", "",
             f"四档减两档的留后 XYZ 密度 NLL 为 {primary['delta']:+.4f}，"
             f"95% 月块区间 [{primary['ci95_low']:+.4f}, {primary['ci95_high']:+.4f}]，"
             f"{primary['seeds_better']}/3 同种子 NLL 较低。结果{has_new_signal}。", "",
             f"验证 {val_n} 事件，留后 {eval_n} 事件。三种子先平均格概率质量，再按每立方米计算自然对数密度 NLL。"
             f"两臂各 {len(archive.issue_dates)}/{len(archive.issue_rows)} 起报日有完整原始概率场。", "",
             "| 方法 | 验证 NLL | 留后 NLL | 1% 命中 / 均距 m | 2.5% 命中 / 均距 m | 5% 命中 / 均距 m | 10% 命中 / 均距 m |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for method in (*ARMS, KDE, FROZEN_GRU, ACTUAL_T, LAGGED_T):
        if ("evaluation", method) not in lookup:
            continue
        v, e = (lookup[split, method] for split in SPLITS)
        budgets = [f"{e[f'hit_{p}']}/{eval_n} / {e[f'distance_{p}_m']:.2f}" if e[f'hit_{p}'] is not None else "—"
                   for p in BUDGETS]
        lines.append(f"| {ARM_LABEL[method]} | {v['density_nll']:.4f} | {e['density_nll']:.4f} | " + " | ".join(budgets) + " |")
    lines += ["", "## 配对差值与留后月份", "",
              "四档减两档。NLL 与距离差为负、命中差为正时方向有利于四档。命中差以百分点报告。", "",
              "| 指标 | 留后差值 | 95% 月块区间 |", "|---|---:|---:|"]
    for row in paired:
        if (row["split"], row["method"], row["reference"]) == ("evaluation", "four_band", "two_band"):
            factor = 100 if row["metric"].startswith("hit_") else 1
            delta, lo, hi = [row[k] * factor for k in ("delta", "ci95_low", "ci95_high")]
            lines.append(f"| {row['metric']} | {delta:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "| 留后月份 | 事件 | 四减两 NLL | 1% 命中差，百分点 | 5% 命中差，百分点 |",
              "|---|---:|---:|---:|---:|"]
    month_rows = {(row["month"], row["metric"]): row for row in monthly
                  if (row["split"], row["method"], row["reference"]) == ("evaluation", "four_band", "two_band")}
    for month in sorted({month for month, _ in month_rows}):
        nll, hit_1, hit_5 = (month_rows[month, metric] for metric in ("density_nll", "hit_1", "hit_5"))
        body = f"{nll['delta']:+.4f} | {hit_1['delta'] * 100:+.2f} | {hit_5['delta'] * 100:+.2f}" if nll["events"] else "— | — | —"
        lines.append(f"| {month} | {nll['events']} | {body} |")

    lines += ["", "## 逐种子与训练成本", "",
              "| 种子 | 两档留后 NLL | 四档留后 NLL | 四减两 NLL | 95% 月块区间 | 总参数 | 两档/四档选轮 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    costs = {(row["method"], row["seed"]): row for row in costs}
    for seed in SEEDS:
        two, four = (lookup["evaluation", f"{arm}_seed{seed}"]["density_nll"] for arm in ARMS)
        pair = next(row for row in paired if (row["split"], row["method"], row["reference"], row["metric"]) ==
                    ("evaluation", f"four_band_seed{seed}", f"two_band_seed{seed}", "density_nll"))
        epochs = "/".join(str(costs[arm, seed]["best_epoch"]) for arm in ARMS)
        lines.append(f"| {seed} | {two:.4f} | {four:.4f} | {pair['delta']:+.4f} | "
                     f"[{pair['ci95_low']:+.4f}, {pair['ci95_high']:+.4f}] | {costs['two_band', seed]['parameters']:,} | {epochs} |")
    lines += ["", f"留后事件构成为 {score_totals['C']} 个 C 级、{score_totals['D']} 个 D 级。"
              "起报日目录只看 D−9 到 D−1，D−2 日报可用性为历史假设。"
              "预算格按密度降序及稳定索引排列，累计体积严格不超过上限。距离按全事件平均，命中距离为零。"]
    if archive.grid_m == 5:
        lines.append("原生 5 m 的目标日实绩 T 按已存三种子原场重算。D−2 输入替换 T 采用已存原网格 NLL，"
                     "其历史预算选格规则不同，表中保留 NLL。两类冻结 T 均为历史参照。")
    elif archive.site == "6306":
        lines.append("冻结 T 的目标日实绩和已冻结权重 D−2 输入替换分别列为历史参照。")
    lines += ["", "月块区间来自完整留后自然月的 5,000 次事件加权配对重抽。全部结果均属既有留后期历史回放。",
              "", "复现 CPU 评分时在本路线项目目录执行。", "", "```powershell",
              f"& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B score_energy_v4.py --site {archive.site} --grid-m {archive.grid_m}",
              "```", ""]
    target = archive.output / "report.md"
    temporary = target.with_suffix(".tmp")
    temporary.write_text("\n".join(lines), encoding="utf-8")
    temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=("1208", "6306"), required=True)
    parser.add_argument("--grid-m", type=int, choices=(5, 15), default=15)
    args = parser.parse_args()
    if args.site == "1208" and args.grid_m != 15:
        parser.error("1208 uses its locked 15 m grid")
    splits, spans, audit, bands = scoring_inputs(args.site, args.grid_m, SPLITS)
    grid = splits["evaluation"].grid
    archive = Archive(args.site, args.grid_m, grid)
    historical = HistoricalReferences(args.site, args.grid_m, archive.hashes)
    scores = {name: score_split(archive, split, historical, bands) for name, split in splits.items()}
    pairs = [("four_band", "two_band"), *((arm, KDE) for arm in ARMS),
             *((f"four_band_seed{s}", f"two_band_seed{s}") for s in SEEDS)]
    if args.grid_m == 15:
        pairs.extend((arm, FROZEN_GRU) for arm in ARMS)
    summary, daily = summarize(scores, archive.issue_rows, spans)
    paired, monthly = paired_tables(scores, spans, pairs)
    primary = primary_result(paired)
    cost = run_costs(archive.completions)
    output = archive.output
    all_rows = [row for methods in scores.values() for rows in methods.values() for row in rows]
    score_totals = {letter: sum(row["energy_band"] == letter for row in scores["evaluation"][KDE]) for letter in "CD"}
    write_csv(output / "event_scores.csv", all_rows)
    write_csv(output / "daily_scores.csv", daily)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired_nll.csv", [row for row in paired if row["metric"] == "density_nll"])
    write_csv(output / "paired_budget_metrics.csv", [row for row in paired if row["metric"] != "density_nll"])
    write_csv(output / "monthly_scores.csv", monthly)
    write_csv(output / "run_costs.csv", cost)
    score_report(archive, summary, paired, monthly, cost, primary, score_totals)
    write_json(output / "score_audit.json", dict(site=args.site, grid_m=args.grid_m, grid_shape_zyx=grid.shape,
        physical_volume_m3=grid.total_volume, fixed_issue_days=len(archive.issue_dates), issue_calendar_days=len(archive.issue_rows),
        event_counts={name: len(split.targets) for name, split in splits.items()}, heldout_events_by_band=score_totals,
        event_queue_sha256={name: split.queue_hash() for name, split in splits.items()}, catalogue_input_audit=audit,
        baseline_kde=dict(group="AB", sigma_xy_m=40, sigma_z_m=BANDWIDTH_Z[args.site], background=1e-4),
        primary=primary, primary_contrasts=pairs, budget_fractions=FRACTIONS, artifact_sha256=archive.hashes,
        monthly_resamples=5000, monthly_resample_seed=20261121))
    print(f"{args.site}/{args.grid_m} m four-two held-out NLL {primary['delta']:+.6f}, "
          f"95% [{primary['ci95_low']:+.6f}, {primary['ci95_high']:+.6f}], "
          f"seeds {primary['seeds_better']}/3. Positive: {primary['positive_historical']}", flush=True)


if __name__ == "__main__":
    main()
