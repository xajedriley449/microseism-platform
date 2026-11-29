"""Freeze 1208 validation choices and score the paired historical evaluation on CPU."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

from external_1208_data import EXPECTED, EXTERNAL, REVIEW, load_external
from spatial_metrics import (
    DEFAULT_BUDGETS,
    Grid,
    density_nll,
    kde_event_mass,
    kde_mass,
    mix_mass,
    paired_monthly_interval,
    select_fusion_weight,
)
from train_encoders import write_csv, write_json


ARMS = ("convgru", "stack_cnn")
SEEDS = (42, 43, 44)
KDE = "equal_kde"
SPLITS = ("validation", "evaluation")
CANDIDATES = tuple(itertools.product(("AB", "CD"), (20, 40, 80, 160), (5, 10, 20, 40, 80)))
CONTRASTS = (("stack_cnn", "convgru"), *((arm, KDE) for arm in ARMS),
             *((f"fusion_{arm}", KDE) for arm in ARMS),
             *((f"stack_cnn_seed{seed}", f"convgru_seed{seed}") for seed in SEEDS))
BACKGROUND = 1e-4
INTERVAL_SEED = 20261121
RESAMPLES = 5000
TRANSLATIONS = {"stack_cnn": "九日堆叠 CNN", "convgru": "ConvGRU", "equal_kde": "等权历史 KDE",
                "fusion_stack_cnn": "CNN 融合 KDE", "fusion_convgru": "ConvGRU 融合 KDE"}


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_directory(arm, seed):
    return EXTERNAL / "training" / f"{arm}_seed{seed}"


def validation_provenance():
    files = {"../protocol.md": sha256(REVIEW / "protocol.md"),
             "../../score_1208_review.py": sha256(Path(__file__).resolve()),
             "../../spatial_metrics.py": sha256(Path(__file__).with_name("spatial_metrics.py"))}
    protocols = set()
    completions = {}
    for arm, seed in itertools.product(ARMS, SEEDS):
        directory = run_directory(arm, seed)
        for name in ("completion.json", "validation_fields.npz"):
            path = directory / name
            files[path.relative_to(EXTERNAL).as_posix()] = sha256(path)
        completion = read_json(directory / "completion.json")
        identity = completion["identity"]
        if (identity["arm"], identity["seed"]) != (arm, seed):
            raise ValueError(f"Run identity mismatch in {directory.name}")
        protocols.add(identity["protocol_sha256"])
        completions[arm, seed] = completion
    if len(protocols) != 1:
        raise ValueError("Training runs do not use one frozen protocol")
    return protocols.pop(), files, completions


class Split:
    def __init__(self, data, grid, dates, name):
        self.data = data
        self.grid = grid
        self.dates = dates
        self.name = name
        self.indices = []
        self.points = []
        self.targets = []
        self.history = {}
        for d in dates:
            target = data.days[d]
            points = target.cd_xyz_m[:, ::-1]
            indices = grid.indices(points)
            if target.split != name or not np.array_equal(indices, target.cd_zyx // 3):
                raise ValueError(f"Invalid split or nested event indices on {d}")
            self.indices.append(tuple(indices.T))
            self.points.append(points)
            self.targets.extend((d, event_id, int(source_row), *cell) for event_id, source_row, cell in
                                zip(target.cd_event_ids, target.cd_source_rows, indices.tolist(), strict=True))
            catalogue = [data.catalog_days[day] for day in target.history_days]
            self.history[d] = {group: np.concatenate([events.xyz_m[(events.bands >= 2) == (group == "CD")]
                                                     for events in catalogue])[:, ::-1] for group in ("AB", "CD")}
        if (len(dates), len(self.targets)) != EXPECTED[name] or len({k[1] for k in self.targets}) != len(self.targets):
            raise ValueError(f"Unexpected target cohort for {name}")

    def queue_hash(self):
        return hashlib.sha256(json.dumps(self.targets, ensure_ascii=False).encode("utf-8")).hexdigest()

    def fields(self, path):
        with np.load(path, allow_pickle=False) as archive:
            dates, fields = archive["dates"], archive["mass"]
        if not np.array_equal(dates, self.dates) or fields.shape != (len(dates), *self.grid.shape):
            raise ValueError(f"Forecast grid or date order mismatch in {path}")
        totals = fields.sum(axis=(1, 2, 3), dtype=np.float64, keepdims=True)
        if not np.isfinite(fields).all() or np.min(fields) < 0 or not np.allclose(totals, 1, rtol=0, atol=2e-5):
            raise ValueError(f"Invalid probability mass in {path}")
        return fields, totals.ravel()

    def event_nll(self, fields, totals):
        return np.concatenate([density_nll(field[index] / total, self.grid.volume[index])
                               for field, total, index in zip(fields, totals, self.indices, strict=True)])

    def kde_event_nll(self, candidate):
        group, xy, z = candidate
        nll = []
        fallback_days = 0
        for day, indices in zip(self.dates, self.indices, strict=True):
            history = self.history[day][group]
            mass = kde_event_mass(self.grid, history, np.column_stack(indices), xy, z, BACKGROUND)
            fallback_days += not len(history)
            nll.append(density_nll(mass, self.grid.volume[indices]))
        return np.concatenate(nll), fallback_days

    def score_day(self, field, pos):
        if not np.isfinite(field).all() or np.min(field) < 0:
            raise ValueError(f"Invalid normalized field for {self.name}/{self.dates[pos]}")
        return self.grid.score(field, self.points[pos], DEFAULT_BUDGETS)

    def rows(self, method, day_scores):
        scores = {key: np.concatenate([result[key] for result in day_scores]) for key in day_scores[0]}
        if any(len(values) != len(self.targets) or not np.isfinite(values).all() for values in scores.values()):
            raise ValueError(f"Nonfinite or unmatched per-event results for {self.name}/{method}")
        keys = ("date", "event_id", "source_row", "iz", "iy", "ix")
        return [dict(split=self.name, method=method, **dict(zip(keys, target, strict=True)),
                     volume_m3=float(self.grid.volume[target[-3:]]),
                     **{key: values[i].item() for key, values in scores.items()})
                for i, target in enumerate(self.targets)]


def select(split, training_hash, inputs):
    nll, fallback = {}, {}
    for candidate in CANDIDATES:
        nll[candidate], fallback[candidate] = split.kde_event_nll(candidate)
    candidate = min(CANDIDATES, key=lambda k: (float(nll[k].mean()), k))
    kde_rows = [dict(group=k[0], sigma_xy_m=k[1], sigma_z_m=k[2], fallback_days=fallback[k],
                     validation_density_nll=float(nll[k].mean()), selected=k == candidate) for k in CANDIDATES]
    group, xy, z = candidate
    fusion, fusion_rows = {}, []
    for arm in ARMS:
        ensemble_mass = np.zeros(len(split.targets), dtype=np.float64)
        for seed in SEEDS:
            path = run_directory(arm, seed) / "validation_fields.npz"
            fields, totals = split.fields(path)
            ensemble_mass += np.concatenate([field[index].astype(np.float64) / total
                                              for field, total, index in zip(fields, totals, split.indices, strict=True)]) / len(SEEDS)
        volumes = np.concatenate([split.grid.volume[index] for index in split.indices])
        weight, scores = select_fusion_weight(nll[candidate], density_nll(ensemble_mass, volumes))
        fusion[arm] = dict(neural_weight=weight, validation_density_nll=scores[weight])
        fusion_rows.extend(dict(arm=arm, neural_weight=w, validation_density_nll=loss, selected=w == weight)
                           for w, loss in scores.items())
    selection = dict(stage="validation_only", evaluation_used_for_selection=False,
                     training_protocol_sha256=training_hash, validation_input_sha256=inputs,
                     validation_event_queue_sha256=split.queue_hash(), validation_events=len(split.targets),
                     validation_days=len(split.dates), kde_candidate_count=len(CANDIDATES),
                     uniform_volume_background=BACKGROUND,
                     kde=dict(group=group, sigma_xy_m=xy, sigma_z_m=z,
                              validation_density_nll=float(nll[candidate].mean())), fusion=fusion)
    path = EXTERNAL / "selection.json"
    if path.is_file() and read_json(path) != selection:
        raise ValueError("Existing frozen validation selection differs from the recomputation")
    write_csv(EXTERNAL / "kde_validation_candidates.csv", kde_rows)
    write_csv(EXTERNAL / "fusion_validation_candidates.csv", fusion_rows)
    if not path.is_file():
        write_json(path, selection)
    print(f"Frozen 56-event validation selection: KDE={candidate}, neural weights="
          f"{ {arm: item['neural_weight'] for arm, item in fusion.items()} }", flush=True)


def validate_receipts(selection_hash, completions):
    hashes = {}
    for (arm, seed), completion in completions.items():
        directory = run_directory(arm, seed)
        receipt_path = directory / "evaluation_receipt.json"
        receipt = read_json(receipt_path)
        if receipt["selection_sha256"] != selection_hash or receipt["identity"] != completion["identity"]:
            raise ValueError(f"Evaluation identity differs from frozen selection or training for {directory.name}")
        field_path = directory / "evaluation_fields.npz"
        if receipt["evaluation_fields_sha256"] != sha256(field_path):
            raise ValueError(f"Evaluation field checksum mismatch in {directory.name}")
        hashes[receipt_path.relative_to(EXTERNAL).as_posix()] = sha256(receipt_path)
        hashes[field_path.relative_to(EXTERNAL).as_posix()] = receipt["evaluation_fields_sha256"]
    return hashes


def score_split(split, selection):
    result = {}
    kernel = selection["kde"]
    kde = [kde_mass(split.grid, split.history[d][kernel["group"]],
                    kernel["sigma_xy_m"], kernel["sigma_z_m"], BACKGROUND) for d in split.dates]
    result[KDE] = split.rows(KDE, [split.score_day(field, i) for i, field in enumerate(kde)])
    for arm in ARMS:
        ensemble = np.zeros((len(split.dates), *split.grid.shape), dtype=np.float64)
        for seed in SEEDS:
            method = f"{arm}_seed{seed}"
            fields, totals = split.fields(run_directory(arm, seed) / f"{split.name}_fields.npz")
            scores = []
            for i, (field, total) in enumerate(zip(fields, totals, strict=True)):
                mass = field.astype(np.float64) / total
                ensemble[i] += mass / len(SEEDS)
                scores.append(split.score_day(mass, i))
            result[method] = split.rows(method, scores)
            del fields
        result[arm] = split.rows(arm, [split.score_day(field, i) for i, field in enumerate(ensemble)])
        fusion = f"fusion_{arm}"
        weight = selection["fusion"][arm]["neural_weight"]
        result[fusion] = split.rows(fusion, [split.score_day(mix_mass(k, m, weight), i)
                                            for i, (k, m) in enumerate(zip(kde, ensemble, strict=True))])
        del ensemble
        print(f"Scored {split.name} {arm}, 3 seeds and both ensemble fields", flush=True)
    return result


def mean_nll(rows):
    return float(np.mean([r["density_nll"] for r in rows]))


def summarize(scores):
    result = []
    for split, methods in scores.items():
        for method, rows in methods.items():
            row = dict(split=split, method=method, positive_days=len({r["date"] for r in rows}), events=len(rows),
                       density_nll=mean_nll(rows))
            for pct in (5, 10):
                hit = f"hit_{pct}"
                distance = f"distance_{pct}_m"
                row[hit] = sum(r[hit] for r in rows)
                row[distance] = float(np.mean([r[distance] for r in rows]))
            result.append(row)
    return result


def paired_tables(data, scores):
    paired, monthly = [], []
    for split, methods in scores.items():
        start, stop = (np.datetime64(day, "M") for day in data.config["splits"][split])
        months = np.arange(start, stop + 1).astype(str)
        for method, reference in CONTRASTS:
            a, b = methods[method], methods[reference]
            keys = [(r["date"], r["event_id"], r["source_row"]) for r in a]
            if keys != [(r["date"], r["event_id"], r["source_row"]) for r in b]:
                raise ValueError("Attempt to compare forecasts on unmatched event keys")
            dates = np.array([r[0] for r in keys])
            a_nll = np.array([r["density_nll"] for r in a])
            b_nll = np.array([r["density_nll"] for r in b])
            deltas = a_nll - b_nll
            scope = dict(split=split, method=method, reference=reference)
            lo, hi = (paired_monthly_interval(dates, deltas, months, RESAMPLES, INTERVAL_SEED)
                      if split == "evaluation" else (None, None))
            paired.append(dict(**scope, events=len(keys), calendar_months=len(months),
                               delta_nll=float(deltas.mean()), ci95_low=lo, ci95_high=hi))
            for month in months:
                includes = np.char.startswith(dates, month)
                count = int(includes.sum())
                monthly.append(dict(**scope, month=month, events=count,
                                    method_nll=float(a_nll[includes].mean()) if count else None,
                                    reference_nll=float(b_nll[includes].mean()) if count else None,
                                    delta_nll=float(deltas[includes].mean()) if count else None))
    return paired, monthly


def report(selection, summary, paired, monthly, completions):
    evaluation = {r["method"]: r for r in summary if r["split"] == "evaluation"}
    validation = {r["method"]: r for r in summary if r["split"] == "validation"}
    primary, *others = [r for r in paired if r["split"] == "evaluation"]
    seed_pairs = [r for r in others if "_seed" in r["method"]]
    seed_favor = sum(r["delta_nll"] < 0 for r in seed_pairs)
    positive = primary["delta_nll"] < 0 and primary["ci95_high"] < 0 and seed_favor >= 2
    txt = ["# 石拉乌素 1208 · 跨工作面编码器历史复核", "",
           f"CNN−ConvGRU 的留后逐事件 XYZ 密度 NLL 差为 {primary['delta_nll']:+.4f}，"
           f"95% 月块区间 [{primary['ci95_low']:+.4f}, {primary['ci95_high']:+.4f}]，"
           f"{seed_favor}/3 个同种子差值为负。固定阳性判据{'已达到' if positive else '未达到'}。", "",
           "训练为 52 个正日、83 事件，3 月验证为 24 个正日、56 事件，4–7 月留后为 65 个正日、105 事件。以下集成先平均三个种子的概率质量，再按真实格体积逐事件评分。", "",
           "| 方法 | 验证 NLL · 56 事件 | 留后 NLL · 105 事件 | 留后 5% 命中 / 平均距离（m） | 留后 10% 命中 / 平均距离（m） |",
           "|---|---:|---:|---:|---:|"]
    for method, name in TRANSLATIONS.items():
        v, e = validation[method], evaluation[method]
        txt.append(f"| {name} | {v['density_nll']:.4f} | {e['density_nll']:.4f} | "
                   f"{e['hit_5']}/105 / {e['distance_5_m']:.2f} | {e['hit_10']}/105 / {e['distance_10_m']:.2f} |")
    txt += ["", "## 留后配对差值", "", "| 方法 | 参照 | ΔNLL | 95% 月块区间 |", "|---|---|---:|---:|"]
    for row in [primary, *others]:
        method = TRANSLATIONS.get(row["method"], row["method"])
        reference = TRANSLATIONS.get(row["reference"], row["reference"])
        txt.append(f"| {method} | {reference} | {row['delta_nll']:+.4f} | [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] |")
    txt += ["", "| 留后月 | 事件 | CNN−ConvGRU ΔNLL |", "|---|---:|---:|"]
    for row in monthly:
        if (row["split"], row["method"], row["reference"]) == ("evaluation", "stack_cnn", "convgru"):
            delta = f"{row['delta_nll']:+.4f}" if row["events"] else "—"
            txt.append(f"| {row['month']} | {row['events']} | {delta} |")
    txt += ["", "## 逐种子与验证选轮", "",
            "| 编码器 | 种子 | 检查点轮次 | 模型总参数 | 三视图编码器参数 | 验证 NLL | 留后 NLL |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for (arm, seed), entry in completions.items():
        method = f"{arm}_seed{seed}"
        txt.append(f"| {TRANSLATIONS[arm]} | {seed} | {entry['best_epoch']} | {entry['parameters']:,} | "
                   f"{entry['encoder_parameters']:,} | {validation[method]['density_nll']:.4f} | "
                   f"{evaluation[method]['density_nll']:.4f} |")
    kde = selection["kde"]
    weights = selection["fusion"]
    txt += ["", f"验证冻结的等权 KDE 使用 {kde['group']}，XY/Z 带宽 {kde['sigma_xy_m']}/{kde['sigma_z_m']} m。"
            f"ConvGRU 和 CNN 进入各自融合的神经场权重分别为 {weights['convgru']['neural_weight']:.2f} 和 "
            f"{weights['stack_cnn']['neural_weight']:.2f}。", "",
            "1208 留后日期此前已用于研究探索。D−2 可用属于日报回放假设，共用格网约 15 m，K47 静态层序是沿用原标高约定的代理。"
            "月块区间基于四个真实留后月。跨工作面证据的适用边界是这两次历史回放。", "",
            "固定方案见 `../protocol.md`。候选、选择、输入哈希、逐事件与逐月结果都在本目录。", ""]
    temp = EXTERNAL / "report.tmp"
    temp.write_text("\n".join(txt), encoding="utf-8")
    temp.replace(EXTERNAL / "report.md")
    return positive


def evaluate(data, grid, splits, training_hash, inputs, completions):
    selection_path = EXTERNAL / "selection.json"
    selection = read_json(selection_path)
    if (selection["stage"] != "validation_only" or selection["evaluation_used_for_selection"] is not False
            or selection["training_protocol_sha256"] != training_hash
            or selection["validation_input_sha256"] != inputs
            or selection["validation_event_queue_sha256"] != splits["validation"].queue_hash()):
        raise ValueError("Frozen validation inputs differ from the current review")
    selection_hash = sha256(selection_path)
    evaluation_hashes = validate_receipts(selection_hash, completions)
    scores = {name: score_split(splits[name], selection) for name in SPLITS}
    summary = summarize(scores)
    paired, monthly = paired_tables(data, scores)
    for method, expected in [(KDE, selection["kde"]["validation_density_nll"]),
                             *((f"fusion_{arm}", selection["fusion"][arm]["validation_density_nll"]) for arm in ARMS)]:
        if not np.isclose(mean_nll(scores["validation"][method]), expected, atol=1e-9, rtol=0):
            raise ValueError(f"Validation integrated and frozen score disagree for {method}")
    write_csv(EXTERNAL / "event_scores.csv", [r for m in scores.values() for rows in m.values() for r in rows])
    write_csv(EXTERNAL / "summary.csv", summary)
    write_csv(EXTERNAL / "paired_nll.csv", paired)
    write_csv(EXTERNAL / "monthly_nll.csv", monthly)
    positive = report(selection, summary, paired, monthly, completions)
    write_json(EXTERNAL / "score_audit.json", dict(selection_sha256=selection_hash,
               evaluation_inputs_sha256=evaluation_hashes, evaluation_event_queue_sha256=splits["evaluation"].queue_hash(),
               positive_historical_replication=positive, grid_shape_zyx=grid.shape, volume_m3=grid.total_volume,
               events={s: len(split.targets) for s, split in splits.items()},
               all_preplanned_contrasts=CONTRASTS, n_month_resamples=RESAMPLES, interval_seed=INTERVAL_SEED))
    for row in summary:
        if row["split"] == "evaluation" and "_seed" not in row["method"]:
            print(f"{row['method']}: NLL={row['density_nll']:.6f}; 5%={row['hit_5']}/105", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("select", "evaluate"))
    args = parser.parse_args()
    data, geometry, dates = load_external()
    grid = Grid((geometry.z_edges, geometry.y_edges, geometry.x_edges))
    names = ("validation",) if args.stage == "select" else SPLITS
    splits = {name: Split(data, grid, dates[name], name) for name in names}
    training_hash, inputs, completions = validation_provenance()
    if args.stage == "select":
        select(splits["validation"], training_hash, inputs)
    else:
        evaluate(data, grid, splits, training_hash, inputs, completions)


if __name__ == "__main__":
    main()
