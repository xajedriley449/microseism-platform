"""Stream native 1208 probability fields into exact event scores after validation freeze."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import train_energy_v4 as core
from energy_v4_1208_native_data import load_1208_native_study
from energy_v4_native_rank import score_uniform_mass
from external_1208_data import load_external
from replay_data import ROOT, SEEDS, read_rows
from score_energy_v4 import BUDGETS, BUDGET_METRICS, paired_tables, primary_result, run_costs, summarize
from spatial_metrics import Grid, density_nll, kde_mass
from train_energy_v4_1208_native import OUT, frozen_cnn_path, registration


ARMS = core.ARMS
HISTORICAL = "history_frozen_xyz_ms_cnn"
KDE = "equal_kde"


def read_frozen_cnn():
    entries = {}
    for seed in SEEDS:
        kept = {(r["split"], r["date"], r["event_id"]): float(r["density_nll"])
                for r in read_rows(frozen_cnn_path(seed)) if r["view"] == "XYZ" and r["arm"] == "XYZ_MS"}
        if len(kept) != 56 + 105:
            raise ValueError("Frozen 1208 XYZ_MS seed does not cover canonical validation and holdout")
        entries[seed] = kept
    return entries


def event_rows(split, method, date, target, cells, volumes, scores):
    rows = []
    for i, (event_id, source_row, cell) in enumerate(zip(target.cd_event_ids, target.cd_source_rows, cells, strict=True)):
        row = dict(split=split, method=method, date=date, event_id=event_id, source_row=int(source_row),
                   energy_band="C", iz=int(cell[0]), iy=int(cell[1]), ix=int(cell[2]), volume_m3=float(volumes[i]),
                   density_nll=float(scores["density_nll"][i]), density_rank=None,
                   **{name: None for name in BUDGET_METRICS})
        for name, values in scores.items():
            row[name] = values[i].item()
        rows.append(row)
    return rows


def kde_scores(grid, points, data, target):
    ab = [data.catalog_days[d].xyz_m[data.catalog_days[d].bands < 2] for d in target.history_days]
    mass = kde_mass(grid, np.concatenate(ab)[:, ::-1], 40, 5, 1e-4)
    return score_uniform_mass(mass, points, grid)


def validation_seed_mass(folder, dates):
    with np.load(folder / "validation_fields.npz", allow_pickle=False) as archive:
        if list(dict.fromkeys(archive["dates"].tolist())) != list(dates):
            raise ValueError("Selected validation event dates do not match the frozen queue")
        return {d: archive["event_mass"][archive["dates"] == d] for d in dates}


@torch.inference_mode()
def forecast_group(study, split, date, data, models, arm, indices, volumes, validation):
    inputs, _ = data.get([date])
    ensemble = np.zeros(study.geo.shape, dtype=np.float64)
    seed_scores = {}
    for seed in SEEDS:
        field = core.checked_mass(core.predict(models[arm, seed], inputs))[0]
        total = field.sum(dtype=np.float64)
        individual = field[indices].astype(np.float64) / total
        if split == "validation" and not np.allclose(individual, validation[arm, seed][date], rtol=2e-5, atol=1e-12):
            raise ValueError(f"Validation event probability differs from selected field on {date}/{arm}/{seed}")
        seed_scores[f"{arm}_seed{seed}"] = {"density_nll": density_nll(individual, volumes)}
        np.add(ensemble, field.astype(np.float64) / (total * len(SEEDS)), out=ensemble)
    return ensemble, seed_scores


def lock_scoring(hash_, selection):
    files = ("score_energy_v4_1208_native.py", "score_energy_v4.py", "energy_v4_native_rank.py", "spatial_metrics.py")
    obj = dict(training_protocol_sha256=hash_, selection_sha256=selection,
               scoring_sha256={name: core.sha(ROOT / name) for name in files}, source_timing="validation frozen before issue and scoring")
    path = OUT / "scoring_lock.json"
    if path.is_file() and core.read_json(path) != obj:
        raise ValueError("Streaming scoring differs from locked method")
    if not path.is_file():
        core.write_json(path, obj)
    return core.sha(path)


def write_report(summary, paired, primary):
    table = {r["method"]: r for r in summary if r["split"] == "evaluation"}
    labels = {"two_band": "两档 A+B / C+D", "four_band": "四档 A / B / C / D", KDE: "等权历史 AB KDE",
              HISTORICAL: "历史冻结 XYZ_MS 堆叠 CNN"}
    row = next(r for r in paired if (r["split"], r["method"], r["reference"], r["metric"])
               == ("evaluation", "four_band", "two_band", "density_nll"))
    lines = ["# 石拉乌素 1208 · 原生 5 m 历史复核", "",
             f"留后 105 个事件均为 C 级。四档减两档密度 NLL 为 {row['delta']:+.4f}，"
             f"95% 月块区间 [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]。"
             f"{primary['seeds_better']}/3 个同种子差值为负，"
             f"{'达到' if primary['positive_historical'] else '未达到'}事前历史改善标准。", "",
             "| 方法 | NLL | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 |", "|---|---:|---:|---:|---:|---:|"]
    for method, label in labels.items():
        score = table[method]
        hits = [f"{score[f'hit_{budget}']}/105" if score[f"hit_{budget}"] is not None else "—" for budget in BUDGETS]
        lines.append(f"| {label} | {score['density_nll']:.4f} | " + " | ".join(hits) + " |")
    lines += ["", "## 逐种子留后 NLL", "", "| 种子 | 两档 | 四档 | 四减两 |", "|---:|---:|---:|---:|"]
    for seed in SEEDS:
        a, b = (table[f"{arm}_seed{seed}"]["density_nll"] for arm in ARMS)
        lines.append(f"| {seed} | {a:.4f} | {b:.4f} | {b-a:+.4f} |")
    lines += ["", "24 个验证正日和 65 个留后正日逐日在原 149×149×693 全域生成预测并评分。"
              "概率质量先跨种子平均，事件密度按 125 m³ 除算。全域密度排名使用稳定体素索引处理并列。"
              "原始逐震日分片在 `raw/`，合并见 `event_scores.csv`。",
              "原 XYZ_MS 堆叠 CNN 的同一事件密度来自冻结档案，先平均各随机种子的事件密度。"
              "历史档案只列 NLL。本轮 ConvGRU 为字面分档的同架构重新训练。", "",
              "复现入口为 `train_energy_v4_1208_native.py --stage probe`、`--stage train` 和 `score_energy_v4_1208_native.py`。", ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    study = load_1208_native_study()
    protocol_hash = registration(study)
    if not (OUT / "selection.json").is_file():
        raise ValueError("Validation checkpoint selection must already be frozen")
    selection = core.freeze_checkpoints(OUT, study, 5, protocol_hash)
    score_hash = lock_scoring(protocol_hash, selection)
    data, _, _ = load_external()
    grid = Grid((study.geo.z_edges, study.geo.y_edges, study.geo.x_edges))
    frozen = read_frozen_cnn()
    device = torch.device("cuda")
    splits = ("validation", "evaluation")
    source_dates = study.dates["validation"] + study.dates["evaluation"]
    inputs = {arm: core.EnergyBatches(study, source_dates, arm, device, labels=False) for arm in ARMS}
    models, validation, completions = {}, {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = OUT / "training" / f"{arm}_seed{seed}"
            identity = core.run_identity(study, 5, protocol_hash, arm, seed)
            models[arm, seed] = core.get_model(study, 5, identity, folder, device).eval()
            validation[arm, seed] = validation_seed_mass(folder, study.dates["validation"])
            completions[folder.name] = core.read_json(folder / "completion.json")
    scores = {split: defaultdict(list) for split in splits}
    digests = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for split in splits:
            directory = OUT / "raw" / split
            directory.mkdir(parents=True, exist_ok=True)
            for n, date in enumerate(study.dates[split], start=1):
                target = data.days[date]
                points = target.cd_xyz_m[:, ::-1]
                cells = grid.indices(points)
                if not np.array_equal(cells, target.cd_zyx) or not np.all(data.catalog_days[date].bands[data.catalog_days[date].bands >= 2] == 2):
                    raise ValueError(f"Expected canonical all-C XYZ targets on {date}")
                index = tuple(cells.T)
                volumes = grid.volume[index]
                work = {KDE: pool.submit(kde_scores, grid, points, data, target)}
                day = {}
                for arm in ARMS:
                    field, seed_scores = forecast_group(study, split, date, inputs[arm], models, arm, index, volumes, validation)
                    work[arm] = pool.submit(score_uniform_mass, field, points, grid)
                    day.update(seed_scores)
                log_density = -np.array([[frozen[seed][split, date, event] for event in target.cd_event_ids] for seed in SEEDS])
                day[HISTORICAL] = {"density_nll": -np.logaddexp.reduce(log_density, axis=0) + np.log(len(SEEDS))}
                day.update({method: task.result() for method, task in work.items()})
                rows = []
                for method, values in day.items():
                    items = event_rows(split, method, date, target, cells, volumes, values)
                    rows.extend(items)
                    scores[split][method].extend(items)
                daily_path = directory / f"{date}.csv"
                core.write_csv(daily_path, rows)
                digests[daily_path.relative_to(OUT).as_posix()] = core.sha(daily_path)
                if n % 5 == 0 or n == len(study.dates[split]):
                    print(f"1208_5m {split} {n}/{len(study.dates[split])} scored days", flush=True)
    spans = {key: data.config["splits"][key] for key in splits}
    summary, daily = summarize(scores, read_rows(OUT / "issue_eligibility.csv"), spans)
    contrast = [("four_band", "two_band"), *((arm, base) for arm in ARMS for base in (KDE, HISTORICAL)),
                *((f"four_band_seed{seed}", f"two_band_seed{seed}") for seed in SEEDS)]
    paired, monthly = paired_tables(scores, spans, contrast)
    primary = primary_result(paired)
    core.write_csv(OUT / "summary.csv", summary)
    core.write_csv(OUT / "daily_scores.csv", daily)
    core.write_csv(OUT / "event_scores.csv", [r for methods in scores.values() for rows in methods.values() for r in rows])
    core.write_csv(OUT / "paired_nll.csv", [r for r in paired if r["metric"] == "density_nll"])
    core.write_csv(OUT / "paired_budget_metrics.csv", [r for r in paired if r["metric"] != "density_nll"])
    core.write_csv(OUT / "monthly_scores.csv", monthly)
    core.write_csv(OUT / "run_costs.csv", run_costs(completions))
    core.write_json(OUT / "score_audit.json", dict(selection_sha256=selection, score_lock_sha256=score_hash,
        per_day_event_receipts_sha256=digests, streams_only_positive_event_dates=True, primary=primary,
        expected={"validation": 56, "evaluation": 105}, grid_shape_zyx=grid.shape))
    write_report(summary, paired, primary)


if __name__ == "__main__":
    main()
