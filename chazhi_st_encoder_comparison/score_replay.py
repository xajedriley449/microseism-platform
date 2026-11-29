"""Score all matched arms, frozen references, and KDE on the shared XYZ grid."""

from __future__ import annotations

import itertools
import json

import numpy as np

from replay_data import EXPECTED, LOOKBACK, SEEDS, load_replay
from spatial_metrics import Grid, kde_mass, mix_mass, paired_monthly_interval, select_fusion_weight
from train_encoders import ARMS, OUT, write_csv, write_json


SPLITS = ("validation", "evaluation")
MONTHS = {"validation": ("2022-01", "2023-01"), "evaluation": ("2023-01", "2024-02")}
BUDGETS = (0.01, 0.025, 0.05, 0.10)
KDE = "equal_kde"
T_ACTUAL = "frozen_t_actual"
T_LAGGED = "frozen_t_dminus2_masked"
LABELS = {"convgru": "ConvGRU", "stack_cnn": "九日堆叠 CNN", "temporal_conv": "轻量时间卷积",
          KDE: "等权历史 KDE", T_ACTUAL: "冻结 T · 目标日实绩", T_LAGGED: "冻结 T · D−2，掩蔽当天作业"}


def label(method):
    if method.startswith("fusion_"):
        return f"KDE 融合 {LABELS[method.removeprefix('fusion_')]}"
    return LABELS.get(method, method)


def normalized(values, grid, days):
    if values.shape != (days, *grid.shape) or not np.isfinite(values).all() or np.min(values) < 0:
        raise ValueError("Probability field has invalid shape or values")
    totals = values.sum(axis=(1, 2, 3), dtype=np.float64, keepdims=True)
    if not np.allclose(totals, 1, atol=2e-5, rtol=0):
        raise ValueError("Probability fields must sum to one before scoring")
    return values / totals


class Comparison:
    def __init__(self, replay):
        self.replay = replay
        self.grid = Grid(tuple(getattr(replay.geometry, f"{a}_edges") for a in "zyx"))
        self.days = np.concatenate([replay.days[s] for s in SPLITS])
        self.dates = replay.dates[self.days]
        self.targets = [[event for event in replay.events[day] if event.band >= 2] for day in self.days]
        self.points = [np.asarray([e.xyz[::-1] for e in events]) for events in self.targets]
        self.scores = {}

    def kde(self):
        return np.stack([kde_mass(self.grid, [e.xyz[::-1]
                         for events in self.replay.events[day - LOOKBACK:day] for e in events if e.band < 2])
                         for day in self.days])

    def score(self, method, fields):
        results = {s: [] for s in SPLITS}
        validation_days = EXPECTED["validation"][0]
        for i, (date, events, points, field) in enumerate(zip(self.dates, self.targets, self.points, fields, strict=True)):
            split = "validation" if i < validation_days else "evaluation"
            cells = self.grid.indices(points)
            if not np.array_equal(cells, [e.cell for e in events]):
                raise ValueError(f"Event indexing differs from canonical nested grid on {date}")
            scores = self.grid.score(field, points, budgets=BUDGETS)
            for j, event in enumerate(events):
                results[split].append(dict(method=method, split=split, date=date, event_id=event.event_id,
                    source_row=event.source_row, energy_band="CD"[event.band - 2],
                    iz=event.cell[0], iy=event.cell[1], ix=event.cell[2],
                    probability_mass=float(field[event.cell]), volume_m3=float(self.grid.volume[event.cell]),
                    **{k: v[j].item() for k, v in scores.items()}))
        for split, rows in results.items():
            if len(rows) != EXPECTED[split][1] or any(not np.isfinite(r["density_nll"]) for r in rows):
                raise ValueError(f"Invalid scoring denominator for {method}/{split}")
        self.scores[method] = results

    def nll(self, method, split):
        return np.array([r["density_nll"] for r in self.scores[method][split]])

    def check_dates(self, dates):
        if not np.array_equal(dates, self.dates):
            raise ValueError("Forecast dates differ from canonical date order")

    def frozen(self):
        with np.load(OUT / "frozen_fields.npz", allow_pickle=False) as archive:
            self.check_dates(archive["dates"])
            if not all(np.array_equal(archive[f"{a}_edges"], e) for a, e in zip("zyx", self.grid.edges)):
                raise ValueError("Frozen T archive uses different physical boundaries")
            return {T_ACTUAL: normalized(archive["actual"], self.grid, len(self.days)),
                    T_LAGGED: normalized(archive["lagged"], self.grid, len(self.days))}

    def ensemble(self, arm, protocol_hash):
        run_summaries = []
        total = np.zeros((len(self.days), *self.grid.shape), dtype=np.float64)
        for seed in SEEDS:
            method = f"{arm}_seed{seed}"
            path = OUT / "training" / method
            run = json.loads((path / "completion.json").read_text(encoding="utf-8"))
            if run["identity"] != {"protocol_sha256": protocol_hash, "arm": arm, "seed": seed}:
                raise ValueError(f"Training output identity differs for {method}")
            with np.load(path / "fields.npz", allow_pickle=False) as archive:
                self.check_dates(archive["dates"])
                fields = normalized(archive["mass"], self.grid, len(self.days))
            self.score(method, fields)
            total += fields / len(SEEDS)
            run_summaries.append(dict(arm=arm, seed=seed, **{k: v for k, v in run.items() if k != "identity"}))
        return total, run_summaries

    def summarize(self):
        rows = []
        for method, results in self.scores.items():
            for split, values in results.items():
                row = dict(method=method, split=split, active_days=len({r["date"] for r in values}),
                           events=len(values), density_nll=float(self.nll(method, split).mean()))
                for budget in BUDGETS:
                    suffix = f"{100 * budget:g}"
                    hit = f"hit_{suffix}"
                    distance = f"distance_{suffix}_m"
                    row[hit] = sum(r[hit] for r in values)
                    row[distance] = float(np.mean([r[distance] for r in values]))
                rows.append(row)
        return rows

    def contrasts(self, pairs):
        rows = []
        for left, right in pairs:
            for split in SPLITS:
                a, b = self.scores[left][split], self.scores[right][split]
                keys = [(r["date"], r["event_id"]) for r in a]
                if keys != [(r["date"], r["event_id"]) for r in b]:
                    raise ValueError(f"Unpaired contrast for {left} - {right}")
                dates = [day for day, _ in keys]
                change = self.nll(left, split) - self.nll(right, split)
                months = np.arange(*(np.datetime64(d, "M") for d in MONTHS[split])).astype(str)
                lo, hi = paired_monthly_interval(dates, change, months)
                rows.append(dict(method=left, reference=right, split=split, events=len(keys),
                                 active_months=len({day[:7] for day in dates}), calendar_months=len(months),
                                 delta_nll=float(change.mean()), ci95_low=lo, ci95_high=hi))
        return rows


def report(summary, paired, runs, fusion_weights):
    lookup = {(r["split"], r["method"]): r for r in summary}
    available = list(ARMS) + [KDE, T_LAGGED, T_ACTUAL] + list(fusion_weights)
    winner = min(ARMS, key=lambda arm: lookup["evaluation", arm]["density_nll"])
    validation_winner = min(ARMS, key=lambda arm: lookup["validation", arm]["density_nll"])
    top_score = lookup["evaluation", winner]["density_nll"]
    lagged_best = min((m for m in available if m != T_ACTUAL),
                      key=lambda method: lookup["evaluation", method]["density_nll"])
    hit_best = max((m for m in available if m != T_ACTUAL),
                   key=lambda method: lookup["evaluation", method]["hit_5"])
    hit_count = lookup["evaluation", hit_best]["hit_5"]
    fusion_delta = next(row for row in paired if row["split"] == "evaluation"
                        and row["method"] == f"fusion_{winner}" and row["reference"] == KDE)
    lines = ["# 东滩 6306 次日高能矿震三维定位 · 首轮配对回放", "",
             f"留后 139 个 C+D 事件上，{label(winner)} 的三种子集成密度 NLL 为 {top_score:.4f}，在三种新训练编码器中最低。验证集三种子集成 NLL 最低的是 {label(validation_winner)}。",
             f"采用历史可用口径的全部方法中，{label(lagged_best)} 的留后 NLL 最低。{label(hit_best)} 在 5% 体积预算下命中最多，为 {hit_count}/139。",
             f"{label(winner)} 与 KDE 融合后相对等权 KDE 的留后 ΔNLL 为 {fusion_delta['delta_nll']:+.4f}，95% 月块区间为 [{fusion_delta['ci95_low']:+.4f}, {fusion_delta['ci95_high']:+.4f}]。",
             "", "## 同一评价队列", "",
             "| 方法 | 验证 NLL · 36 事件 | 留后 NLL · 139 事件 | 留后 5% 体积命中 | 留后 10% 体积命中 |",
             "|---|---:|---:|---:|---:|"]
    for method in available:
        validation = lookup["validation", method]
        evaluation = lookup["evaluation", method]
        lines.append(f"| {label(method)} | {validation['density_nll']:.4f} | {evaluation['density_nll']:.4f} | "
                     f"{evaluation['hit_5']}/139 | {evaluation['hit_10']}/139 |")
    lines += ["", "## 留后配对差值", "",
              "ΔNLL 为方法减参照，负值对方法有利。以完整日历月为块重抽 5,000 次，同一事件始终配对。留后的 13 个日历月中有 9 个月出现目标事件。", "",
              "| 方法 | 参照 | ΔNLL | 95% 月块区间 |", "|---|---|---:|---:|"]
    for pair in paired:
        if pair["split"] == "evaluation":
            lines.append(f"| {label(pair['method'])} | {label(pair['reference'])} | {pair['delta_nll']:+.4f} | "
                         f"[{pair['ci95_low']:+.4f}, {pair['ci95_high']:+.4f}] |")
    lines += ["", "## 训练与可用口径", "",
              "- 事件目录覆盖 2020-02-14 至 2024-01-18，目标为 ≥10,000 J 的 C+D 事件。训练期 164 个目标日、515 个事件，2022 年验证期 29 日、36 个事件，2023-01-01 至 2024-01-18 留后期 107 日、139 个事件。空间密度以事件为分母。",
              "- 三个新模型均使用 D−9 至 D−1 的 AB/CD 目录投影、D−8 至 D−2 日报统计、D−2 工作面位置代理和静态 170 号孔层序。日报到达历史缺失，D−2 可用是回放假设，位置来自回顾性 CAD 标定。",
              "- 42、43、44 各自用同初值的采动融合层与共同 XYZ 解码器，编码器独立随机初始化。损失与验证选轮均用 XYZ 密度 NLL 加三个边际密度 NLL 的均值。表内集成先平均三个概率质量场，再逐事件评分。",
              "- 共用物理域由原 5 m 格每三个格嵌套聚合成约 15 m，形状为 25×36×102（ZYX），保留边缘实际格宽。NLL 使用自然对数和每立方米密度。预算按体素密度排序，选区取累计体积不超过预算的完整格前缀。",
              "- 等权 KDE 对 D−9 至 D−1 的 AB 历史事件使用 40/40/80 m 高斯轴带宽，按体素积分并加 0.0001 均匀背景。融合权重从 0 到 1 步长 0.05，在 36 个验证事件上确定。",
              "- 冻结 T 使用原目标日实绩训练得到的权重。滞后回放用 D−2 位置，掩蔽当天作业，并保留 D−8 至 D−2 统计。两版分别评分。冻结 T 在原 5 m 网格前向，再聚合到共同网格。",
              "- 留后日期此前已用于研究探索。模型之间的差值适用于本工作面、当前历史窗口和约 15 m 评分尺度。", "",
              "| 编码器 | 三视图编码器参数 | 模型总参数 | 最优轮次（42 / 43 / 44） | 留后逐种子 NLL（42 / 43 / 44） |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        selected = [run for run in runs if run["arm"] == arm]
        epochs = " / ".join(str(run["best_epoch"]) for run in selected)
        seed_scores = " / ".join(f"{lookup['evaluation', f'{arm}_seed{seed}']['density_nll']:.4f}" for seed in SEEDS)
        lines.append(f"| {label(arm)} | {selected[0]['encoder_parameters']:,} | {selected[0]['parameters']:,} | {epochs} | {seed_scores} |")
    lines += ["", "融合中的模型权重为 " + "、".join(f"{label(k)} {v:.2f}" for k, v in fusion_weights.items()) + "。", "",
              "## 复现", "", "从专用项目目录按下列顺序运行。", "", "```powershell",
              "& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B frozen_reference.py",
              "& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B train_encoders.py",
              "& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B score_replay.py", "```", "",
              "配置、采动可见性、模型、逐事件分母和统计表分别参见 `protocol.json`、`mining_visibility.csv`、"
              "`training/`、`event_scores.csv`、`summary.csv`、`paired_nll.csv` 与 `fusion_selection.json`。"]
    (OUT / "首轮结果.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    protocol = json.loads((OUT / "protocol.json").read_text(encoding="utf-8"))
    comparison = Comparison(load_replay())
    kde = comparison.kde()
    comparison.score(KDE, kde)
    fields_by_method = comparison.frozen()
    runs = []
    for arm in ARMS:
        fields_by_method[arm], results = comparison.ensemble(arm, protocol["protocol_sha256"])
        runs.extend(results)
    fusion_selection = {}
    for method, fields in fields_by_method.items():
        comparison.score(method, fields)
        if method == T_ACTUAL:
            continue
        weight, candidates = select_fusion_weight(comparison.nll(KDE, "validation"), comparison.nll(method, "validation"))
        fusion = f"fusion_{method}"
        mixture = mix_mass(kde, fields, weight)
        comparison.score(fusion, mixture)
        if not np.isclose(comparison.nll(fusion, "validation").mean(), candidates[weight], atol=1e-9):
            raise ValueError(f"Integrated fusion and validation event score disagree for {method}")
        fusion_selection[fusion] = dict(neural_weight=weight, candidates_validation_nll=candidates)
    pairs = (list(itertools.combinations(ARMS, 2))
             + [(arm, baseline) for arm in ARMS for baseline in (KDE, T_LAGGED)]
             + [(T_LAGGED, KDE), (T_LAGGED, T_ACTUAL)]
             + [(method, KDE) for method in fusion_selection])
    summary = comparison.summarize()
    paired = comparison.contrasts(pairs)
    write_csv(OUT / "event_scores.csv", [r for splits in comparison.scores.values() for rows in splits.values() for r in rows])
    write_csv(OUT / "summary.csv", summary)
    write_csv(OUT / "paired_nll.csv", paired)
    write_csv(OUT / "runs.csv", runs)
    write_json(OUT / "fusion_selection.json", fusion_selection)
    report(summary, paired, runs, {k: v["neural_weight"] for k, v in fusion_selection.items()})
    for row in summary:
        if row["split"] == "evaluation" and "_seed" not in row["method"]:
            print(f"{row['method']}: NLL={row['density_nll']:.5f}, hit5={row['hit_5']}/{row['events']}", flush=True)


if __name__ == "__main__":
    main()
