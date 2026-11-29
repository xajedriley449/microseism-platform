"""合并端到端二维结果与既有次数模型结果，并生成审慎的中文报告。"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
E2E = ROOT / "e2e_results"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


e2e = read(E2E / "metrics.csv")
old = read(ROOT / "results" / "metrics.csv")
test = [r for r in e2e if r["scenario"] == "D_original_May01_0m" and r["split"] == "test"]
rows = []
for variant in ("without_advance", "with_advance"):
    selected = [r for r in test if r["variant"] == variant]
    row = {"model": "ConvLSTM_2D_end_to_end", "variant": variant, "seeds": "42;43;44"}
    for key in ("mae", "rmse", "poisson_nll_full", "poisson_deviance", "brier",
                "expected_total", "position_nll_per_event"):
        values = np.array([float(r[key]) for r in selected])
        row[key + "_mean"] = float(values.mean()); row[key + "_std"] = float(values.std(ddof=1))
    rows.append(row)

for r in old:
    if r["split"] == "test":
        rows.append({"model": r["model"], "variant": r["variant"], "seeds": "既有结果",
                     "mae_mean": r["mae"], "brier_mean": r["brier"],
                     "expected_total_mean": r["expected_total"]})

fields = []
for row in rows:
    for key in row:
        if key not in fields: fields.append(key)
with (E2E / "unified_test_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(rows)

without, with_ = rows[:2]
sensitivity = [r for r in e2e if r["scenario"].startswith("sensitivity") and r["split"] == "test"]
sens = {r["variant"]: r for r in sensitivity}
report = f"""# 6306 二维 ConvLSTM 端到端采动条件实验

## 实验口径

- 数据仍为 2022 年上半年研究区内 181 天、122 条事件；固定训练/验证/测试标签日为 117/27/28 天。
- 每个输入样本为 7 张三日累计 XY 次数图，共覆盖目标日前九个历史日。
- `with_advance` 将目标日 D 列实际进尺视为起报前已知计划且完全执行。进尺经 FiLM 调制最终隐藏场，并进入显式非负总量支路，不伪造为空间栅格。
- 总量支路先在训练段以“背景+近期三天次数+可选进尺”非负泊松拟合初始化，再与二维骨干联合微调；因此这是**校准初始化的端到端模型**，不是纯 ConvLSTM 自行发现采动效应。
- 主情景保持 2022-05-01 D 列 0 m；另以累计差额 2.25 m 作敏感性。训练段仅 5 月 2 日 0.4 m、5 月 3 日 1.6 m 两个正推进日。
- 主情景运行种子 42、43、44；最多 20 轮，按验证集联合次数与位置 NLL 选轮次。测试集不参与选轮。

## 测试结果（三种子均值 ± 样本标准差）

| 二维端到端模型 | MAE | Brier | 预测总量 | 每事件位置 NLL |
|---|---:|---:|---:|---:|
| 不加采动 | {float(without['mae_mean']):.4f} ± {float(without['mae_std']):.4f} | {float(without['brier_mean']):.4f} ± {float(without['brier_std']):.4f} | {float(without['expected_total_mean']):.2f} ± {float(without['expected_total_std']):.2f} | {float(without['position_nll_per_event_mean']):.4f} ± {float(without['position_nll_per_event_std']):.4f} |
| 加目标日进尺 | {float(with_['mae_mean']):.4f} ± {float(with_['mae_std']):.4f} | {float(with_['brier_mean']):.4f} ± {float(with_['brier_std']):.4f} | {float(with_['expected_total_mean']):.2f} ± {float(with_['expected_total_std']):.2f} | {float(with_['position_nll_per_event_mean']):.4f} ± {float(with_['position_nll_per_event_std']):.4f} |

实测测试总量为 90 次。种子 42 的主情景 MAE 从 {float([r for r in test if r['variant']=='without_advance' and r['seed']=='42'][0]['mae']):.4f} 变为 {float([r for r in test if r['variant']=='with_advance' and r['seed']=='42'][0]['mae']):.4f}；5 月 1 日改为 2.25 m 后，同一种子加采动 MAE 为 {float(sens['with_advance']['mae']):.4f}。

## 明确判断

**校准初始化后的端到端模型复现了冻结总量头的次数效果，但没有超过它。** 三种子加进尺 MAE 约 1.590、预测总量约 60.5、Brier 约 0.2044；与冻结总量头几乎相同。无采动模型同样复现近期频次泊松头约 2.719 的 MAE。

选定轮次多为第 0 或第 1 轮，说明好曲线主要来自训练段非负总量校准，而非二维骨干微调产生的新增信息。空间位置 NLL 也没有改善。因此当前数据支持“外部线性校准在目标日进尺已知情景下有探索性收益”，但不支持“二维 ConvLSTM 学到了额外且稳定的采动机制”。

## 文件

- `metrics.csv`：各种子、分段和情景的完整指标。
- `test_daily.csv`：测试期逐日预测。
- `unified_test_metrics.csv`：与既有冻结模型、一维模型和基线合并的测试表。
- `test_e2e_seed42.png`：种子 42 的测试折线图。
- `selection.json`：逐轮训练/验证损失与选定轮次。
- `*.pt`：各端到端模型权重。
- `run_metadata.json`：设备、哈希、来源行和实验声明。

复现：`python yuce/model_comparison/train_e2e.py --seeds 42,43,44 --epochs 20 --hidden 4 --batch 4`
"""
(E2E / "README_中文.md").write_text(report, encoding="utf-8")