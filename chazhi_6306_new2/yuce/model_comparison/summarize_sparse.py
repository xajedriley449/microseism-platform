"""汇总稀疏空间实验并生成中文技术说明。"""
import csv
import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sparse_results"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


rows = read_csv(OUT / "metrics.csv")
test = [row for row in rows if row["split"] == "test"]
cells = {"dense_5m": 107*304, "partial_5m": 107*304, "dense_20m": 27*76}
summary = []
for model in cells:
    for variant in ("without_advance", "with_advance"):
        selected = [row for row in test if row["model"] == model and row["variant"] == variant]
        result = {"model": model, "variant": variant, "seeds": "42;43;44"}
        for key in ("mae", "brier", "expected_total", "position_nll_per_event"):
            values = np.array([float(row[key]) for row in selected])
            result[key+"_mean"] = float(values.mean())
            result[key+"_std"] = float(values.std(ddof=1))
        # 对应格网上均匀位置分布的每事件 NLL 为 log(格数)。正值表示优于均匀。
        result["spatial_gain_over_uniform_nats_per_event"] = (
            math.log(cells[model]) - result["position_nll_per_event_mean"])
        summary.append(result)

with (OUT / "summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
    writer.writeheader(); writer.writerows(summary)

audit = json.loads((OUT / "sparsity_audit.json").read_text(encoding="utf-8"))
selection = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))


def item(model, variant):
    return next(row for row in summary if row["model"] == model and row["variant"] == variant)


report = f"""# 6306 稀疏空间 ConvLSTM 对照实验

## 1. “校准初始化的端到端模型”究竟是什么

模型由两个相互连接但职责不同的部分组成：

1. **二维空间骨干**：7 张三日累计次数图依次进入 ConvLSTM，得到最终隐藏场；1×1 卷积把隐藏场解码为 XY 位置 logits，经全格网 softmax 得到位置概率图。
2. **显式总量支路**：预测率写成

   `softplus(二维隐藏场总量头) + 非负系数×近三天日均次数 + 非负系数×目标日进尺`。

3. **校准初始化**：在训练段先用非负泊松似然拟合“背景、近期次数、可选进尺”三个标量系数，把它们作为第 0 轮初始化。随后所有参数与二维骨干共同反向传播，最多微调 20 轮。
4. **验证选轮**：第 0～20 轮统一按验证集 `次数 NLL + 0.1×位置 NLL` 选择。测试集不参与选轮。
5. **采动输入**：目标日实际进尺仅代表“起报前已知计划且计划完全执行”的回测情景。它一方面进入非负总量支路，另一方面用 FiLM 调制最终隐藏场，因此理论上也可改变空间概率。

它被称为“端到端”，是因为初始化后总量支路、FiLM、ConvLSTM 和空间头都在同一损失下联合求梯度；但本次选定轮次多为第 0～数轮，因此次数效果主要来自显式校准，不能说二维网络自行学出了采动规律。

## 2. 稀疏程度

5 m 格网共有 {audit['total_cells_5m']:,} 格。训练样本的三日累计输入帧：

- 平均非零比例：{audit['train']['frame_nonzero_fraction_mean']:.8f}；
- 非零格中位数：{audit['train']['frame_nonzero_cells_median']:.0f}；最大仅 {audit['train']['frame_nonzero_cells_max']}；
- {audit['train']['frames']} 张训练帧中有 {audit['train']['zero_frames']} 张全零；
- 单日训练标签非零比例仅 {audit['train']['target_nonzero_fraction']:.8f}。

因此普通 3×3 卷积绝大多数位置只看到零，空间监督又只有训练段 16 个事件，网络容易退化为接近均匀的位置概率。

## 3. 实际比较的稀疏应对方案

### A. dense_5m

原始 5 m、107×304 格网上的普通 ConvLSTM，作为对照。

### B. partial_5m

使用“支持度归一化部分卷积”：每一帧以非零事件格作为支持掩膜，仅卷积有支持的邻域，并按有效邻域格数归一化；掩膜随循环向邻域传播。

**局限**：经典部分卷积针对缺失像素，而本任务的零通常表示真实的“该格无事件”，不是未知值。因此该方案只是检验“忽略大量零背景是否有帮助”，不能默认比普通卷积更符合点过程物理。

### C. dense_20m

将相邻 4×4 个 5 m 格严格求和为约 20 m 格，得到 27×76 格；122 个事件全部守恒，边缘不足 4 格的部分保留，不把域外事件补入边界。粗格网提高单格支持度，但牺牲空间分辨率。

## 4. 测试结果（三种子均值 ± 标准差）

| 模型 | 采动 | MAE | Brier | 预测总量 | 位置 NLL/事件 | 相对均匀空间增益 |
|---|---|---:|---:|---:|---:|---:|
"""
labels = {"dense_5m": "普通卷积 5 m", "partial_5m": "部分卷积 5 m", "dense_20m": "普通卷积 20 m"}
for row in summary:
    report += (f"| {labels[row['model']]} | {'加' if row['variant']=='with_advance' else '不加'} | "
               f"{row['mae_mean']:.4f} ± {row['mae_std']:.4f} | "
               f"{row['brier_mean']:.4f} ± {row['brier_std']:.4f} | "
               f"{row['expected_total_mean']:.2f} ± {row['expected_total_std']:.2f} | "
               f"{row['position_nll_per_event_mean']:.4f} ± {row['position_nll_per_event_std']:.4f} | "
               f"{row['spatial_gain_over_uniform_nats_per_event']:.4f} nats/事件 |\n")

partial = item("partial_5m", "with_advance")
dense = item("dense_5m", "with_advance")
coarse = item("dense_20m", "with_advance")
report += f"""

不同格网的原始位置 NLL 不能直接比较，因为均匀基线分别是 `log(32528)` 与 `log(2052)`；上表最后一列已扣除相应均匀基线，正值才表示空间学习增益。

## 5. 明确判断

1. **次数结果几乎不受空间编码方式影响。** 三种模型加进尺 MAE 都约 1.590、预测总量都约 60.5，因为次数主要由相同的训练段标量校准支路决定。
2. **部分卷积只有极小、且不稳定的空间改善。** 加进尺时，其平均相对均匀空间增益为 {partial['spatial_gain_over_uniform_nats_per_event']:.4f} nats/事件；普通 5 m 为 {dense['spatial_gain_over_uniform_nats_per_event']:.4f}。量级太小，不能认为已解决空间定位。
3. **20 m 聚合也未产生稳定空间技能。** 平均相对均匀增益为 {coarse['spatial_gain_over_uniform_nats_per_event']:.4f} nats/事件；个别种子有改善，但另一些种子验证选择第 0 轮，接近均匀预测。
4. 当前真正瓶颈不是卷积算子，而是训练段只有 16 个空间事件、绝大多数输入帧全零，且测试期空间分布明显不同。仅换稀疏卷积无法创造空间监督。

更合理的后续优先级是：扩展有因果保证的训练时间范围；在声明带宽下将点事件转换为核密度目标并做带宽敏感性；或直接使用连续空间点过程/事件坐标似然。不能用测试事件拟合核或工作面关系。

## 6. 图和结果文件

每个空间模型均有两张图（不加/加进尺），每张图同时包含：

- 测试期逐日预测次数与真实标签曲线；
- 测试期累计 XY 真实标签图；
- 测试期累计 XY 预测期望图。

文件名为 `dense_5m__*.png`、`partial_5m__*.png`、`dense_20m__*.png`。一维模型没有空间输出，其已有独立 PNG 仅比较逐日次数预测与真实标签。
"""
(OUT / "README_中文.md").write_text(report, encoding="utf-8")