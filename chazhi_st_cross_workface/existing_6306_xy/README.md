# 既有 6306 纯 XY 权重迁移至 1208

6306 纯历史 `N` 模型的三个原始检查点在 1208 冻结队列上直接推理。每种子保留原模型权重和源训练期标准化，用四个 6306 日期回放校验后迁入 1208 的平面诊断网格。三种子源回放最大概率质量差 `1.8×10⁻¹⁰`。本地对照使用相同架构和相同的未训练初始化，从 1208 训练段重训。少量校准臂保留三个冻结权重，只用 14 个本地日拟合单个温度参数。

## 评价期结果

1208 评价窗口为 2023-04-01 至 2023-07-31，北京时间。冻结队列 120 个目录可用日，65 个 C+D 阳性日，共 105 次 C+D 事件。统计以事件为分母。5% 和 10% 的相同面积预算分别为 129,050 m² 和 258,125 m²。

| 方案 | XY 密度 NLL ↓ | 5% 命中 ↑ | 10% 命中 ↑ | 10% 全事件平均距 ↓ |
|---|---:|---:|---:|---:|
| 6306 冻结三种子质量集成 | 13.0703 | 74 / 105 | 97 / 105 | 1.79 m |
| 6306 冻结集成加单温度校准 | 12.7646 | 74 / 105 | 97 / 105 | 1.79 m |
| 1208 同架构重训三种子质量集成 | 12.7517 | 81 / 105 | 91 / 105 | 2.63 m |
| 直接前九日 A+B 计数场 | 22.6493 | 9 / 105 | 10 / 105 | 15.93 m |
| 直接前九日 C+D 计数场 | 23.4467 | 3 / 105 | 4 / 105 | 57.07 m |
| 均匀 XY | 14.7639 | 0 / 105 | 1 / 105 | 192.05 m |

冻结减重训的集成配对 NLL 为 +0.3186，95% 月块重采样区间 `[+0.0832,+0.4754]`。5% 命中差为 −6.67 个百分点，区间 `[−16.28,+1.49]`。10% 命中差为 +5.71 个百分点，区间 `[+1.52,+13.13]`。冻结模型在较宽区域预算的表现更好，本矿重训的全分布密度和较窄预算点估计更好。三种子逐项配对均值的方向一致。区间仅用四个月做 10,000 次配对块重采样，属于探索性结果。

校准在 2023-03-01 至 03-14 的 14 个冻结队列日、30 个 C+D 事件上，以逐事件质量 NLL 拟合单温度 `T=0.50751`。对冻结集成的对数概率质量除以温度再重新归一化，固定排名与覆盖预算。4–7 月 NLL 相对冻结集成变化 −0.3057，95% 月块区间 `[−0.5235,−0.1723]`。相对同架构本矿重训为 +0.0129，区间 `[−0.1196,+0.1099]`。校准使模型对原来高排名格赋予更多概率，并保留原冻结 5%/10% 命中与距离。

3 月冻结队列有 31 个目录可用日、24 个阳性日和 56 事件。冻结集成 NLL 为 12.9830，5%/10% 命中为 45/56、53/56。本矿重训集成 NLL 为 12.5569，5%/10% 命中为 45/56、51/56。3 月用于本矿选轮，解释泛化时以 4–7 月为准。

## 输入、设置与限制

- 发行时点为目标日北京时间 00:00。使用 D−9 至 D−1 每日 5 m XY 格内 A+B 和 C+D 的事件计数，按 `log1p`、训练期标准化、源 FP16 存储和推理归一化回放。对 1208 只用其独立米制格 `(Y,X)=(149,693)`，不需要两矿同一绝对坐标、地质代理或目标日采动。复用 1208 `spatial_pilot_v1` 的冻结事件键，含其目录与 SOS 次数一致标准及报告进尺可用历史筛选。沿用规范目录的事件定义及其显式爆破标记记录。评价分母中的 105 条 C+D 事件均无显式爆破标记。
- 源 `N` 是 6306 旧纯历史模型，参数来自 `chazhi_6306_new4/results/xy_clean_legacy_protocol_v1/checkpoints/N_seed{42,43,44}_best.pt`；源标准化直接来自 `xy_plan_conditioned_v1/protocol.json`。模型为两通道、九时步全卷积 ConvGRU，隐藏态 8 通道，8→16 融合和 16→1 输出。面密度 NLL 用格质量除以 25 m²，覆盖按密度排序并以 y 后 x 的线性索引打破同分。均匀场的覆盖体现这个固定裁决，参考其密度分数。三种子集成按格质量做算术平均。
- 本矿训练段为 2022-01-16 至 2023-02-28，冻结后 241 个目录可用日，52 个阳性日、83 个 C+D 事件。标准化拟合使用 241 个训练目标历史窗内的唯一输入日期。与旧 N 相同的每事件质量 NLL 用阳性日优化，Adam 学习率 0.001、无权重衰减、FP16 AMP、梯度范数裁剪 5、等效批 16。旧输入网格使用 16 日微批，1208 改用 4 日微批按同一批次事件数准确积累梯度。验证选轮准则为 3 月每事件质量 NLL，含第 0 轮，改善阈值 1e−7、耐心 8、最多 50 轮，选择第 42、34、44 轮。源实际训练有 515 个 C+D 事件，数据量差异也在比较内。
- `summary.csv` 同时提供 1208 已存的 `1208_XY_local` 描述性参考。这是三维场的 XY 边缘。上表里的同架构比较用 `1208_N_retrained_ensemble`。1208 原始平面几何和潜在数据转录问题见总报告，3D 表现不从本试验推断。

## 复现与逐事件数据

```powershell
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_xy\run_frozen_xy.py
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_xy\run_local_n.py
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_xy\run_temperature_calibration.py
```

在 `E:/bye/code/chazhi_st_cross_workface` 执行，运行需要 CUDA。每行逐事件分数可用日期和 `event_id` 配对。

- 冻结 [结果](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/summary.csv)、[逐事件](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/event_metrics.csv) 和 [输入哈希及原预测核验](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/protocol.json)。
- 重训 [结果](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/local_retrain/summary.csv)、[逐事件](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/local_retrain/event_metrics.csv)、[配对区间](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/local_retrain/paired_frozen_minus_local.csv)、[训练曲线](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/local_retrain/training_history.csv) 和 [重训协议](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/local_retrain/protocol.json)。
- 单温度校准 [结果](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/temperature_calibration/summary.csv)、[逐事件](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/temperature_calibration/event_metrics.csv)、[配对区间](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/temperature_calibration/paired_deltas.csv) 和 [拟合日期与参数](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/temperature_calibration/protocol.json)。
