# Elk Creek 目录型三视图 ConvGRU 对照

两段历史回放采用同一四能级模型。起报前九个完整本地自然日的事件次数分别投影到 XY、XZ 和 YZ，对投影计数作 `log1p/3` 变换。三个独立的 3×3 ConvGRU 编码器在时间上逐日更新。投影特征和 XYZ 归一化坐标通过逐体素读出融合，输出同一 100 m 等体积网格上的条件概率质量。模型每个种子有 13,909 个可训练参数。没有把开采推进、地层或起报后的实际地震提供给神经网络。

训练用三个固定种子，每次最多 35 轮，以验证期的逐事件概率质量 NLL 选中检查点，连续七轮无改善即停。训练集中的无高能事件日不产生条件位置损失。预测用三个检查点的概率质量等权平均，保留各发行日场。验证集和留后集用独立输入文件。`fit` 只读取 `development.npz`，并保存数据、代码、协议、检查点和验证场的哈希。`score` 通过这些哈希和日期隔离检查后才加载 `test.npz`。训练和推理均由 `triview.py` 完成，可先运行 `self-test` 核对梯度、概率守恒及体积评分。

## 复现

从 `E:/bye/code/chazhi_st_release_benchmark` 起步。样本构建由上一级目录的冻结目录协议及文件清单给出。

```powershell
$python = 'D:/ProgramData/miniconda3/envs/env2/python.exe'
$model = '.\external_elkcreek_2013\neural\triview.py'
& $python -B $model fit --device cuda
& $python -B $model fit --device cuda --data-dir .\external_elkcreek_2011 --output-dir .\external_elkcreek_2013\neural\episode_2011
& $python -B $model score --device cuda
& $python -B $model score --device cuda --data-dir .\external_elkcreek_2011 --output-dir .\external_elkcreek_2013\neural\episode_2011
```

输出目录可指向 `neural` 下的新目录来独立复跑。档案 `neural_fields.npz` 保存验证与留后的 `dates` 和 `triview[day,x,y,z]`。`test_daily.csv` 保存真实事件数、体素概率质量 NLL 合计和 1%、2.5%、5% 体积预算命中。实际预算按完整体素向下取整。`frozen.json`、`fit_curve.csv`、`validation_daily.csv` 和 `test_summary.json` 记录训练选择、复算和预报文件的来源。位置模型的评分分母是已记录的高能事件，台网覆盖不足以推断整天没有事件。

## 四能级输入消融

此追加诊断沿用已评分的两段历史数据。在同一四通道输入结构中，第 1 通道为 A+B，第 3 通道为 C+D，其余两路置零。初始架构、种子、网格、数据和验证规则均固定，原四能级场保持原样。配对区间按整月、七日和十四日分块计算，只有一个有效区块时留空。[预定比较与指纹](ablation_2bands/scope_protocol.json) · [分块结果](ablation_2bands/paired_intervals.csv)

```powershell
$ablation = '.\external_elkcreek_2013\neural\ablate_bands.py'
& $python -B $ablation fit
& $python -B $ablation score
```
