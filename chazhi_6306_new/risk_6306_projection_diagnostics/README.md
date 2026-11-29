# 6306 投影监督实验：完整后续诊断包

用于 `output_6306_projection_supervision_v1/session_20261101_094819_680064`，也可指定其他通过完整性检查的同版实验。

本包解决“六投影为什么在 A、B 表现不同”，提供固定模型诊断和内部重训对照。它沿用已有网络：过去10天 XYZ 三视图 ConvLSTM 输入，未来 `[B,T,Z,Y,X]` 强度场输出；**没有增加完整历史体素输入，也没有把16 GB 显存当作已验证的完整四维网络容量**。

## 安装和一条命令运行

将 ZIP 中的 `risk_6306_projection_diagnostics` 文件夹解压到项目根目录，与已有 `risk_6306_projection_supervision` 并列。不要覆盖后者。继续使用成功运行上次实验的 Python 环境（例如原 `env2`）；依赖仍是 torch、numpy、pandas、scikit-learn、matplotlib，不新增深度学习库，不自动升级环境。

在 `E:\bye\code\chazhi_6306_new` 的 PowerShell 中，完整运行：

```powershell
.\risk_6306_projection_diagnostics\run_projection_diagnostics.ps1 -Action all -Baseline .\output_6306_projection_supervision_v1\session_20261101_094819_680064 -Output .\output_6306_projection_diagnostics_v1\session_6306_followup_v1
```

默认 CUDA。脚本先运行9项合成单元检查，再诊断18个原模型，然后执行30个内部训练对照，每个45轮。**原32次训练不重跑；新增的是30次内部训练**。运行时间取决于本机，未给出未经实测的时长承诺。

若 PowerShell 不允许运行脚本，使用同一环境下的 Python 入口，无需修改系统策略：

```powershell
python -m risk_6306_projection_diagnostics.test_diagnostics
python -u -m risk_6306_projection_diagnostics.run all --baseline .\output_6306_projection_supervision_v1\session_20261101_094819_680064 --output .\output_6306_projection_diagnostics_v1\session_6306_followup_v1
```

只做无需训练的诊断：

```powershell
.\risk_6306_projection_diagnostics\run_projection_diagnostics.ps1 -Action diagnose -Baseline .\output_6306_projection_supervision_v1\session_20261101_094819_680064 -Output .\output_6306_projection_diagnostics_v1\session_6306_frozen_v1
```

只跑内部训练，将 `-Action` 改为 `retrain`，并使用另一输出目录。不传 `-Baseline` 会选已完成的最新投影监督 session；为复现本次分析，建议显式传上面的路径。无参数默认 `diagnose`，不执行优化器更新。

## 会自动检查什么

|问题|实现|主要文件|
|---|---|---|
|是否读对模型、数据和分割|校验原始输入、代码、模型、完成标记和日志哈希；重建预处理、全部六视图标签和 train/eval IDs；复算测试预测|`prediction_reproduction.json`、`protocol.json`|
|是否只是学到固定时段偏好|固定模型每日总强度，只替换日内比例为训练期时段先验、均匀分布|`time_paired.csv`、`conditional_time.png`|
|时间 AP 改善来自哪里|六投影的总强度配 space 的时间比例，以及相反组合|`time_mean_sd.csv`、`time_paired.csv`|
|能否定位事件发生的时段|事件条件 NLL、多类 Brier、并列分摊 Top1、平均秩；保留事件次数权重|`event_time.csv`、`profiles.csv`|
|时间分布是否几乎不随天变化|每格日间标准差、熵、获胜比例、相对训练先验的总变差距离|`profiles.csv`、`metrics.csv`|
|Brier 降低是否仅因压低风险|和全零概率、训练阳性日比例、训练均值 Poisson 基线比较|`day_mean.csv`、`day_metrics.csv`|
|空间覆盖为何退化|所有测试事件、三种面积预算，逐事件配对 six-space；静态训练热点和均匀物理面积基线|`event_spatial_paired.csv`、`spatial_regressions.png`|
|最终模型到底学到了什么|固定第15轮检查点重新评估整个训练段和测试段的各项损失|`checkpoint_losses.csv`|
|多任务损失是否梯度冲突|主项/空间项/时间项梯度范数、余弦、带权辅助项相对主项范数；全参数及共享编码/融合参数分别报告|`gradients.csv`、各模型 `gradient_sampling.json`|
|15轮是否不够、时间权重是否该为零|仅内部数据重训，含零权重和渐增权重，固定轮次评估 train/validation|`inner_controls/convergence.png`、`paired_against_zero_time_weight.csv`|
|16 GB 实际使用了多少|记录当前 CUDA 设备、总显存、PyTorch 已分配/已保留峰值|`runtime.json`|

所有大 CSV 同时写出 `readable_parts/` 分片，每片小于90 KB，便于下一次直接完整读取结果。

## 指标定义与防止误读

- 全部标签仍为 `E >= 10^5 J` 事件；按北京时间的自然日与四个6小时时段。训练先验从**训练目标日期的高能事件标签**拟合，不使用全部历史目录的低能事件或测试日期。
- 时段先验每格加0.5伪事件。空间热点先验每个有效格加0.5伪事件。先验、训练事件数、频率都会保存。它们是明确的平滑基线，并非唯一可选先验。
- 预测值是期望事件数 `lambda`，占用概率是 `1-exp(-lambda)`。日内比例 `q_t=lambda_t/sum(lambda_t)`。反事实先分配强度再换概率，不对概率求和。
- `event_nll` 为每个实际事件的 `-log(q_t)`，越低越好；多类 Brier 为每个事件对应的一位标签与时间概率向量的平方误差总和，越低越好。不是日期/时格占用 Brier。
- Top1 在并列时段间等分；四时段全相等时为0.25。无事件分割的事件指标留空，不填0。
- `time_bin_AP` 联合度量日期和时段排序，不能单独证明“几点发生”有预测能力。同日强度先验对照和条件 NLL 才能剥离日级因素。
- `space_day_six_time` / `six_day_space_time` 是时间边际反事实，不冒充已训练的新完整联合分布。每天空间分布乘以任意正常数不会改变当日空间排名，因此空间分析直接比较归一化空间分布及热点覆盖，没有重复导出数学上不变的“空间总量交换”指标。
- 覆盖使用原旋转区域、有效面积和原预算比例（约4.86%、9.72%、19.84%），处理并列及边界格的部分覆盖。不是简单选固定数量像素，也不是某日是否报警的准确率。
- 梯度诊断默认按训练标签分层确定性抽样128天：正例最多64天，剩余分给负例；固定种子6306，三组使用相同日期。分别计算正例均值、负例均值及按训练真实正例比例混合后的均值梯度。若正例超过64天则抽样；样本不足则保留全部。`-GradientDays 0` 使用全部训练目标日。
- `opposing=true` 表示点积为负，是当前检查点的局部梯度方向冲突。它不是“辅助任务必然造成性能退化”的因果证明，也不是实际 AdamW/裁剪后的参数更新方向。没有实现或暗中启用 PCGrad。
- 原 `loss_log.csv` 是训练过程中多次参数状态的在线平均；新 `checkpoint_losses.csv` 是一个固定模型在完整分割上的评价，不能把二者直接当同口径收敛曲线。
- A/B 已被查看多次；本轮是探索性诊断。4或5个事件无法支持强泛化结论，三个种子也不增加独立事件数。本包不输出假精确的显著性检验或把种子标准差标为置信区间。
- 六投影不能唯一确定完整四维联合场。即便边际指标改善，也不能证明全四维联合预测已被充分识别。

## 内部训练对照的完整设置

沿用上轮按时间划分的内部训练/验证段、10天隔离，以及仅内部训练历史拟合的预处理。采用同一个模型、初始化、每轮批序、优化器和裁剪规则。

|候选|空间权重|时间权重|
|---|---:|---:|
|base|0|0|
|space|上轮内部选择值|0|
|six_weak|上轮内部选择值|`min(0.1, 上轮时间权重/3)`|
|six|上轮内部选择值|上轮时间权重|
|six_ramp|上轮内部选择值|第1轮0，线性增长到第15轮的上轮时间权重，此后固定|

本次原实验 A/B 的空间、时间权重均为0.3，因此弱时间权重约0.1。每期三个种子42/43/44，共30次内部训练。默认45轮；在1、5、10、15、20、30、45轮及指定最终轮固定检查点评价整个训练/内部验证分割。每轮仍保存检查点用于精确续跑。

推荐候选/轮次只按**跨种子的内部验证共同 XY/日级归一化 BCE 均值**选取，零时间权重也参加。推荐后不自动在 A/B 重训或重新挑选阈值。保留所有候选与同轮次配对结果，不只展示最优一行。内部验证只有少量事件，且反复用于选择，最小验证损失存在选择乐观偏差。

## 运行资源、失败与续跑

- 固定模型前向和梯度诊断默认 batch=4；内部重训默认 batch=16，与已成功完成的原实验一致。网络尺寸和历史输入未增大，多个模型串行运行，每个模型结束后释放引用和 CUDA 缓存。
- `runtime.json` 只记录本次进程的 PyTorch 分配器峰值，不含其他软件、驱动或完整系统占用；没有 GPU 实测前不保证某个峰值。
- 若显存不足，先关闭其他占用显存的任务；诊断可在**新的输出目录**用 `-BatchSize 2`；内部训练可用 `-TrainBatch 8`，但这改变优化批次，所有候选都必须使用相同设置。不要用改过参数的命令续写原目录。
- `-Device cpu` 可作为有意选择的慢速替代；脚本不会在 CUDA 错误后偷偷切换设备。
- 中断后，保持代码、环境、动作和所有参数不变，重跑原命令并传相同 `-Output`。已完成模型/轮次先校验哈希再复用；最后一个未完成轮次从前一轮的模型、优化器和随机状态重算。
- `all` 中断后仍用 `all` 续跑；不要对同一输出改为 `retrain`。若改变轮数、batch、梯度样本数、设备或代码，必须新建输出目录。损坏的完成文件会明确报错，脚本不会静默重算后掩盖损坏。
- 45轮×30组会保留1350个小型模型/优化器检查点，可能占用数百 MB 到约 GB 量级，以实际文件为准。结果 ZIP 会排除这些检查点。
- 不修改源数据、原模型或上轮结果。输出目录禁止与原 session 相同、互为上下级。执行前后均重新校验源文件指纹。

## 结果目录

```text
session_6306_followup_v1/
  READ_ME_FIRST.md
  SUMMARY.json
  runtime.json
  protocol.json
  diagnostic_results.zip
  frozen/
    SUMMARY.json
    time_paired.csv
    event_spatial_paired.csv
    gradients.csv
    checkpoint_losses.csv
    conditional_time.png
    spatial_regressions.png
    readable_parts/
    models/...
  inner_controls/
    SUMMARY.json
    inner_mean_sd.csv
    paired_against_zero_time_weight.csv
    convergence.png
    readable_parts/
    runs/.../epochs/001/checkpoint.pth
  completed.json
```

跑完后只需给出这个新 session 的路径；所有后续分析需要的摘要、事件明细和可读取分片已包含。`diagnostic_results.zip` 可整体分享，包含诊断 CSV、图和事件元数据，但不含原始完整目录、训练检查点或预测数组。

## 文件与验证

`common.py`：指纹、检查点和数据连接；`metrics.py`：科学指标及边际对照；`gradients.py`：冻结参数梯度分析；`diagnose.py`：18模型诊断；`retrain.py`：内部训练和续跑；`run.py`：统一入口、汇总与打包；`test_diagnostics.py`：9项自动检查。

可单独运行：

```powershell
python -m risk_6306_projection_diagnostics.test_diagnostics
```

本包的 `validation_synthetic.json` 记录交付前实际测试。合成集用于验证程序流程与不变量，不代表矿区性能。开发环境为 Linux CPU；Windows PowerShell 启动和16 GB CUDA峰值由本机正式运行验证，不声称已在你的 GPU 上运行。
