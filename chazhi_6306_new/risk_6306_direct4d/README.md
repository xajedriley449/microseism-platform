# 6306 直接四维监督对照 v1

本包只完成一次固定对照：相同的非负四维共同场网络，使用原投影监督或者直接四维计数监督。默认针对论文已经完成的“共同场＋采动信息”模型，不增加四维卷积、地质特征、能级任务或联合损失候选。

## 先运行这一条命令

1. 解压，将整个 `risk_6306_direct4d` 文件夹放到原项目根目录，与 `risk_6306_engineering_joint`、`data`、`input_6306_levels` 并列。不要嵌套两层同名文件夹。
2. 激活此前成功运行的 `env2`，在项目根目录 PowerShell 执行：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1
```

默认先运行合成测试，再核验真实数据和旧模型，重算旧预测，训练新模型，统一评价并打包。不会自动安装或升级环境。

如果 PowerShell 限制脚本执行，可以直接使用 Python，无需改变系统策略：

```powershell
python -u -m risk_6306_direct4d.run check
python -u -m risk_6306_direct4d.run run
```

当前 VS Code 连接为 handoff 写入模式，本包尚未安装到本地项目。原源码、原结果和原始资料不需要覆盖。包内 `_snapshot` 保存从当前工作区读取的18份依赖原件，已逐文件核对 SHA-256；新增代码不依赖旧目录中可能继续修改的 Python 实现。

## 固定预算和真正改变的内容

|项目|projection|direct4d|
|---|---|---|
|历史输入|10天XYZ三投影及原7个采动通道|完全相同|
|网络|原共同场＋原工程分支|完全相同，包括完整初始化|
|输出|T×Z×Y×X 非负期望计数场|相同|
|监督|XY/日级占用BCE＋原六投影方案辅助项|仅四维Poisson半偏差|
|六投影|共同场求和|共同场求和，仅用于评价|
|训练|默认核验后复用旧模型|从相同随机初始化重新训练|
|设置|原15轮、最终轮模型|相同，不使用A/B选择轮次|

默认复用6个原 `common_engineering` 模型，只新增 **6次训练：A/B × 种子42、43、44，每次15轮**。总计输出12行逐种子结果。不会用旧训练好的权重初始化 direct4d，不会额外训练 combined 模型。

冻结学习率0.001、AdamW、weight decay 0.0001、batch16、hidden16、threads4、梯度范数裁剪1.0。原投影权重从对应旧实验记录读取，不重新选择。两种监督使用同一原始事件域、训练日期、评估日期、训练期预处理和随机批序。

比较的是两套完整监督方案：它同时改变了监督粒度、占用/计数目标和各目标的相对权重，不能将结果差异全部归因为“四维标签”。固定预算也不代表两种方法已分别充分调到最优。

## 四维标签和损失

四维标签从已核实的事件目录按原分箱重新构造，存储轴为 **D,T,Z,Y,X**，网络批次为 **B,T,Z,Y,X**。T仍为北京时间下一自然日四个6小时时段；Z仍为各期训练历史拟合的16格；E≥10^5 J；原边界裁剪和有效平面掩码保持不变。

同一体素多次事件记为2、3……，不二值化、不平滑、不将能量当事件数。构造后对所有日期逐体素检查：四维标签的六个投影与旧监督标签必须完全一致。

```text
D4(day) = sum_valid_voxels [lambda - n + n * (log(n) - log(lambda))]
L4 = mean_training_batch_days(D4) / C_train
```

n=0时对应项为lambda。所有有效零事件体素都会计入；没有正样本过采样、负样本抽样或删除空日期。稀疏坐标仅用于保存标签，训练按批次生成稠密计数张量。

`C_train` 是仅用该期训练标签拟合的常数参考模型平均日半偏差。参考模型使用训练日均事件数、有效物理面积比例、均匀时间和均匀Z分配。它只是固定缩放，不改变Poisson目标的最优解，不使用A/B成绩。训练/评价对正计数位置使用1e-12的数值下限。

仅仅增加完整网格会让逐体素均值损失随网格数缩小，因此本包先按日求和，再用上述训练常数归一化。归一化尺度可能影响有限轮次优化，已记录在结果中，不做有利于任何方案的额外搜索。

## 原有文件要求

- `output_6306_engineering_joint_v1/session_main`：完整工程联合实验，含6个共同场工程模型的 `last_model.pth`、配置、完成记录和预测。
- 原投影监督session及其来源旋转数据session。脚本从工程实验 `protocol.json` 读取对应关系，不按最新时间或最好成绩选取。
- `input_6306_levels`、`input_6306_daily_xy`、`data/6306_all.csv`、`data/6306_xyzet_rotated.csv`。
- `risk_6306_mining/source/reports_raw.csv` 和相邻 `source.json`。

无需重新解析CAD/Word，不需要下载新数据。原工程分支、日报D−2限制、缺失掩码和训练历史缩放继续沿用。旧模型配置、初始化、原件哈希及每个评估日期的预测均核验后才开始新增训练。浮点复现容差为rtol=2e-5、atol=1e-7。

若曾移动目录，可以显式指定：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 `
  -Joint '.\output_6306_engineering_joint_v1\session_main' `
  -Baseline '.\output_6306_projection_supervision_v1\session_20261101_094819_680064' `
  -SourceRun '.\output_6306_rotated_v1\session_20261101_083443_739680'
```

## 检查、续跑和结果重建

只测试依赖与合成流程，不读取真实数据：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 -Action check
```

只核对真实输入、标签和旧权重元数据，不训练：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 -Action audit
```

旧模型预测重算在 `run` 阶段、所有新增训练之前进行。`audit`成功不等于已完成该重算。

断电或中断后，用完全相同的命令继续即可。每轮保存网络、优化器、随机批序生成器和PyTorch随机状态；最多重算尚未完整落盘的一轮。完成的模型核验后跳过。代码、数据、设备环境或设置改变时会拒绝混用，不能删除校验记录来强制续跑。

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 -SkipTests
```

训练全部完成而汇总中断时：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 -Action report -SkipTests
```

`report`不会补训未完成模型。文件锁残留时，确认旧进程已停止再添加 `-ClearLock`；它只清理本机已结束进程的锁。

## 默认输出和回传文件

```text
output_6306_direct4d_v1/session_main/direct4d_results.zip
```

**运行结束后回传上面的ZIP即可。**

|输出|内容|
|---|---|
|`REPORT.md`、`SUMMARY.json`|完整说明、固定预算、执行情况|
|`metrics.csv`、`metrics_mean_sd.csv`|两方案全部12组结果和种子均值/标准差|
|`paired_differences.csv`、`contrast_summary.csv`|同一时期、同一种子的差值|
|`joint_daily_scores.csv`|逐日四维Poisson NLL、半偏差、预测事件总量|
|`joint_event_voxels.csv`|事件所在四维格的计数和条件联合概率|
|`daily_scores.csv`、`event_cell_ranks.csv`|原日期与平面空间评价|
|`time_bin_scores.csv`、`view_metrics.csv`|时间分格和六投影评价|
|`consistency_daily.csv`|共同场总量与共享轴一致性|
|`paired_comparison.png`、`case_*.png`|配对指标图；按日期固定选择首/中/末事件案例|
|`audit/`|标签一致性、分箱、训练期归一化、工程时间来源|
|`models/`、`predictions/`|本地权重、续跑断点和预测；不必回传|

主指标仍为网格AP、日级AP，并报告原5%/10%/20%有效物理面积预算覆盖、Brier和时段指标。新增四维评分对两个方案一视同仁：Poisson NLL/日包含计数阶乘项；条件联合NLL/事件衡量事件日在TXYZ中的分配；另报告条件Z NLL。没有给稀疏四维零标签使用容易误导的普通准确率。

四维NLL依赖当前网格分辨率和Poisson工作假设；不同分箱的数值不能直接横比。两方案训练loss不可直接横比。共同场一致性来自结构，不因改监督而消失，也不是预测更好的证据。

CSV同时提供小于90KB的分片，便于完整分析。结果ZIP不包含模型、稠密场或原始事件目录，但包含评价日期、事件格索引及工程来源审计，按原研究用途保管。稠密四维场仅在逐批推理时使用，避免同时保存全部时期和种子的巨大张量。

## 明确选择的备选模式，不是必做追加实验

如确实只能更换设备/PyTorch环境，可用新输出目录选择 **两方案都重训**，新增12次训练，仍不调参：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 -Policy refit -Output '.\output_6306_direct4d_v1\session_refit'
```

仅CPU时再加 `-Device cpu`。`refit`仍保留原任务、原始数据、旧初始化和来源核验，不绕过损坏文件。默认不会自动切换到这个12次训练方案。

若明确要研究“仅微震输入”的旧共同场，可以独立选择：

```powershell
.\risk_6306_direct4d\run_direct4d.ps1 -Inputs micro
```

它复用原6个six模型、增加6个直接监督模型，输出到 `session_micro`。不与工程输入混合汇总。**默认工程对照完成即可结束，不要求再跑micro。**

## 停止规则和验证范围

完成固定对照后，无论直接监督更好、相近还是更差，都报告全部时期和种子，不自动追加组合损失、调权、四维卷积或地质变量。A/B此前被反复查看，属于探索性回测；三个种子不是三个独立事件样本，不给出虚假的显著性或创新认证。

交付前验证见 `VALIDATION.md`、`validation_synthetic.json` 和日志。CPU合成验证不等于真实6306实验已完成。当前交付环境没有CUDA和Windows PowerShell，因此没有执行真实GPU训练或Windows PowerShell入口；Python核心流程、旧训练复现及断点恢复已实际测试。
