# 6306 派生场辅助监督：完整实验脚本

研究问题：在同一个三维分能级计数—能量预测模型中，总计数、总能量、高能占据、最大能级这四种派生场监督，分别对能量估计、概率质量和高能事件定位有什么贡献、代价及尺度依赖？

这套脚本执行系统消融，不预设一定存在全面占优的方法。它保留原主干、参数化、数据划分、基础损失和训练设置，新增监督及诊断。不要覆盖原三个实验目录。

## 1. 最少操作：解压后运行这一条

将 ZIP 解压到 `E:\bye\code\chazhi_6306_new`，保证存在：

```
E:\bye\code\chazhi_6306_new\risk_6306_derived_fields\run_derived_fields.ps1
```

打开已激活原 GPU 环境 `env2` 的 PowerShell，在项目根目录执行：

```powershell
conda activate env2
.\risk_6306_derived_fields\run_derived_fields.ps1
```

默认自动完成：依赖与包完整性检查 → 36项回归测试 → 数据/坐标/因果历史审计 → DEV选权重 → A/B各3种子完整训练 → 全指标评价 → 配对区间 → 梯度/校准诊断 → 物理坐标图 → HTML报告 → 结果ZIP。

默认结果在：

```
output_6306_derived_fields_v1\full_voxel\report.html
output_6306_derived_fields_v1\full_voxel\contribution_matrix.csv
output_6306_derived_fields_v1\full_voxel\derived_fields_results.zip
```

ZIP包含报告、图、审计和评价表。模型、优化器断点、预测体积保留在原结果目录，不装入结果ZIP。不要只保留ZIP后删除原目录，否则不能直接重画或续跑。

若 PowerShell 阻止本地脚本，只对本次启动执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\risk_6306_derived_fields\run_derived_fields.ps1
```

也可绕过 PowerShell 包装，直接用同一环境：

```powershell
python -m risk_6306_derived_fields.preflight --device cuda
python -m unittest risk_6306_derived_fields._base.test_core risk_6306_derived_fields.test_core -v
python -m risk_6306_derived_fields.run --profile full --device cuda
```

## 2. 实验矩阵与计算预算

| 部分 | 配置 | 训练次数 |
|---|---|---:|
| DEV基础 | 原coupled模型 | 1 |
| DEV四项单辅助 | 每项α=0.1、0.3、1，α=0共享基础 | 12 |
| 正式单项消融 | 基础+4个最佳非零辅助，A/B×42/43/44 | 30 |
| 条件联合 | 最多1个DEV候选；通过才追加A/B×3种子 | 0–7 |
| full合计 | 每次默认15epoch | 43–50 |

`quick`：同样完整选权重，A/B各seed42，23–26次训练，仅排查流程，不替代3种子结果。

`pilot`：仅DEV选权重，13–14次训练。正式full有自己独立的冻结协议，不自动把不同配置的pilot模型混入。

默认hidden16、batch8、AdamW lr=0.001、weight_decay=0.0001、梯度裁剪5、threads4、固定最终epoch。具体参数量和耗时由脚本记录，不预估未经实测的GPU运行小时数。

## 3. 模型、单位和四个辅助损失

沿用原coupled模型：计数头给出 λj；第二头给出受能级区间约束的单事件均能 μj，再构造 Qj=λjμj。它不是两个完全独立的λ和能量自由头。所有派生场共享这些预测，不新增等级分类头。

Qj表示每个空间单元的期望总能量，单位J；Qj/有效单元体积才是J/m³的能量密度。λj是期望计数，不能和单位体积强度混用。

| 实验名 | 逐空间单元派生量 | 辅助监督 | DEV选权重的指标 |
|---|---|---|---|
| `total_count` | λ=Σjλj | 总计数泊松偏差 | 总计数偏差 |
| `total_energy` | Q=ΣjQj | 总能量Tweedie p=1.5均值偏差 | 总能量偏差（原始J尺度） |
| `high_occupancy` | p3=1−exp(−λ3) | 是否存在高能事件的Bernoulli NLL | 占据NLL |
| `max_grade` | P(Lmax=0/1/2/3) | 最大等级categorical NLL | 最大等级NLL |

公式为：P0=exp(−λ1−λ2−λ3)，P1=exp(−λ2−λ3)[1−exp(−λ1)]，P2=exp(−λ3)[1−exp(−λ2)]，P3=1−exp(−λ3)。等级0只代表无E≥1000J事件，不代表目录里没有更低能量事件。

占据公式需要相应计数的泊松工作假设；最大等级联合公式还使用分能级计数近似独立。能量Tweedie这里只作为针对条件均值的得分，不声称建立了完整计数—能量联合似然。

默认 `voxel`：四种辅助全部在同一XYZ体素尺度。先计算每个体素得分，再对有效体素求和、对日期取均值。域外掩膜完全剔除，域内零单元保留。不使用正例加权、focal或目标日筛选。

训练形式：`L = 原始多尺度计数损失 + 原始多尺度能量损失 + Σ αk·Laux,k`。

每项辅助用**本期训练数据**的“按体积分配训练均值”静态参考得分归一化，最小分母1e−7。能量先用固定1000J单位计算；评价仍用原始J得分。DEV/A/B分别用自己的训练期统计，不使用评估标签构造归一化。权重为0走原始损失分支，保持原始运算和梯度。

这些辅助没有增加独立标签信息；它们改变误差聚合、监督粒度和梯度分配。不能仅因结果改善就宣称“加入新物理信息”。Q/λ只输出诊断，未纳入主损失。

## 4. 选权重与联合实验：不让负结果消失

DEV为A训练段末20%验证日期，前有10日purge。正式A：2023-01-01至2023-06-30；B：2023-07-01至2024-01-17。具体训练/验证索引和几何拟合审计全部落盘。正式种子42/43/44，DEV固定42。

每项辅助从0/0.1/0.3/1中按对应DEV主指标最小选择，相同得分取较小α。**允许0胜出**。同时另外记录最佳非零α，四种非零单项实验仍全部在A/B训练并评价。

- `selected_weights.csv`：哪项选中0，最佳非零是多少。
- `selection/selection.json`中的`selected_policy_aliases`：如果该辅助选中0，其“DEV选择策略”实际上就是基础模型，不重复训练另一个假基础。
- 正式四个辅助名始终表示最佳非零消融，不能把它们全部称为验证集选中的部署模型。

最多一个联合候选：在总计数/总能量中选一个，在占据/最大等级中选一个；仅考虑DEV自身指标改善≥1%、其他三个得分不超过基础110%的成员。各族按自身相对改善选优。保留各自选出的权重，不额外网格搜索。联合DEV的两个主指标相对基础比值的均值，须比两个单项中更好的一个改善≥0.5%，同时四项得分都≤基础110%，才进正式实验。门槛是预先固定的探索性筛选，不是统计显著性标准。

没有满足条件时仍完成四项消融；未试的联合组合不能判为无效。所有选择记录在看A/B之前冻结。A/B已经用于前序研究，本轮仍标记为探索性结果。

## 5. 报告回答什么

`report.html`是入口，重点看`contribution_matrix.csv`。每行明确辅助方法、时期、指标、尺度、相对基础的变化、95%配对区间、改善/退化/证据不足。四种方法所有结果都保留。

| 文件 | 内容 |
|---|---|
| `metrics.csv`、`seed_summary.csv` | 分能级及跨能级总计数/能量；MAE、偏差、空间NLL、AP、物理体积预算覆盖 |
| `field_daily_scores.csv`、`field_score_summary.csv` | voxel/block2/block4/day四尺度四派生场逐日得分及A/B/AB汇总 |
| `field_scores_by_seed.csv` | 各空间尺度占据AP、等级支持数及各等级召回 |
| `daily_derived_fields.csv` | 逐日λj/Qj、总量、概率、平均事件能量诊断 |
| `daily_total_energy_summary.csv` | 总能量逐日偏差、MAE/RMSE、偏置和预测/观测总量比 |
| `daily_grade_summary.csv` | 日级等级各类召回、宏F1、占据AP、NLL、Brier |
| `grade_metrics.csv`、`confusion_matrices.csv` | day/XY cell-day/XYZ voxel-day等级评价及混淆矩阵 |
| `high_energy_events.csv` | 逐高能事件、逐种子的空间概率与计数/能量排序命中 |
| `field_probability_calibration.csv` | 等级及高能占据的线性/稀有概率分箱校准，保留每箱样本数 |
| `poisson_diagnostics.csv` | 预测/观测零比例、计数均值、边际方差均值比；不冒充条件泊松检验 |
| `gradient_diagnostics.csv` | 初始及最终固定训练批次，基础两任务和四辅助的梯度范数/余弦 |
| `paired_*_intervals.csv` | 7/14/28日配对区间，A/B分别及AB按时期分层 |
| `paired_initialization.csv` | 每期同种子各实验完整初始化相同的检查 |
| `previous_baseline_check.csv` | 原count-energy预测缓存存在时逐数组比较，否则明确未检查 |
| `runtime.csv`、`training_runs.csv` | 耗时、参数量、显存、权重、模型身份 |
| `projection_totals_check.csv` | XY/XZ/YZ投影总量守恒 |

物理体积报警预算为1%、2.5%、5%、10%、20%。按计数密度与能量密度分别排序，边界体素按有效体积，平局公平分配，不能用“栅格个数百分比”冒充真实体积。

每个日级体素得分是有效单元得分的**总和**，`units`列给出分母。比较不同尺度时不能把绝对数值大小直接当成质量优劣，应在同尺度与基础配对。

概率得分保留负例；AP没有正例时为NaN。没有高能事件的bootstrap抽样，覆盖率/召回率分母为0时排除并记录次数，不填0。先配对平均种子再按日期抽块，三种子不能当成三倍事件样本。区间条件于已经拟合及选权重的模型，不涵盖重新训练不确定性；大量区间未做多重比较校正，图中的改善颜色不等于确认性发现。

固定训练批次包括训练高能日及训练起始日，仅为局部机制诊断。梯度夹角不会修改优化器；没有引入PCGrad、GradNorm或自动动态权重。

## 6. 坐标、图及原数据

沿用已经验证的`output_6306_rotated_v1`冻结结果，输入仍包括原始/旋转CSV的一致性核验。默认从原工程协议定位源，否则要求唯一完成源目录。不会把两份CSV互换后重新旋转。

图横纵坐标是米：X推进方向、Y横向，Z为目录坐标。原始研究域多边形可能在外接矩形内斜置；灰色代表域外，白色代表域内真零，部分体素按真实多边形裁剪。**不把域外斜角填满**，不把研究域边界称为工作面边界。颜色为投影单元总计数或总能量，非密度；每行三个面板共用色标。

案例默认seed42：所有高能事件日，以及每期首/中/末日。高能日画band3；固定日若非高能日画所有E≥1000J的总场。每项辅助单独与基础及观测并列，保存XY/XZ/YZ投影与总量核对。事件点是回顾性观测，不作为预测输入。

脚本需要项目原有源数据、工程报告和日监测清单；不能仅凭旧结果ZIP重建全部真实训练数据。

## 7. 常用命令和故障处理

只审计，先不训练：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -Action audit
```

正式运行仍执行默认命令即可。审计不会自动改变默认full实验。

查进度（不加载数据、不训练）：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -Action status
```

重建评价与报告（沿用原配置）：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -Action report -SkipTests
```

中断/崩溃后，原命令再次运行。每个完整epoch保存优化器、模型和Torch随机状态；中途batch丢弃并从上一完整epoch重算。已经完成且哈希验证通过的模型和预测直接复用。进程被强制杀死留下锁时，确认旧进程停止后：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -ClearLock
```

锁检查不会删除仍在运行进程的锁。不要删除`protocol.json`绕过身份校验，也不要修改脚本后复用旧输出。数据、代码、超参数、尺度、设备或出图选项改变，要换新`-Output`。

显存不足：使用新目录，降低batch；全部实验共同改变batch，不能只对一项改：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -BatchSize 4 -Output .\output_6306_derived_fields_v1\full_voxel_batch4
```

源目录不能唯一定位时，显式传已有冻结源：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -SourceRun .\output_6306_rotated_v1\session_20261101_083443_739680
```

数据准备失败会另存`*_preparation_failure_*.zip`，包含截止失败处的审计；训练/报告失败见输出目录`FAILED.json`。日期转换保留`str(numpy_str)`修复。监测明确missing、源文件身份不符、事件超出训练拟合Z域会报错，不静默删除样本、裁剪事件或假填零。

先跑小流程：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -Profile quick
```

纯合成端到端自检，无需真实源数据：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -Synthetic -Device cpu -Epochs 2 -Threads 1
```

可选尺度敏感性（不要先看A/B再挑最优尺度当主结果）：

```powershell
.\risk_6306_derived_fields\run_derived_fields.ps1 -AuxScope block2
```

支持`voxel`、`block2`、`block4`、`day`，各自默认独立目录。粗网格先对计数/能量求和，再派生概率；不会把体素占据概率直接相加。跨尺度实验未默认全跑，主实验只冻结voxel，避免无限扩张实验数量。

其他参数：`-Python`指定env2解释器，`-Reports`指定报告CSV，`-PreviousBase`指定旧基础实验完整输出，`-NoCombinations`禁用条件联合，`-NoFigures`节省出图时间。所有影响协议的选项在后续续跑时必须保持一致。

## 8. 如何判断研究是否推进

先逐项回答：自身目标是否改善？改善是否跨种子/时期？是否改善计数或能量排序的低预算高能覆盖？是否牺牲总量、空间NLL、等级2/3召回或概率校准？改善发生在哪个尺度？梯度诊断是否提供与现象相容的线索？

若某项只改善日总能量、不改善体素空间误差，就写清尺度差别；若定位覆盖改善但空间NLL变差，就同时报告。前序全域逐日等级/总能量实验与此次体素损失不属于同一监督尺度，不能用前者失败否定后者，也不能混写为重复验证。

这套脚本将四项方法的贡献系统展开；真实数据实验仍须在你的机器运行。它不能替代新的工作面/时间段外部验证，也不能提前保证论文创新性或全面占优结果。

## 9. 直接导出空间派生场

预测缓存保留后，可不重新训练，导出总计数、总能量、能量密度、高能占据概率、四等级概率和平均事件能量：

```powershell
python -m risk_6306_derived_fields.export_fields --run .\output_6306_derived_fields_v1\full_voxel --period A --arm total_energy --seed 42 --dates 2023-01-01 --scope voxel
```

不传`--dates`导出该期所有评价日；`--arm`取`base/total_count/total_energy/high_occupancy/max_grade`及通过门槛时的`joint`。结果按日期存NPZ，包含物理边界与有效体积。`P_max_grade`第二维依次为0/1/2/3；域外概率和密度为NaN，域外总计数/能量为0，极小计数下平均事件能量为NaN。导出仅确定性计算，泊松假设未因导出而自动成立。

验证范围见`VALIDATION.json`。交付前已执行36项测试和合成数据完整流程；未在你的Windows/RTX环境跑真实训练。`training_seconds`是各训练epoch用时之和，排除选权重、评价和出图；当前CUDA峰值记录可能包括最终梯度诊断，不能直接当成纯训练前向/反向峰值。
