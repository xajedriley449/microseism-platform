# 6306 跨能级全日总能量辅助监督对照

独立包 `risk_6306_total_energy`，默认输出 `output_6306_total_energy_v1`。保留旧计数—能量实验、等级辅助监督实验及其全部结果。

## 安装与运行

将ZIP内的 `risk_6306_total_energy` 文件夹放到项目根目录，与 `data` 并列，不要多套一层文件夹。在项目根目录PowerShell运行：

```powershell
conda activate env2
.\risk_6306_total_energy\run_total_energy.ps1
```

一条命令依次完成环境检查、31项测试、真实数据准备与审计、内部权重选择、A/B三种子对照、评价、图表、报告和ZIP。

结果位于：

```text
output_6306_total_energy_v1/full/REPORT.md
output_6306_total_energy_v1/full/total_energy_results.zip
```

需要结果分析时提供 `total_energy_results.zip` 即可；模型和完整三维预测保留在本机。

## 本轮只改变什么

| 实验组 | 模型 | 训练损失 |
| --- | --- | --- |
| coupled_base | 原耦合计数—能量网络 | 原分能级计数损失 + 原分能级能量损失 |
| coupled_total | 相同网络和输入 | 原损失 + alpha × 全日跨能级总能量损失 |

模型仍通过计数lambda_j和有界平均事件能量参数m_j产生Q_j=lambda_j*m_j。没有新增总能量输出头，也没有加入上一轮等级NLL或高能占据BCE。
原损失仍分别约束每个能级的细网格、2倍、4倍、全日四种尺度。本轮新项只作用于“跨能级、跨XYZ求和后的全日总能量”，不同时增加局部总能量或总计数损失。

对一天d：

```text
Qhat_d = sum_j sum_XYZ Qhat_d,j,XYZ       # 原始焦耳单位
Q_d    = sum_j sum_XYZ Q_d,j,XYZ
S      = max(mean_training_days(Q_d), 1 J)
mu_d   = Qhat_d / S
y_d    = Q_d / S
D_1.5(mu,y) = 4 * (sqrt(mu)-sqrt(y))^2 / sqrt(mu)
L_total = mean_days D_1.5(mu_d,y_d)
L = L_original + alpha * L_total
```

用float64先加总再归一化，mu下限1e-12防止除零。不能先把三个能级分别除以不同尺度后相加，那样不再是物理总能量。

选择Tweedie p=1.5均值偏差，是为了维持“期望累计能量”的预测含义。它在总体上以条件均值为最优预测；绝对误差则以条件中位数为最优。这里不声称能量服从完整Tweedie概率分布，不把该项称作完整联合似然。

S由每个阶段自己的训练目标日计算，包括零观测日。DEV、A、B分别拟合，验证/评价日不参与。两组使用相同完整初始化、参数量、样本顺序和固定训练轮次。alpha=0返回原损失原值，已验证CPU训练权重逐元素一致。

## 权重选择与主指标

1. 从A期2023年前的训练目标日取末20%作DEV验证；训练端留10日隔离，避免历史输入跨越。
2. DEV输入变换、Z范围、原损失归一化以及新增S只用DEV训练数据拟合；日报仍最晚D-2。
3. 固定种子42，训练alpha=0/0.1/0.3/1.0，每次固定15轮，不按验证结果挑epoch。
4. 在三个正权重中选验证“全日跨能级总能量Tweedie均值偏差”最低者，同分取小权重；零权重是效果参照。
5. 冻结所选正权重，对A/B的42/43/44种子全部使用同一值。

即使正权重不如零权重，仍完成对照并记录 `positive_beats_zero_on_validation=false`，不隐藏负结果。A/B不用于权重、阈值、种子或轮次选择。

预先规定的主指标是 `total_energy_daily_deviance_Jhalf`（单位sqrt(J)）。评价时使用原始日总能量，便于跨期比较；不是MAE，也不是逐体素偏差相加。

必须同时检查日总能量MAE/RMSE、有符号偏差、累计预测/观测比、各能级累计比值、高能日AP、等级召回以及1%/5%物理体积空间覆盖。总能量改善不自动代表高能定位改善。跨能级误差可能抵消，所以不能只看合计。

A/B此前已反复查看，本轮明确为探索性评价；内部选参不会把A/B变成新的独立测试集。

## 运行规模

| 配置 | 内部选择 | 正式对照 | 训练总数 |
| --- | ---: | ---: | ---: |
| full（默认） | 4 | A/B × 三种子 × 两组 = 12 | 16 |
| quick | 4 | A/B × 种子42 × 两组 = 4 | 8 |
| pilot | 4 | 无A/B评价 | 4 |

每次默认15轮、batch=8；继续沿用已有env2和GPU环境。三种profile各用独立输出，不自动拼接旧模型。

```powershell
# 单种子试跑
.\risk_6306_total_energy\run_total_energy.ps1 -Profile quick

# 仅内部选择
.\risk_6306_total_energy\run_total_energy.ps1 -Profile pilot

# 只准备与审计，不训练
.\risk_6306_total_energy\run_total_energy.ps1 -Action audit

# 训练完成后停止，暂不计算正式评价
.\risk_6306_total_energy\run_total_energy.ps1 -Action train

# 从现有模型重算报告，不训练；缺预测可重建
.\risk_6306_total_energy\run_total_energy.ps1 -Action report
```

report须保留原profile、设备、轮次、batch及绘图设置。已完成run重复执行会验证并跳过。旧训练结果不直接拼入主对照，以免配置不一致。

## 数据口径

- 完整日历：A为2023-01-01至2023-06-30（181日），B为2023-07-01至2024-01-17（201日）。旧349日子集只是额外评分。
- 三能级为[1e3,1e4)、[1e4,1e5)、>=1e5 J，低于1e3 J不在本任务目标内。全日总能量仅指这些事件的能量和。
- 沿用旋转坐标、物理域、动态采动输入和D-2日报约束。正式A/B预处理保持原口径；DEV单独拟合并限制事件截止日期。
- 自动从原工程协议追溯旋转数据和日报，核验输入哈希；来源不明确会报错，避免猜测数据会话。所需旧实现已随包提供。
- 显式missing监测状态会停止，未知监测状态按目录观测保留；零观测不等于确认无事件。
- XYZ物理体积预算与旧XY面积预算不同，不能混比。计数覆盖按计数密度排序，能量覆盖按能量密度排序。
- 泊松派生概率仍用于诊断，未额外加入训练。平均事件能量仍是诊断量；零观测计数对应的均值为NA。

## 主要结果

| 文件 | 用途 |
| --- | --- |
| selection/selection.json、validation_scores.csv | 全部候选、冻结权重和选择依据 |
| selection/loss_normalizers.json、audit/*_loss_normalizers.json | 原损失尺度与新增训练能量尺度S |
| daily_total_energy_summary.csv | A/B/AB逐种子总能量偏差、MAE、RMSE、累计比值 |
| primary_comparison.csv | 主评分三种子均值及差值 |
| daily_derived_fields.csv | 正式模型与三个传统基线的每日计数、能量、概率及总能量误差 |
| band_total_ratios.csv | 每个能级和累计阈值的计数、能量预测/观测比 |
| paired_day_total_energy_intervals.csv | 总能量主评分、MAE、偏差及累计比值的配对区间 |
| metrics.csv、seed_summary.csv | 全部能级/阈值的原场评价 |
| daily_grade_summary.csv、grade_metrics.csv | 日级及XY/XYZ等级诊断 |
| high_energy_events.csv | 全部高能事件逐次评价 |
| paired_block_intervals.csv、paired_day_grade_intervals.csv | 原场评价与等级诊断的配对区间 |
| training_curves.csv、training_runs.csv、paired_initialization.csv | 训练曲线、初始化一致性与优化记录 |
| figures/ | 总能量对照、每日及累计曲线、等级、覆盖和所有高能日投影 |

三个传统基线为训练静态、近10日和均匀空间分布，仅作背景参照，不用于选alpha。

7/14/28日配对分块区间各2000次，先对种子取均值；日总能量的AB区间在两期内部独立抽块再合并。零能量分母抽样剔除并记录。区间条件于已拟合模型和已选alpha，不包括重新训练、重新选参不确定性，未做多重比较校正。
偏差接近0、比值接近1为好，其“两个模型之差”为负不一定代表更好。不能把所有差值一律按负值判优。

## 续跑和故障

| 情况 | 处理 |
| --- | --- |
| Ctrl+C正常中断 | 重复原命令，从最后完整epoch继续，已完成模型跳过 |
| 断电/强杀残留锁 | 确认原进程已退出后加 `-ClearLock`；存活进程锁不能清除 |
| 数据准备失败 | 查看终端打印的 `*_preparation_failure_*.zip` |
| 训练/报告失败 | 查看输出内FAILED.json，修复原因后重复同配置命令 |
| 显存不足 | 加 `-BatchSize 4 -Output output_6306_total_energy_v1/full_batch4`，新配置重新进行匹配选参与对照 |
| 修改设备、轮次、输入、源码 | 使用新的 `-Output`；不要删除protocol.json绕过保护 |
| 包完整性失败 | 完整解压，包括PACKAGE_SHA256.json，不能只覆盖单个py |
| CUDA不可用 | 激活env2；确需CPU则加 `-Device cpu` |

脚本不自动安装或升级环境。PowerShell执行受限时，用以下等价命令：

```powershell
python -m risk_6306_total_energy.preflight --device cuda
python -m unittest risk_6306_total_energy._base.test_core risk_6306_total_energy.test_core -v
python -m risk_6306_total_energy.run run --profile full --device cuda
```

必要时追加 `-SourceRun '已有旋转会话路径'` 或 `-Reports '日报CSV路径'`。仍会核验来源。

## 验证范围

31项测试覆盖原实现与新增物理求和、均值评分、训练尺度、两个输出分支梯度、alpha=0精确回归、带辅助损失的epoch恢复、冻结选参、逐日汇总和分期配对抽样。
完整合成流程验证选参、A/B训练、全部评价、图表、打包、完成后重复跳过，以及report缺预测重建且模型文件不变。
DEV/A/B真实准备路径使用的是测试夹具；真实6306数据准备、真实训练和本机GPU运行尚需在用户环境执行。验证记录在VALIDATION.json和validation.log，合成结果不能作为研究结论。

独立合成演练：

```powershell
python -m risk_6306_total_energy.run run --synthetic --epochs 1 --threads 1 --device cpu
```
