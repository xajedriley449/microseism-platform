# 6306 派生日级最高能量等级监督对照

本包独立安装在 `risk_6306_derived_grade`，默认写入 `output_6306_derived_grade_v1`。
保留既有 `risk_6306_count_energy` 和全部旧结果。依赖原项目的旋转数据与日报源文件；所需旧模型、指标和预处理代码已随包提供，不依赖旧Python包是否被修改。

## 一次安装，一条命令

把压缩包内 `risk_6306_derived_grade` 文件夹放到项目根目录，与 `data` 并列；不要多套一层同名目录。

```powershell
conda activate env2
.\risk_6306_derived_grade\run_derived_grade.ps1
```

默认运行环境检查、28项测试、真实数据审计、训练期内部权重选择、A/B三种子对照、评价、图表和ZIP打包。无需中途人工选择参数。

完成后查看：

```text
output_6306_derived_grade_v1/full/REPORT.md
output_6306_derived_grade_v1/full/derived_grade_results.zip
```

需要分析时只提供 `derived_grade_results.zip`，不必上传权重或全部旧实验。

## 本轮只改变一项监督

两组都使用原有耦合网络，输出三能级期望计数 `lambda_j`，并通过有界平均事件能量参数生成 `Q_j = lambda_j * m_j`。

| 组名 | 网络 | 损失 |
| --- | --- | --- |
| coupled_base | 原耦合网络 | 原计数 + 原能量损失 |
| coupled_grade | 完全相同的网络 | 原计数 + 原能量损失 + alpha × 日级最高能量等级NLL |

先将各能级预测计数沿XYZ求和，再以条件独立Poisson工作假设派生全日四类概率。没有新增分类头、总量头或任何额外输入。
新增损失使用真实全日最高能量等级：0表示无E≥10³ J；1/2/3分别对应最高事件能量位于[10³,10⁴)、[10⁴,10⁵)、≥10⁵ J。

数学定义为 `L_grade = mean(-log P(Lmax = observed_grade))`，不加类别权重、不用focal、不同时添加高能占据BCE。计算使用float64日计数和稳定的 `log(-expm1(-lambda))`；极小速率保护为1e-12，无softmax、无argmax参与反向传播。

原计数与能量损失的训练归一化、能级权重、细格/2倍/4倍/全日空间尺度均保持不变。`alpha=0`分支连“加零损失”都不做，已通过与上一版CPU训练权重逐元素完全一致的验证。
正式两组会重新训练，用同一种子获得完全相同的初始权重、参数量和样本顺序；不把旧输出中的不同配置模型混入主对照。

## 权重如何选择

1. 从A期训练日期（2023-01-01之前）取末20%的目标日作为DEV验证集。训练末端再剔除10日，避免训练目标与验证历史重叠。
2. DEV的输入缩放、Z范围、计数/能量训练统计和损失归一化只从DEV训练部分拟合；日报最晚为目标日D-2。
3. 固定种子42，分别跑 `alpha=0, 0.1, 0.3, 1.0`，每组固定15轮，不选最好epoch。
4. 在正权重0.1/0.3/1.0中按最低验证日级等级NLL选择；完全同分取更小权重。零权重用于判断辅助监督是否在DEV上有益。
5. 冻结这个正权重，用于A/B的全部正式训练；A/B评价标签不用于选权重、阈值、种子或轮次。

如果最佳正权重仍不如零权重，脚本会记录 `positive_beats_zero_on_validation=false`，继续完成并如实报告两组对照，绝不把“挑出了一个正权重”写成验证成功。
同一输出目录的选择记录不可悄悄更新；更改代码、数据或参数必须使用新输出。

## 运行规模与命令

| 配置 | 内部选择 | 正式对照 | 总训练次数 |
| --- | ---: | ---: | ---: |
| full（默认） | 4 | A/B × 42/43/44 × 2组 = 12 | 16 |
| quick | 4 | A/B × 种子42 × 2组 = 4 | 8 |
| pilot | 4 | 不进行A/B评价 | 4 |

每次默认15轮，模型与输入维度沿用上一轮。quick/pilot/full各自独立，不跨输出目录自动拼接模型。

```powershell
# 单种子技术试跑
.\risk_6306_derived_grade\run_derived_grade.ps1 -Profile quick

# 仅内部选择
.\risk_6306_derived_grade\run_derived_grade.ps1 -Profile pilot

# 仅准备与审计真实数据，不训练
.\risk_6306_derived_grade\run_derived_grade.ps1 -Action audit

# 完成选择与正式训练后停止，暂不计算正式评价
.\risk_6306_derived_grade\run_derived_grade.ps1 -Action train

# 已完成训练后重算；不会启动训练，缺少预测时从现有模型重建
.\risk_6306_derived_grade\run_derived_grade.ps1 -Action report
```

report须保持原profile、轮次、batch、设备及绘图设置。重复已完成的run会验证结果哈希并退出。

## 数据、结果和解释范围

- 保持完整日历：A为2023-01-01至2023-06-30，181日；B为2023-07-01至2024-01-17，201日。旧349日子集仅为附加评分。
- 从旧工程实验协议自动追溯原旋转输入；多候选且无法追溯时明确报错，不猜数据会话。原始文件与缓存哈希仍需匹配。
- 原始目录、旋转坐标、物理范围及正式A/B预处理保持原口径；DEV单独拟合。DEV只审计其训练/验证目标的Z越界，不以A/B目标决定DEV是否有效。正式A/B仍拒绝目标越界。
- 只覆盖E≥10³ J。期望累计能量Q单位J，密度必须除以有效体积；不解释成围岩应变能密度。
- 全日历未知监测状态保留并按目录观测解释；明确missing监测状态停止，避免静默补零。
- 本轮唯一主指标：日级最高等级NLL。必须同时报告Brier、四类召回、宏F1、高能日AP、总量误差与中高能空间定位。
- 空间覆盖率是精确XYZ物理体积预算，使用1%、2.5%、5%、10%、20%；不可与旧XY面积预算直接混比。
- 三个传统基线保留原计数/能量/等级评价用于背景参照；主配对比较仅coupled_grade减coupled_base。
- 7/14/28日配对分块区间，每种2000次，先对种子取均值。高能召回遇到零正例抽样时剔除并记录数量。区间条件于已拟合模型与选定权重，未涵盖重新选择/训练不确定性，也未做多重比较校正。
- A/B已经反复查看，仍是探索性评价；内部选参不使A/B变成新的独立测试集。
- grade3召回固定使用argmax，不根据结果降低阈值。新增损失不保证稀有事件召回或概率校准改善。

主要文件：

| 文件 | 内容 |
| --- | --- |
| selection/selection.json、validation_scores.csv | alpha选择依据，完整验证候选表现 |
| daily_derived_fields.csv | 正式模型每日三能级计数/能量、总量、全域体积平均能量密度、四类概率、平均事件能量诊断 |
| daily_grade_summary.csv | 日级等级逐种子、分期和合并评价；合并AP直接由每日预测计算 |
| metrics.csv、seed_summary.csv | 全部能级/阈值的场评价，保留上一轮计算方法 |
| grade_metrics.csv、confusion_matrices.csv、probability_reliability.csv | 日、XY、XYZ粒度评价及可靠性分箱 |
| paired_day_grade_intervals.csv | 日级等级主指标和相关指标配对区间 |
| paired_block_intervals.csv | 原计数、能量和空间覆盖配对区间 |
| high_energy_events.csv | 每次高能事件单独结果 |
| training_curves.csv、training_runs.csv、paired_initialization.csv | 训练曲线、训练记录与完整初始化配对核验 |
| figures/ | 内部选择曲线、等级比较、高能日概率、覆盖曲线、所有高能日能量投影 |

`daily_derived_fields.csv`的密度是全域体积平均值，不冒充完整三维密度图。完整XYZ预测仍保存于predictions中的count/energy数组，可据真实体积派生密度。总平均事件能量在期望计数≤1e-8时标为NA；无事件观测平均值为NA，未作为标签补零或加入损失。

## 中断、故障与环境

| 情况 | 处理 |
| --- | --- |
| 正常Ctrl+C中断 | 重复原命令，从最后完整epoch继续；已完成候选和模型跳过 |
| 关机/强杀残留锁 | 原进程已停止后加 `-ClearLock`；仍存活的进程锁不能清除 |
| 数据准备失败 | 查看终端打印的 `*_preparation_failure_*.zip`，保留完整审计和堆栈 |
| 训练/评价失败 | 查看当前输出 `FAILED.json`；修复原因后重复同配置命令 |
| CUDA显存不足 | 改用 `-BatchSize 4 -Output output_6306_derived_grade_v1/full_batch4`，会重新进行匹配配置的选择和对照 |
| 修改轮次、设备、输入或源码 | 使用新的 `-Output`，不要删除旧protocol.json绕过保护 |
| 包完整性失败 | 使用完整解压包，包括PACKAGE_SHA256.json；不要只覆盖单个py文件 |
| CUDA不可用 | 激活已有env2；确需CPU时加 `-Device cpu` |

脚本不自动安装或升级环境。依赖清单见requirements.txt，优先沿用已完成上一轮实验的env2。
PowerShell不能执行脚本时，使用等价命令：

```powershell
python -m risk_6306_derived_grade.preflight --device cuda
python -m unittest risk_6306_derived_grade._base.test_core risk_6306_derived_grade.test_core -v
python -m risk_6306_derived_grade.run run --profile full --device cuda
```

数据源必须手动指定时，在PowerShell命令后追加 `-SourceRun '已有旋转会话路径'` 或 `-Reports '日报CSV路径'`；会继续核验来源，不接受未登记的临时数据。

## 已验证的范围

验证包括稳定概率公式、四类标签、空间先聚合、梯度回传、alpha=0与原训练逐元素一致、带等级监督的精确epoch续训、DEV/A/B准备路径的NumPy日期回归、配对初始化、内部选择、合成数据A/B训练/评价/图表/打包、重复运行跳过及report缺预测重建。
真实6306准备、真实训练和用户GPU尚未在交付环境执行。详见VALIDATION.json和validation.log；合成结果不能用于论文。

可以自行运行不接触真实数据的8次小模型演练（DEV四候选、合成A/B各两组，每组一轮）：

```powershell
python -m risk_6306_derived_grade.run run --synthetic --epochs 1 --threads 1 --device cpu
```

## 方法依据

- Last & Penrose, *Lectures on the Poisson Process*：https://stoch.math.kit.edu/img/Last/lastpenrose2017.pdf
- Gneiting & Raftery (2007), *Strictly Proper Scoring Rules, Prediction, and Estimation*, DOI 10.1198/016214506000001437：https://sites.stat.washington.edu/people/raftery/Research/PDF/Gneiting2007jasa.pdf

这些理论支持概率派生和评分方法，不构成本矿数据满足Poisson假设或模型必然有效的证据。
