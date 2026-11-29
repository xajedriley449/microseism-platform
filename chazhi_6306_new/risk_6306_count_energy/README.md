# 6306 三维计数与能量联合预测

此包在已有6306项目中独立运行。新增目录为 `risk_6306_count_energy`，默认输出为 `output_6306_count_energy_v1`。不修改既有实验、原始目录、工作面坐标或论文。

## 最少操作

将本压缩包内的 `risk_6306_count_energy` 文件夹放在项目根目录，与 `risk_6306_multilevel`、`data` 并列。不要套入第二层同名文件夹。

在已有 env2 的项目根目录 PowerShell 中执行：

```powershell
conda activate env2
.\risk_6306_count_energy\run_count_energy.ps1
```

该命令默认跑完整方案：环境检查 → 18项测试 → 数据审计 → A/B两期×三种子×四组，共24次训练，每组固定15轮 → 模型重载 → 三个传统基线 → 所有评价 → 图表 → 结果ZIP。没有需要人工确认才能继续的中途步骤。

## 2026-11-04 日期兼容修复

修复数据准备阶段 `TypeError: Expected unicode, got numpy.str_`：在传给 `pd.Timestamp` 前，将 NumPy 日期字符串显式转为 Python `str`。保持 D-2 日报滞后、数据划分和模型定义不变，无需更换 pandas、NumPy 或 CUDA 环境。

更新时，将本包 `risk_6306_count_energy` 文件夹覆盖到项目根目录，包括更新后的 `PACKAGE_SHA256.json`。只改代码而漏掉校验文件会触发完整性检查。未进入训练、仅留下 `*_preparation_failure_*` 诊断的运行，可以覆盖后直接重复原命令；无需删除失败诊断。已经有 `protocol.json` 或模型的其他运行必须另选 `-Output`，保留既有结果。

新增回归测试使用 NumPy Unicode 日期数组，走实际 `prepare()` 的 A/B 样本清单生成路径，检查日期、D-2 滞后及 181/201 日评价划分。外部源文件读取和昂贵空间历史构建使用小型测试夹具，不能替代真实6306数据验证。原版的合成训练绕过 `prepare()`，因此未发现此问题。

完成后，主要文件：

```text
output_6306_count_energy_v1/full/REPORT.md
output_6306_count_energy_v1/full/SUMMARY.json
output_6306_count_energy_v1/full/count_energy_results.zip
```

下次需要分析时提供 `count_energy_results.zip` 即可。不要打包整个旧项目或所有权重。

## 三种预设

| 命令参数 | 日期与种子 | 训练次数 | 用途 |
| --- | --- | ---: | --- |
| 默认，或 `-Profile full` | A/B两期，42/43/44 | 24 | 完整配对实验 |
| `-Profile quick` | A/B两期，42 | 8 | 单种子技术试跑，仍为已查看评价期上的探索 |
| `-Profile pilot` | A期训练范围内，最后20%自然日作为内部验证；种子42 | 4 | 开发期验证，训练与验证历史之间留10日间隔 |

三种预设各自有独立输出目录。quick与full不能混写。pilot用于技术筛查，不自动根据结果改变完整方案。

```powershell
.\risk_6306_count_energy\run_count_energy.ps1 -Profile quick
.\risk_6306_count_energy\run_count_energy.ps1 -Profile pilot
```

## 只检查、只训练、重算报告

```powershell
# 只检查真实数据，不训练
.\risk_6306_count_energy\run_count_energy.ps1 -Action audit

# 训练完全部模型后停止，不开始评价
.\risk_6306_count_energy\run_count_energy.ps1 -Action train

# 从已经训练完成的模型与预测重算，不启动训练
.\risk_6306_count_energy\run_count_energy.ps1 -Action report
```

如原运行是quick，重算时也加 `-Profile quick`。同一输出必须保持原设备、batch、轮次和绘图设置。重复执行已完成的普通run会核验结果哈希并退出，不重训。

## 四组模型及公平比较

| 组名 | 监督 | 输出 |
| --- | --- | --- |
| count_fixed | 三能级计数 | 计数；能量=计数×本期训练集对应能级事件加权平均能量 |
| energy_only | 三能级累计能量 | 能量；不把能量倒算成伪造计数 |
| independent | 计数+能量 | 相同共享主干、两个独立非负输出头 |
| coupled | 计数+能量 | 计数×受能级范围限制的单事件平均能量参数 |

输入使用历史10日XY/XZ/YZ微震视图及已有7通道采动信息；共享ConvLSTM与融合结构沿用既有模型思路。输出直接为 `batch×3能级×Z×Y×X`。不输入或监督TX/TY/TZ，不把日内时段再加回来。

同一期、同一种子下四组共享主干的初始权重逐字节一致。count_fixed、independent、coupled的计数头初始化相同。independent和coupled参数量相同；单任务组参数更少，参数与时间表明确报告，不声称四组等参数。

coupled以 `Q_j = lambda_j * m_j` 生成各能级累计能量，前两级的m使用有界sigmoid映射，最高能级用下界加softplus且不设上界。Q单位为J/体素/全天，密度为Q除以有效体积；输出的几何投影先求和计数或能量，不直接相加不同体素的密度。

计数均值采用Poisson偏差；能量先除以该能级下界，再用Tweedie p=1.5均值偏差。后者允许零值，以条件均值为预测对象，不声称能级内能量标记满足Gamma分布，也不把两项损失相加说成完整联合似然。

各任务均固定使用细体素、2倍聚合、4倍聚合、全日总量四个尺度。每个尺度、每个能级的归一化值由训练集和均匀体积分配基线损失确定；不使用评价标签确定归一化。单任务只优化自己的损失，多任务以相同系数相加。固定AdamW、梯度裁剪、最终epoch，不挑最佳评价分数或最佳种子。

## 数据口径

- 从已有旋转实验的 `prepared_dataset.npz`、`event_alignment.csv` 和坐标审计读取。原始CSV、输入数据、旋转缓存均按既有记录核验哈希。
- 优先从 `output_6306_engineering_joint_v1/session_main/protocol.json` 追溯原旋转数据会话。无明确记录时，只在候选唯一时自动选择；多个候选则要求 `-SourceRun`。
- 默认重新按完整日历训练和评价：A期2023-01-01至2023-06-30，181日；B期2023-07-01至2024-01-17，201日。排除目标日的域外事件本身，不因它们删除整个日历日或随后10日。
- 原349日可用标记仅用于同一组新预测的附加评价。新全日历训练模型不与旧模型绝对指标混成严格配对结论。
- 未来标签直接由次日事件落格，保留同格多事件和真实累计能量，不对标签做KDE。历史输入沿用原平滑表示与训练历史拟合的缩放。
- Z范围仅按训练历史拟合。新目标不允许悄悄把域外高程裁切到边缘；若发生越界会保存审计并停止。
- 保留未知监测状态并明确按目录观测解释。若发现明确missing监测日期则停止，避免当作真实无事件日。
- 7通道采动信息延续原保守滞后，预测D日所用最晚日报为D-2；没有新引入未取得的班次、爆破、地质或台站变量。
- 三能级是[10³,10⁴)、[10⁴,10⁵)、≥10⁵ J。低于10³ J事件仍可存在于原历史输入，但不进入这轮三个输出目标。0级表示无达到10³ J事件，并非绝对无震或安全等级。

旧解析接口以冻结快照随包提供，来源和原SHA256记录在 `source_provenance.json`。这避免后续其他实验改动旧Python模块导致本轮难以复算；仍依赖用户已有的数据文件。

## 评价与输出

- 逐能级及累计阈值：XYZ网格AP、日级AP、含零格的Poisson计数NLL、条件空间NLL、日总量误差。
- 能量：原J尺度MAE、按物理体积加权的密度MAE（J/m³，全天累计）、log1p误差、正例体素误差、日总量MAE、Tweedie均值偏差、累计能量。
- 1%、2.5%、5%、10%、20%精确XYZ物理体积预算下，分别按计数密度、能量密度选择单元，报告事件覆盖、能量覆盖。边界格使用真实裁切体积，并列和截断以分数权重处理。
- 对全域均匀密度，允许两个float32机器精度范围内的缓存舍入误差并视为全并列，避免均匀基线因数值舍入产生虚假空间排序；其他场按精确分数并列处理。
- 三个无需神经网络训练的基线：训练期静态三维热点、均匀体积分配、前10个自然日热点。近期热点混入5%训练期静态场以避免零概率；平滑尺度固定1个体素，计数和能量用相同正核并守恒总量。
- 日、XY网格日、XYZ体素日的最高能量等级：四类宏F1、各级召回、NLL、Brier、混淆矩阵和概率可靠性分箱。能量单任务无此概率输出，标为不适用。
- 相容性：预测累计能量是否违反对应能级与期望计数的上下界。结构恒等式成立不等于准确或已校准。
- 7/14/28日配对分块区间，各2000次；先对配对种子取均值，再按自然日共同抽样，记录无事件抽样数。区间条件于已拟合模型，未校正多重比较。
- 每个高能事件的独立明细。所有高能评价日自动生成XY/XZ/YZ预测与真实能量投影图，固定使用种子42，不选择最好案例。图中坐标是网格索引，精确物理边界见audit。
- 保存参数量、训练时间、GPU峰值已分配显存及推理时间。推理计时包含组装输入、设备传输和返回CPU，排除模型加载与预热，不可直接与纯GPU核时间混比。

结果ZIP含报告、CSV、审计、图表和哈希目录；大型预测与模型留在本机，report可重新调用。AB汇总只合并可加总量，AP在分期报告，不把分期平均AP冒充合并AP。

## 中断和异常

| 情况 | 操作 |
| --- | --- |
| 正常Ctrl+C中断 | 重复相同命令；从最后完整epoch恢复 |
| 关机/强杀留下锁 | 确认旧进程已停止后，同命令追加 `-ClearLock`；程序会拒绝清除仍存活进程的锁 |
| CUDA内存不足 | 用 `-BatchSize 4 -Output output_6306_count_energy_v1/full_batch4` 从独立目录运行；不要混合batch配置 |
| 显示CUDA不可用 | 确认激活env2与Python路径；CPU仅需追加 `-Device cpu`，但真实24组训练可能很慢 |
| PowerShell禁止脚本 | 使用下方等价Python命令；不用修改系统执行策略 |
| 原数据哈希不一致 | 不自动忽略或重算为新哈希；核对是否改动旧数据，恢复对应归档或另行确定新数据版本 |
| 数据准备失败 | 同级目录生成 `*_preparation_failure_时间.zip`，包含已完成审计与错误原因 |
| 训练/评价失败 | 查看输出目录 `FAILED.json`；其中保留完整堆栈。临时pending文件不作为完成结果 |
| 更改轮次、设备或实现 | 使用新的 `-Output`；保护已有结果，禁止悄悄覆盖 |

```powershell
python -m risk_6306_count_energy.preflight --device cuda
python -m unittest risk_6306_count_energy.test_core -v
python -m risk_6306_count_energy.run run --profile full --device cuda
```

如需显式指定旋转数据：

```powershell
.\risk_6306_count_energy\run_count_energy.ps1 -SourceRun 'output_6306_rotated_v1\session_20261101_083443_739680'
```

只使用与本项目已核验数据对应的会话；示例会话不替代自动追溯结果。

## 环境与验证范围

优先使用现有env2，脚本不自动安装或升级PyTorch/CUDA。缺少普通科学计算依赖时可执行：

```powershell
python -m pip install numpy pandas scipy scikit-learn matplotlib
```

PyTorch使用你已能运行旧实验的GPU版本。包提供 `requirements.txt` 作为依赖清单，不建议盲目升级已有可用CUDA环境。

交付前在独立CPU环境执行数值测试、四组合成训练和完整评价/打包，并检查模型重载、精确epoch续训。详见 `VALIDATION.json`。这些合成数据不是6306真实结果；未声称本机16GB GPU和真实原始文件已完成新实验。

可自行复跑完全不接触真实数据的演练：

```powershell
python -m risk_6306_count_energy.run run --synthetic --epochs 1 --threads 1 --device cpu
```

## 停止范围

本轮回答四个问题：能量是否能超越固定能级均值乘计数；普通联合学习是否有收益；有界耦合是否优于独立头；中高能空间定位是否得到改善或保持。完成预设比较后直接据结果写作，不自动追加网络、地质变量、阈值搜索或更多分支。
