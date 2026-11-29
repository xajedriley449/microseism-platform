# 6306：冻结 DEV 校准、统一基线比较与告警评价（v1）

## 本轮要回答什么

已有结果表明，定位排序、总量误差和概率可信度并不总是同时改善。本轮固定已有模型，检验：**输出校准能否减轻计数/能量总量偏差，保留高能计数空间定位能力？这种收益是否也出现在强基线上？**

不新增神经网络损失，不重新寻找 A/B 上的最佳辅助权重。原始与校准结果都保留；无收益、退步、gamma=0 都正常输出。脚本不会把校准成功当作必然结果。

## 最短运行方法

把 ZIP 中的 `risk_6306_calibration` 文件夹解压到项目根目录，与 `risk_6306_derived_fields` 等目录并列。保留原目录和原输出。

在项目根目录的 PowerShell 中运行：

```powershell
conda activate env2
powershell -ExecutionPolicy Bypass -File .\risk_6306_calibration\run_calibration.ps1 -Device cuda
```

默认项目为脚本目录的上一级。预期项目为 `E:\bye\code\chazhi_6306_new`。已有 env2 包含所需依赖时无需重装。要求 Python 3.9+、PyTorch 2.1+；不要用普通 pip 命令替换现有 CUDA torch。

默认读取：

| 来源 | 目录 |
|---|---|
| 单任务/无约束模型 | `output_6306_count_energy_v1/full` |
| 基础模型及四个体素辅助模型 | `output_6306_derived_fields_v1/full_voxel` |
| 旧逐日等级辅助 | `output_6306_derived_grade_v1/full` |
| 旧逐日总能量辅助 | `output_6306_total_energy_v1/full` |

这些必须是包含 `models/`、`predictions/` 的本地实验目录，不能用仅供查看的结果 ZIP 代替。脚本验证模型完成记录、哈希、架构、权重、训练设置、训练/评价日期、训练统计量、数据指纹及有效域。

通常只补 **3 个 DEV 模型 × 原有 15 epochs × seed42**：count_fixed、energy_only、independent。已有 DEV 和 A/B 模型/预测直接复用。若某个预测文件缺失但对应模型完整，则仅重做推理，写进新目录。不会自动重新训练 A/B。全部 13 个方法都获得同一校准流程；神经模型 A/B 使用原有 seeds42/43/44，历史参考仅计算一次。

输出：`output_6306_calibration_v1/full/`。未实测你的 GPU 运行耗时，不提供虚假的分钟承诺。评价会计算分块置信区间，训练结束后仍需继续运行一段时间。

## 运行完查看什么

先打开 `REPORT.html`，再查以下表。需要后续分析时提供 `calibration_results.zip` 即可，不必逐一发截图。

| 文件 | 用途 |
|---|---|
| `REPORT.html` | 自包含文字说明、本地图片、A+B 汇总和结果表链接 |
| `seed_summary.csv` | A/B/AB 各方法原始/校准的主要指标，种子均值 |
| `decision_summary.csv` | 校准相对自身原始输出的收益/代价和自动判读，不将探索性区间当成最终证明 |
| `metrics.csv` | 每期、每种子完整指标；主结果和两种敏感性结果分列 |
| `daily_metrics.csv` | 全自然日误差、分能级总量、概率、等级、告警决策 |
| `calibration_factors.csv` / `calibration/*.json` | 系数、gamma、DEV 日期、候选分数与拟合警告 |
| `thresholds/*.csv` | DEV 冻结时间阈值、实际 DEV 告警天数 |
| `alarm_metrics.csv` | 时间预算×空间预算：覆盖、精确率、召回、误报日、实际工作量代理 |
| `paired_intervals.csv` | 7/14/28 天区块配对区间；校准前后及相对计数单任务 |
| `period_AP.csv` | A/B 分期高能体素与逐日 AP；AB 逐日 AP 另见 metrics |
| `probability_calibration.csv` | 高能逐日概率可靠性分箱 |
| `structural_consistency.csv` | 能量等级上下界、零计数正能量违例 |
| `rank_invariance.csv` | 每能级计数归一化空间形状、排序不变检查 |
| `audit/depth_events.csv` | 评价事件原有字段、训练深度层/体素支持、罕见深部标志 |
| `event_audit_predictions.csv` | 所有高能及罕见深部事件在各模型下的预测及覆盖 |
| `audit/*_geometry.json` | 已旋转坐标、真实体积和有效域，不做第二次旋转 |
| `source_inventory.csv` / `registry.json` | 每个模型/预测实际来自哪里 |
| `calibration_results.zip` | 便于回传分析的结果包；不含模型和完整体素场 |

报告中的能量 MAE 单位为 J，评价的是每单元/每日聚合能量；要解释为密度需除以实际单元体积。空间告警排序采用计数或能量除以体积，预算采用真实体积，不按像素数。

## 精确的实验设计

### 1. 公平对照

13 个方法：count_fixed、energy_only、independent、base、voxel_total_count、voxel_total_energy、voxel_high_occupancy、voxel_max_grade、daily_grade、daily_energy、uniform、static、recent10。

每种方法均输出 raw 和 calibrated。independent 额外输出 projected（只投影能量等级边界）。因此能区分边界修正收益与校准收益。四个体素辅助使用此前固定的最佳正权重消融模型，即使其 DEV 最优策略实际选了零权重；不会把正权重消融伪装成 DEV 获胜方案。

`count_fixed` 指训练时只有计数任务；校准后每事件平均能量可改变，不再固定为训练均值。`energy_only` 始终不生成计数、等级概率或计数告警。

### 2. 只在 2023 年以前拟合

沿用原 DEV：训练和验证之间保留 10 日 purge。正常数据下 DEV 评价段为 2022-06-06 至 2022-12-31，共 209 天。对其按时间切分前 70%（146天）拟合，后 30%（63天）选择 gamma。记录真实日期，不写死索引。

逐能级计数缩放 a_j 使用拟合段观察/预测总量比，加入相当于 20 个预测均值日的固定收缩项，并限制在 [0.1,10]。能量缩放 b_j 在同一拟合段最小化分能级逐日 Tweedie p=1.5 偏差，范围同上。

然后比较 gamma∈{0,0.25,0.5,1}，以 a^gamma、b^gamma 在 DEV 后段上的“训练期归一化逐日分能级计数偏差+能量偏差”选择，能量单任务只用能量项。归一化来自共同 DEV 训练期；数值并列取较小 gamma。gamma=0 是正式候选，不隐藏失败。

每种方法只用 seed42 拟合一次系数，冻结用于 A/B 及三个种子，避免为不同种子单独找最好系数。但不同重训练窗口的输出偏差可能改变，**系数迁移并无保证**。

DEV 此前也用于辅助权重选择，是重复使用的开发数据；A/B 已被查看、用于提出本轮思路，因此本轮仍是探索性验证，不能称为完全未见测试集上的确认结果。下一阶段若需要强泛化论证，应另找未来时段或其他工作面。

### 3. 输出变换

```text
lambda'_j(v) = a_j * lambda_j(v)
Q'_j(v) = clip(b_j * Q_j(v), lower_j*lambda'_j(v), upper_j*lambda'_j(v))
```

lower=[1e3,1e4,1e5] J，upper=[1e4,1e5,+inf] J；零计数强制零能量。上界作为闭区间数值投影；原始能级标签仍遵循 [lower,upper)。有效域外保持零。

所有总量、p3、最大等级概率和 Q/lambda 由输出派生，不添加独立概率头。概率公式依赖泊松工作假设，不保证适用于聚集/过度离散过程。

每个能级 a_j 在所有体素和日期上相同，所以该能级逐日计数密度排序、条件空间 NLL 不变。代码用 float64 核查；排名和并列单元评价复用原始计数排序，避免浮点乘法破坏完全并列。**不承诺跨能级求和后的空间排序、能量排序不变。**

### 4. 固定告警预算

空间预算 1%、2.5%、5%、10%、20% 的有效物理体积。边界与并列得分以分数权重实现精确预算，是“期望覆盖”，不是实际整单元告警调度方案。

时间预算在 DEV 上选择 5%、10%、20% 分位阈值，严格大于阈值才告警；并列值都不报，DEV 实际告警数不超过 floor(n×budget)。然后冻结阈值用于 A/B。**A/B 不按测试期排名事后挑选 top-k 天**，实际告警比例可以偏离 DEV 预算。

由于逐能级正比例缩放，校准前后采用对应 DEV 分位阈值时，计数时间告警理论上也相同。评价用等价原始尺度不等式保留浮点并列。这组对照是检查“量值修正是否保留定位/决策”，不是预设告警覆盖会提高。若想增加排序信息，需要后续改变特征、表示或训练任务，而非继续调全局系数。

该任务只预测次日窗口，没有日内发生时刻模型，不输出虚假的精准提前量；告警天数、告警时空比例仅作工作量代理。

### 5. 深部事件与统计区间

已知 `2023-05-26` 事件 `ev_a778945cc425ef5dcfed121d`（z≈-912.61m）及所有训练期未见深度层事件全部保留。源字段随 audit 导出；脚本不能仅凭坐标认定定位错误。事件定位质量、台站覆盖和原始波形需另查。

`sensitivity=all_days` 是主结果。`exclude_known_deep_day_diagnostic` 和 `exclude_novel_depth_days_diagnostic` 仅诊断极端日影响，不据此重新挑模型/系数，也不覆盖主结果。

区间比较使用同日同种子配对，先平均匹配种子，再在 A/B 内分别作循环区块 bootstrap（7/14/28日），避免把 3 个种子当成 3 倍高能事件。高能指标采用事件加权总和比，不平均无事件日；没有高能事件的抽样不产生比率，valid_draws 单独报告。区间为探索性、未校正多重比较；模型训练本身的不确定性没有被日区块完全覆盖。

## 容错、恢复与可选命令

中断后直接重新执行原命令。训练按 epoch 恢复；已完成预测、系数、逐模型评价可复用。`FAILED.json` 保存异常。正常退出会释放锁；若机器断电留下锁，在确认旧进程结束后加 `-ClearLock`，代码仍会核实 PID。

```powershell
# 仅检查来源模型及缓存，不训练
powershell -ExecutionPolicy Bypass -File .\risk_6306_calibration\run_calibration.ps1 -Mode audit

# 已完成实验重新生成报告/区间（无训练、无需访问原数据）
powershell -ExecutionPolicy Bypass -File .\risk_6306_calibration\run_calibration.ps1 -Mode report

# 查看完成状态/错误
powershell -ExecutionPolicy Bypass -File .\risk_6306_calibration\run_calibration.ps1 -Mode status

# 按需保留完整校准体素场，磁盘开销可达数 GB；必须从首次运行就指定
powershell -ExecutionPolicy Bypass -File .\risk_6306_calibration\run_calibration.ps1 -Device cuda -SaveFields

# 原始输出不在默认目录时覆盖路径
powershell -ExecutionPolicy Bypass -File .\risk_6306_calibration\run_calibration.ps1 -Device cuda -CountRun 'D:\runs\count\full' -FieldsRun 'D:\runs\fields\full_voxel' -GradeRun 'D:\runs\grade\full' -EnergyRun 'D:\runs\energy\full'
```

若旋转 session 无法唯一确定，追加 `-SourceRun '...\output_6306_rotated_v1\session_...'`；不会猜测多个 session 中哪个正确。`-Reports` 可指定冻结的工程报告 CSV。

来源缺失/哈希改变、日期不一致、显式监测缺失、越出训练深度域等问题会直接说明并停止，不会悄悄漏掉对照。不要删除原始结果来“修复”错误。如果变更代码、来源、设备、SaveFields 等冻结配置，使用新的 `-Output` 目录。报告重建的 bootstrap 次数可以单独调整。

默认不另外保存校准 NPZ：已有原始 NPZ+固定系数足以重算，评价缓存与结果 ZIP 仍完整保留。可选 SaveFields 中的 `energy` 为单元聚合能量，不是已除以体积的密度。

## 测试与实现文件

```powershell
python -m risk_6306_calibration.test_core
python -m risk_6306_calibration.run --synthetic --device cpu --bootstrap-repeats 100
```

Synthetic 使用独立目录，含两个 epoch 的微型数据模型；辅助方法名字共享 coupled 测试模型，只验证管线兼容性，不构成科研结果或实际辅助损失复现。详见 `VALIDATION.json`。本包尚未在你的真实 GPU/完整数据上执行；不能把交付前合成测试理解成真实校准已产生收益。

主模块：sources.py（来源与缺失 DEV）、calibration.py（系数与数值不变性）、evaluation.py（评价/事件核查）、report.py（区间/图表/结果 ZIP）、run.py（恢复与调度）。`_base` 是此前已验证的冻结模型、损失及数据读取代码，核心 model.py/loss.py 哈希与现有实验核对。
