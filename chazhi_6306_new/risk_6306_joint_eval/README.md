# 6306 时空联合定位补齐评价 v1

目标：用现有共同场模型回答“未来一天在哪里、哪个时段、时空位置是否同时正确”。本包只核验、推理、评价和绘图，不训练、不调参，不修改既有代码、数据、模型或论文。

## 一条命令运行

将ZIP中的 `risk_6306_joint_eval` 文件夹放入 `E:\bye\code\chazhi_6306_new`，与 `risk_6306_direct4d` 等目录同级。不要将整个压缩包再次嵌套为一层目录。

在原 `env2` 环境和项目根目录运行：

```powershell
.\risk_6306_joint_eval\run_joint_eval.ps1
```

默认先跑25项测试，再核验真实资料，重放12个旧模型并完成评价。输出：

`output_6306_joint_eval_v1\session_main\joint_eval_results.zip`

将这个结果包发回即可。运行失败保留终端错误和生成的 `FAILED.json`，不删除旧模型。

若PowerShell策略不允许脚本，可直接运行：

```powershell
python -m risk_6306_joint_eval.run check
python -m risk_6306_joint_eval.run run --device cuda
```

仅核验、不推理：

```powershell
.\risk_6306_joint_eval\run_joint_eval.ps1 -Action audit
```

## 已核对并固定的项目来源

| 用途 | 默认相对路径 |
|---|---|
| 直接四维实验 | output_6306_direct4d_v1/session_main |
| 工程联合实验 | output_6306_engineering_joint_v1/session_main |
| 投影监督基线 | output_6306_projection_supervision_v1/session_20261101_094819_680064 |
| 旋转数据 | output_6306_rotated_v1/session_20261101_083443_739680 |
| 生产日报 | risk_6306_mining/source/reports_raw.csv |

这些路径来自本次读取的真实实验记录，不搜索“最新session”。项目移动到另一根目录仍可使用，因为默认路径均相对新项目根目录。若某个子目录确实改名，可显式传 `--direct --joint --baseline --source --reports`，但文件内容、模型版本和数据身份仍必须匹配，不能拿不同实验绕过校验。

本包内 `_frozen` 是从当前项目读取并逐文件SHA-256验证一致的24个兼容文件。正式入口从包内冻结版本导入，不依赖工作区旧Python模块的后续改动。里面保留原训练函数是为了忠实保存兼容来源；新入口没有调用它们，也没有训练参数。原始数据、归档、模型仍从旧项目读取，不重复复制大型文件。

原始 `6306_all.csv` 用于事件来源核验；实际网络数据来自已旋转的 `prepared_dataset.npz`，事件坐标来自 `event_alignment.csv`。不重新施加旋转。每次运行核验原始与旋转CSV、样本索引、标签、归一化、坐标审计、日报、模型配置及权重。

## 这轮实际执行什么

- A/B两期，seed 42、43、44；两个已训练工程共同场模型：投影监督与直接四维监督。
- 0次新训练；原推理缓存无完整四维场，所以需要12次旧权重推理。
- 每个模型评价7种分布：原场、固定时间先验、均匀时间、时间与空间独立、固定Z先验、训练静态热点、近期10日热点。
- 生成84行逐期逐种子模型/对照汇总，以及完整逐日和逐事件明细。
- 按固定seed42导出所有高能事件日的六投影对照，不筛选最好看的案例。
- 不对独立六头强行构造四维场：六边缘一般不能唯一确定联合分布。该结构的已有结果继续保留于论文的结构实验。

## 指标如何对应原始目标

| 目标 | 主要输出 |
|---|---|
| XY位置 | xy_ap、XY面积预算覆盖 |
| XYZ三维位置 | xyz_ap、xyz_conditional_nll、XYZ体积预算覆盖 |
| 未来日内部时段T | time_conditional_nll、time_top1_recall、给定XYZ后的时间NLL |
| 联合时空位置 | joint_conditional_nll、TXYZ时空体积覆盖、Poisson NLL/日 |
| 是否发生事件的日期 | day_ap、day_brier、日预测总量，仅作为补充 |

时间范围为北京时间下一自然日，4个6小时箱；Z沿用训练期拟合16箱。不是四维卷积，不是米级和秒级事件点回归。

体积指标使用 `实际裁切XY面积 × Z箱宽`；时空体积再乘时间箱宽。预算固定为1%、2.5%、5%、10%、20%。按期望计数密度排序，面积/体积边界和并列组按期望选择权重处理。**新覆盖指标不能直接当成旧报告按原评分排序的4.8583%面积覆盖。**AP保持原期望计数排序（与泊松占据概率单调等价），无正例时为NaN。

原始事件同日同体素时，计数和事件NLL按事件数加权；AP仍以单元是否发生事件定义。`event_voxels.csv`每行是占据体素，`event_details.csv`每行对应原始event_id。不同模型和种子重复出现同一event_id不增加样本数。`events_in_same_voxel`不能在展开明细里重复求和。

## 关键对照的解释

- **learned vs fixed_time**：保留预测XYZ和日总量，用仅训练期估计的时间先验替换T，检验日内建模整体价值。
- **learned vs independent_time**：保留自身T和XYZ边缘及日总量，仅去除时间—位置关联，检验联合关联价值。
- **learned vs fixed_z**：保留自身TXY边缘，以训练Z先验替代垂向分布。
- **projection vs direct4d**：网络和输入相同，比较完整监督方案；不会把所有差异归因于单一标签维度。
- **train_static/recent10**：计数基线。平滑强度固定为1个体积均匀伪事件；近期基线额外加1个训练先验日。未按评价效果搜索平滑参数。

训练统计只使用对应期训练目标日；近期基线只使用D−10至D−1日，允许B期利用此前已发生的A期记录。原目录监测状态未知这一限制保持不变。

## 结果文件

- `audit.json`：实际评价日和事件数、坐标来源、Z越界、物理面积。
- `metrics.csv / metrics_mean_sd.csv`：84行完整指标和种子均值/样本标准差。
- `daily.csv`：完整日期的事件数、总量、概率误差、定位NLL与预算命中。
- `event_details.csv`：真实ID、坐标、时段、体素排名、预算选择权重。
- `paired_block_intervals.csv`：每期每种子配对差，7/14/28日历日块，2000次重采样；条件于已拟合模型，不重新训练，不校正多重比较。
- `pooled_event_metrics.csv`：A+B事件加权描述性汇总；不把分期AP简单平均为合并AP。
- `figures/`：XYZ/TXYZ覆盖曲线、监督方案配对图。
- `tasks/A_seed42/event_cases/`、`tasks/B_seed42/event_cases/`：所有高能事件日的六视角实况叠加与三维体积选择图。
- `REPORT.md`：中文结果阅读说明，区分三维、日内和联合指标。
- `RESULT_MANIFEST.json`：结果校验；`completed.json`：全部流程完成记录。
- `field_cache/`：重放的完整四维场，用于中断续跑；体积较大，自动排除在提交ZIP之外。

## 运行与故障处理

推荐保持原env2：原实验记录为PyTorch 2.1.1+cu118、CUDA 11.8。脚本严格检查原运行环境，并数值重放六投影、日总量、时间分配。不要为了运行本包升级原环境。`--device cpu`只有原归档满足对应复用检查时可用，当前CUDA归档默认应使用CUDA。

GPU推理仍使用旧batch16；评价主要在CPU执行。只驻留一个模型，四维场用内存映射文件存储，结果包不含权重。请留出约1GB以上空闲磁盘。真实耗时取决于源文件哈希核验、存储速度和CPU排序；本次未在真实目录完成运行，不能预报分钟数。

正常中断后重新运行同一命令：已完成任务和已核验四维场会复用。若进程被强杀遗留锁，在确认没有其他任务运行后：

```powershell
.\risk_6306_joint_eval\run_joint_eval.ps1 -ClearLock
```

若配置/代码/来源改变，原输出会拒绝混写，使用新的 `-Output`。不要删除源实验或绕过哈希、标签及预测一致性检查。

## 本次验证范围

本包25项测试含不等体积预算、并列、零事件、重复计数、关联分解、未来排除、真实网络结构的合成权重保存/重载/重放、缓存篡改拒绝和6任务全流程合成图表/ZIP。测试不是6306真实实验结果。真实模型验证和指标生成需要在原env2运行上面的命令。
