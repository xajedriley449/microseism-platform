# 6306 六视角未来标签监督 v1

这版检验的是**六视角作为未来标签和损失约束**，并非再增加六视角输入。
固定过去10个自然日的 XY、XZ、YZ 三视角输入，用相同模型、相同随机初始化和批次顺序比较三组监督。

| 组别 | 主任务 | 附加监督 |
|---|---|---|
| base | 次日 XY 网格占用 + 次日全域事件占用 | 无 |
| space | 同上 | XZ、YZ 事件计数 |
| six | 同上 | 保持 space 相同权重，再增加 TX、TY、TZ 事件计数 |

所有标签仅统计 E >= 10^5 J 的事件。历史输入保留事件数、低能事件能量、高能事件能量三个通道。
旧版独立日期头没有复用；三组均从同一个未来场计算日级分数。应比较本轮三组配对差值，不能把新旧模型差值都归因于辅助损失。

## 安装与运行

将压缩包中的整个 `risk_6306_projection_supervision` 文件夹解压到项目根目录，例如：

```
E:\bye\code\chazhi_6306_new\risk_6306_projection_supervision\
```

不替换 `risk_6306_rotated`、`risk_6306_views` 或其他旧实验文件。继续使用当前 env2 的 PyTorch/CUDA 环境，无需重新安装 PyTorch。
依赖为已有的 numpy、pandas、scipy、scikit-learn、matplotlib、torch。

在项目根目录运行：

```powershell
.\risk_6306_projection_supervision\run_projection_supervision.ps1
```

默认流程：合成单元测试 → 核对旋转实验和源文件哈希 → 重建三视角历史表示和六投影标签 → 检查数据与分组 → 保存核验结果。**不会训练真实模型**。
最后应显示 `Audit complete; NO model training:`。

正式训练：

```powershell
.\risk_6306_projection_supervision\run_projection_supervision.ps1 -Action run
```

此命令重新执行核验，然后内部调权和正式训练。通常包含：

- A/B 各7次内部训练：1个 base、3个空间权重、3个时间权重，共14次；只使用seed42。
- A/B × 3个监督组 × seed42/43/44，共18次最终训练。
- 每次固定15轮，使用最后一轮；不根据A/B分数挑轮次。
- 合计最多32次训练。若内部验证只有单一类别，跳过该期调权，固定两项权重为0.1，并记录原因。

只保留seed42的缩小实验（仍保留内部调权）：

```powershell
.\risk_6306_projection_supervision\run_projection_supervision.ps1 -Action run -Seed42Only
```

CPU模式：增加 `-Device cpu`。CPU训练可能较慢。
只运行单元测试：`python -m unittest risk_6306_projection_supervision.test_projection -v`。

## 数据来源和坐标

默认读取 `output_6306_rotated_v1` 下最新的、带 `rotated_experiment_complete` 完成记录的 session。
本次开发时当前正式目录为 `session_20261101_083443_739680`。可以明确指定：

```powershell
.\risk_6306_projection_supervision\run_projection_supervision.ps1 -SourceRun .\output_6306_rotated_v1\session_20261101_083443_739680
```

读取该目录的已核验事件对应表和重建网格，不加载任何旧模型权重。
核对原始 `6306_all.csv`、`6306_xyzet_rotated.csv`、清洗文件及旋转实验缓存的SHA256，变化就停止。
X为推进方向、Y为横向；CSV已旋转，仅读取已核验的局部坐标，不进行第二次旋转。
保持同一物理评价范围、逐日XY高能事件数、usable日期和有效平方米报警预算。
XY输入取自已核验的缓存；XZ/YZ按同一批历史事件重建。
边界网格按与原物理范围相交的有效面积计算，域外格不进入损失和指标。

## T的定义

默认预测次日北京时间的四个时段：`[00:00,06:00)`、`[06:00,12:00)`、`[12:00,18:00)`、`[18:00,24:00)`。
因此TX/TY/TZ约束真实的**次日日内分布**；不宣称预测到精确震发时刻。
历史XYZ仍按自然日汇总，并没有额外输入历史日内事件时间；日内分布能否从这些历史特征学到，需要本轮结果检验，也可能主要学到训练期的时段频率。
读取事件原始带时区datetime，并检查与本地自然日一致，不用相对秒t推算本地日期。
在训练历史内检查时间不全落入同一分格，记录分格分布；目录含秒级时间不等于仪器或登记精度已独立验证。

可预先修改分格，例如 `-TimeBins 2`。允许2、3、4、6、8、12、24格。
不要看完A/B结果后逐个尝试分格再选最高分；这会造成评估集选择偏差。不同分格必须用新输出目录。
未来窗口仍是一个自然日，因此没有跨日标签重叠；输入永远截止目标日前一天。

## 模型和损失

三个ConvLSTM分别编码历史XY、XZ、YZ。保留物理轴，通过广播和共同Z交互形成共享特征。
解码为非负强度 `lambda[t,z,y,x]`，表示每个未来时空格的预期高能事件数。
使用有效XY面积先验，域外强度严格为零。Z范围与尺度只由实际训练历史拟合，Z越界事件投到固定边界并单独计数，不扩轴、不丢事件。

投影求和：

```
XY = sum over T,Z     XZ = sum over T,Y     YZ = sum over T,X
TX = sum over Z,Y     TY = sum over Z,X     TZ = sum over Y,X
day = sum over T,Z,Y,X
```

真实标签是同一未来事件集合的硬计数，不使用KDE平滑。六个投影的总事件数必须逐日相等，XY必须逐格复现原旋转标签。
所有预测投影同样来自共同场，保证边缘计数相容；六个二维投影仍不能唯一确定四维联合分布。

占用概率按Poisson工作模型计算 `p=1-exp(-lambda)`；**不直接相加发生概率**。这种概率需要另行检验和校准，不直接称工程预警概率。
本轮为了保留已有主任务，XY和日级使用二元占用标签；新增投影使用事件计数标签。

```
Lmain = 0.5 * (BCE_XY / Htrain_XY + BCE_day / Htrain_day)
Lspace = mean(normalized_half_Poisson_deviance_XZ, normalized_half_Poisson_deviance_YZ)
Ltime = mean(normalized_half_Poisson_deviance_TX, TY, TZ)
L = Lmain + weight_space * Lspace + weight_time * Ltime
```

每个辅助损失除以训练标签整体常数均值预测的平均半Poisson偏差；不使用评估标签确定归一化。
所有视角先在自身有效格上求平均，再在同类视角间求平均，避免单纯由网格数量决定损失权重。

## 内部验证与可比性

每个A/B期从其可用训练日期末20%建立内部验证。内部训练目标日早于首个验证日10天以上，避免与验证历史窗口重叠。
内层的Z范围、输入缩放、损失归一化、初始化基率均重新在内部训练数据拟合，不能沿用外层统计量。
辅助权重候选预先固定为0.1、0.3、1.0，用公共XY/日级归一化BCE选择；相同分数选较小权重。
先选空间权重，再在保持该空间权重下选时间权重。base不参与启用组的正权重候选，但作为独立基准保留。
所以“选出了一个辅助权重”不意味着辅助监督优于base；最终仍要看配对结果。

两期都完成内部选择后才评价A/B。随后从头在各期全训练段训练正式三组，绝不加载旧六视图模型。
三个组参数量、同seed初始化和样本顺序均核对相同。目标信息和梯度不同正是实验自变量。
base和space没有直接日内监督，T方向分布不具可辨识保证，不能把它们的时间图当已验证预测。

## 输出和解读

结果写到新建的 `output_6306_projection_supervision_v1/session_...`：

| 文件 | 内容 |
|---|---|
| `audit_completed.json` | 数据核验完成；此文件本身不表示训练完成 |
| `label_preview.png` | 一个训练日期的六投影标签，仅核验用途 |
| `sample_coverage.csv` | 内部/最终训练与评价样本数、事件数 |
| `prepared/*/audit.json` | 时间分格、训练期缩放、Z边界及越界计数 |
| `prepared/*/labels.npz` | 六投影计数、日期、时间/空间边界及分组索引 |
| `selection/*/candidates.csv` | 各候选的内部验证公共损失 |
| `selected_weights.json` | 最终权重及是否采用预先指定回退 |
| `models/*/run_config.json` | 完整配置、数据/代码身份、参数量与初始化指纹 |
| `models/*/last_model.pth` | 最后第15轮模型 |
| `models/*/predictions.npz` | 六视角、日级、时间分格的预测强度和日期索引，键值不是概率 |
| `metrics.csv`、`metrics_mean_sd.csv` | 分seed和均值/标准差指标 |
| `paired_comparisons.csv` | space-base、six-space、six-base的配对差值 |
| `daily_scores.csv`、`time_bin_scores.csv` | 日期/时段概率分数、真实事件数 |
| `event_cell_ranks.csv` | 事件日内空间排名与该日期排名 |
| `view_metrics.csv` | 各投影占用AP，辅助描述，不用于A/B选模型 |
| `completed.json`、`REPORT.md` | 全部训练完成记录和结果汇总 |

`day_AP`来自公共强度场，而非旧独立日期头；`daily_max_AP`仍是当日最大网格分数的日期排序。
`cell_AP`同时包含日期与空间排序；`time_bin_AP`同时包含日期与日内分格排序。
`event_time_top1_recall`按事件数统计事件日内最高分时段覆盖，遇到并列分数按并列数量分摊。
固定面积覆盖率不等于日期预警正确率。三个随机种子没有增加独立事件数；A/B已被查看，本轮仍属探索性研究。

## 重跑与错误处理

默认每次新建session，不覆盖旧输出。`-Output`可指定目录以复用其中已完整完成且配置/输入/代码哈希匹配的子训练。
每轮训练进度打印到终端；`loss_log.csv`在第15轮后一次性写入并核对完整性，整组汇总前再检查所有子训练文件哈希。
发生训练中断时保留未完成子目录；本版不恢复优化器中间状态。用新输出目录重跑，避免把残缺模型当完整结果。
源数据、脚本、环境版本、时间分格或设置改变时，拒绝复用原结果。
使用 `-Output` 复用已经完成的session时只能使用 `-Action run`。

核验报错请保留最早的Python异常与`sample_coverage.csv`；不要靠删除事件、修改哈希或改标签让检查通过。
Windows PowerShell入口需在本机env2运行；开发验证在Linux CPU合成环境中完成，未替代本机真实数据核验。
