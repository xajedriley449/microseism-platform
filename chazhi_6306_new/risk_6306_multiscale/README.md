# 6306 多分辨率时空预测补充实验 v1

本包承接已完成的 direct4d、joint_eval、intraday 实验。默认使用旋转后的同一物理区域、同一事件目录、同一 A/B 划分与三个随机种子。预测范围仍为未来一天，不扩展到未来 3 天或 7 天。

## 1. 放置位置与最短运行方式

将压缩包解压到 `E:\bye\code\chazhi_6306_new`，应得到：

`E:\bye\code\chazhi_6306_new\risk_6306_multiscale\run_multiscale.ps1`

不要解压到另一个同名项目层，也不要替换原实验目录。在项目根目录的 PowerShell 中运行：

```powershell
conda activate env2
.\risk_6306_multiscale\run_multiscale.ps1 -Action check
.\risk_6306_multiscale\run_multiscale.ps1 -Action audit
.\risk_6306_multiscale\run_multiscale.ps1 -Action all
```

最后一条会先完成不训练的多分辨率评价，再完成两个新训练组及汇总。无需逐个指定时期或种子。若希望先只评价旧结果：

```powershell
.\risk_6306_multiscale\run_multiscale.ps1 -Action frozen
```

之后运行 `-Action all` 会复用已完成阶段。也可使用 Python 入口，不依赖 PowerShell 脚本策略：

```powershell
python -m risk_6306_multiscale.run check
python -m risk_6306_multiscale.run audit
python -m risk_6306_multiscale.run all
```

`audit` 会读取源数据、重建输入、核对来源与训练期统计量；不会前向推断或训练。`check` 只运行小型合成测试。`smoke` 可另行生成合成流程示例，默认写入独立的 `output_6306_multiscale_smoke`，其中结果不属于论文实验。

## 2. 固定实验问题

### 不重训阶段 frozen

读取三组旧模型的完整四维输出：

- `projection`：原三空间视图输入、六投影监督共同场。
- `direct4d`：原三空间视图输入、直接四维监督共同场。
- `intraday`：已完成的完整六视图输入、六投影监督共同场。

优先复用已保存的 `.npy` 四维场及其校验文件。若某场完全未保存，则从校验通过的旧权重重新前向推断；这一步不优化任何参数。二维投影本身不足以恢复完整四维联合分布，程序不会据此伪造四维场。

### 新训练阶段 training

两组都固定使用完整六视图历史输入（XY/XZ/YZ/TX/TY/TZ）和已有因果采动辅助输入，沿用同一个六视图网络。

| 组名 | 监督目标 | 训练次数 |
|---|---|---:|
| fine | 原始细网格四维计数的直接泊松监督 | A/B × 3 种子 = 6 |
| multiscale | 细尺度损失与其余八个粗尺度损失的共同监督 | A/B × 3 种子 = 6 |

两个模型从相同随机初始参数出发，参数量、批次顺序、输入、15 个训练轮次、AdamW 设置均相同；使用最终轮权重，不用 A/B 选模型。总计 12 次新训练。

旧 `direct4d` 输入只有三空间视图，因此不能直接充当这次六视图训练的配对 fine 组；重新训练 fine 是隔离损失作用所必需。旧模型仍作为 frozen 阶段的参考。

两组输出均可严格加总一致。本对照只回答多分辨率监督是否有帮助，不能单独证明“一致性约束导致了精度改善”。

## 3. 尺度定义与损失

数组存储轴为 `(B,T,Z,Y,X)`，不是 `(B,T,X,Y,Z)`。

- 时间：6、12、24 小时；保持同一个自然日边界与 Asia/Shanghai 时区。
- 空间 S0：`(Z,Y,X)=(1,1,1)`，原网格。
- 空间 S1：`(1,2,2)`，合并相邻水平格子，保持 Z 分辨率。
- 空间 S2：`(2,4,4)`，进一步合并水平格子和相邻 Z 层。
- 时间 × 空间形成 9 个固定评价和监督尺度。

这些是预先固定的方法学尺度，不代表已确认的矿方班次或作业分区。X/Y 保持推进/横向坐标。Z 保持目录坐标。奇数边界格保留实际尺寸；不插值、不补造事件、不重复旋转。有效边界面积来自原物理域。

每尺度使用整日半泊松偏差（包含无事件格的预测总量项），除以仅由训练目标估计的正归一化常数。fine 的损失等价于旧直接四维目标在相同标签上的定义；multiscale 固定使用：

`0.5 * normalized_fine_loss + 0.5 * mean(normalized_eight_coarse_losses)`

所有尺度的总权重为 1。粗尺度是同一事件数据的聚合，属于相关的复合监督，不是新增八份独立数据。不在这次对照中叠加额外六投影损失，避免又引入一个变量。

## 4. 源文件与可覆盖路径

默认读取：

```text
output_6306_direct4d_v1/session_main
output_6306_engineering_joint_v1/session_main
output_6306_projection_supervision_v1/session_20261101_094819_680064
output_6306_rotated_v1/session_20261101_083443_739680
output_6306_intraday_v1/session_main
output_6306_joint_eval_v1/session_main
risk_6306_mining/source/reports_raw.csv
```

底层加载器会核对原始/旋转 CSV、事件匹配记录、区域、日期、完整标签、原模型、输入归一化与代码快照。原始 CSV 的哈希是来源审计的一部分；实际事件坐标来自已核验的旋转准备结果。

若只是目录位置不同，可用 `-Direct`、`-Joint`、`-Baseline`、`-Source`、`-Reports`、`-Intraday`、`-JointEval` 指定。但已有实验的身份包含原来源路径；若整体迁移造成身份不一致，不要手动删校验项来“跑通”，应提供错误记录以进行明确迁移适配。

需保留旧权重、协议文件、完成记录和输入准备文件，仅有上传过的精简结果 zip 不足以在一台新电脑重跑。包内已固定依赖的模型/预处理源码，不依赖项目中可能继续修改的同名 Python 包。

## 5. 环境、耗时与恢复

使用原 `env2` 和同一 CUDA PyTorch 环境。实际源模型的环境身份会被核对。不要为本包盲目升级 CUDA/PyTorch；`requirements.txt` 列出所需库，供缺包时检查。

新网络参数量与既有 intraday 模型相同，没有增加预测范围或四维卷积。多尺度损失会增加一些计算开销。16 GB 显存的实际运行仍应以本机为准；如果显存不足，保留错误日志，不要只给某一组改变 batch size。

每轮保存模型、优化器和随机数状态。中断后重复同一条命令，已完成轮次/任务会校验后复用。运行设置、源码或数据改变时，程序要求新输出目录，不会混合实验。

正常 Ctrl+C 会释放运行锁。异常关机后，先确认旧进程已经退出，再加 `-ClearLock`；程序会拒绝清除仍然存活的进程锁。不要同时启动两个指向同一输出目录的任务。

## 6. 输出与返回结果

默认输出：`output_6306_multiscale_v1/session_main/`。

- `audit.json`：样本数、事件数、坐标来源、实验范围。
- `scale_geometry_A/B.json`：各尺度形状、时间/Z 边界、有效面积、体积与时空测度。
- `normalizers_A/B.json`：训练期拟合的尺度损失归一化常数。
- `frozen/`：不重训评价、指标表、图与报告。
- `training/`：新训练的配对评价、指标表、图与报告。
- `models/`：可恢复的训练权重和每轮状态。
- `field_cache/`：本次必要的完整四维推断缓存。
- `multiscale_frozen_results.zip`：仅第一阶段的精简结果。
- **`multiscale_results.zip`：全部完成后发回的结果包。**

精简结果包包含评价 CSV、单事件明细、同尺度信息增益图、配对差异、块重采样区间、运行设置和训练日志，还包含逐日时段概率，以及 seed42 全部高能事件日期的预测—实况对照图。对照图中的 XY 图是对 Z/T 求和后的边缘分布，同一图中各模型共用色标范围；联合定位效果应查看联合指标和单事件明细。结果包不包含体积较大的权重或完整四维场。请保留本地完整输出。

只需重新整理已完成任务时可运行 `-Action report`；只打包可运行 `-Action pack`。两者不训练。已最终完成的实验保持只读，重复运行会直接报告已有结果。

## 7. 解释边界

此次 A/B 已在前期实验中查看过，因此属于探索性补充，不是全新独立验证。固定三个种子不能把 9 个高能事件变成 27 个。程序不会搜索最佳尺度、最佳损失权重，亦不会自动生成“显著提升”的结论。

优先查看各尺度相对训练先验的改善，以及新训练两组的配对差异。24 小时尺度的日内时间定位是平凡任务，不纳入“日内有效性”论证。详细定义见 `METRICS.md`。
