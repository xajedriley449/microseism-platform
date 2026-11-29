# 6306：采动信息接入多投影一致性框架 v1

这是针对你当前项目生成的完整补充实验包。目的只有一个：把既有采动信息接入共同四维计数场，并用独立六头作成对比较。**完成这一个固定四组对照后收尾，不自动增加变量、种子、训练轮数或调参。**

## 最先做这三步

1. 解压，将整个 `risk_6306_engineering_joint` 文件夹放到原项目根目录，与 `risk_6306_structure_control`、`risk_6306_mining`、`data` 并列。
2. 激活此前成功运行实验的 `env2`，PowerShell 切到原项目根目录。
3. 执行：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1
```

对应的 Python 入口是：

```powershell
python -u -m risk_6306_engineering_joint.run run
```

PowerShell 默认先检查依赖并运行16项合成测试，再核验真实数据、旧模型与日报，复现旧模型预测，训练新增模型，统一评价、出图和打包。合成测试不会使用真实目录多训练一遍。

新包只新增一个独立目录；无需覆盖任何原脚本。当前 VS Code 连接的 `handoff` 模式不能直接写入源码，因此这是可解压运行的交付包，尚未安装到你的项目。

## 实验规模固定

|输出结构|仅历史微震信息|历史微震加既有采动信息|
|---|---|---|
|共同四维计数场|核验后复用旧6个模型|新增6个模型|
|独立六投影头|核验后复用旧6个模型|新增6个模型|

每个单元包含 A/B 两时期 × 种子42、43、44。默认新增12次训练，每次15轮；最终得到24行逐种子指标。复现旧权重的推理不计为新增训练。不会训练其他候选或自动扩大预算。

保持未来一天 E≥10^5 J、10天历史、原XYZ三视图、原时间/Z分格、原旋转物理域、原有效面积预算、原six损失权重、AdamW、学习率0.001、weight decay 0.0001、batch size 16、hidden 16、threads 4。最终模型固定取第15轮，不根据A/B成绩挑选。

## 这次具体接入什么

沿用现有日报提取的7个通道：

|通道|处理|
|---|---|
|日报推进量|只用训练目标对应的历史帧拟合最大值缩放|
|停产意见|沿用既有分类；这是日报意见，不等同于独立核实的实际生产|
|推进量有效掩码|缺失、矛盾、重复日期标记|
|生产意见有效掩码|不认识的状态与缺失单独标记|
|近似工作面线段距离|局部网格中心到累计进尺确定的250m线段的平面距离，单位km|
|有符号超前距离|局部u减累计进尺，单位km|
|工作面位置有效掩码|未知位置不补值|

原事件网格已经是旋转局部坐标，直接计算距离，不能再次进行CAD转局部坐标。距离是平面近似量，不称三维距离或实测煤壁距离。未加入岩性、煤厚、断层、地质等新变量。

工程信息以独立ConvLSTM分支编码，在原XY融合特征处作残差相加，然后进入原共同场或原独立投影头。不同结构采用相同初始化的工程分支；分支输出层零初始化，让各自初始预测与对应旧模型一致。第一步先更新输出层，随后梯度进入工程编码器。历史窗口中完全没有有效工程信息的位置，残差严格为零。

不把距离像事件计数那样求和成六个投影。共同场仍输出非负T×Z×Y×X期望计数，六幅预测图由它求和得到；工程信息不会破坏计数一致性。

## 防止未来信息进入输入

- 历史帧h只使用h−1日报；预测D日使用D−10至D−1的历史，最多接触D−2日报。
- 不使用目标日或D−1日报，不按未来进尺插值，不向前填补缺失日报，不剔除缺报日期。
- 未逐条核实日报发布时间，因此保留原额外一天滞后的假设。
- 日报不读能量、微震事件数、危险等级、处置结果等字段。
- 微震归一化、Z边界和损失统计仍由各期训练部分拟合；推进量缩放也只使用训练历史。
- `audit/sample_report_lineage.csv` 逐目标日期列出历史起止、最新可用日报和有效帧数。

## 运行前需要保留的原文件

必需的真实输入包括：

- `input_6306_levels`、`input_6306_daily_xy`、`data/6306_all.csv`、`data/6306_xyzet_rotated.csv`。
- `output_6306_rotated_v1` 中原旋转数据准备结果。
- `output_6306_projection_supervision_v1` 中原15轮实验结果与6个six模型。
- 默认复用时：`output_6306_structure_control_v1/session_main`，包括6个独立头模型。
- `risk_6306_mining/source/reports_raw.csv` 与相邻 `source.json`。

无需重新读取整批CAD/Word/PDF，无需重新提取日报。包内 `_legacy` 保存经原始SHA-256核对的数据、模型与评价依赖；不依赖其他旧目录中可能改动过的Python代码，但仍需要上述真实数据与旧权重。

默认从已完成的结构对照 `protocol.json` 定位它所用的原投影监督session，避免误选空目录或45轮诊断结果。本次读取到的对应关系是：

- 结构对照：`output_6306_structure_control_v1/session_main`。
- 投影监督：`output_6306_projection_supervision_v1/session_20261101_094819_680064`。
- 旋转数据：`output_6306_rotated_v1/session_20261101_083443_739680`。

这些目录名用于理解来源，正常运行无需手工填写。迁移路径时可明确指定：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1 `
  -Structure '.\output_6306_structure_control_v1\session_main' `
  -Baseline '.\output_6306_projection_supervision_v1\session_20261101_094819_680064' `
  -SourceRun '.\output_6306_rotated_v1\session_20261101_083443_739680'
```

## 常用操作

只检查环境和合成测试，不读取真实模型：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1 -Action check
```

核验真实数据、配置、权重和日报，不训练：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1 -Action audit
```

正式运行及中断后续跑，使用同一条命令：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1
```

已通过测试后续跑可加 `-SkipTests`。每个epoch保存模型、优化器、批序生成器和PyTorch随机状态，中断最多重算尚未完整保存的一轮；完成的模型会校验后跳过。不要删除完成记录来绕过核验。

所有训练已完成、但评价/绘图中断时，只继续汇总：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1 -Action report -SkipTests
```

`report`要求全部模型训练完成；缺少模型会停止，不会偷偷补训。整个实验已完成时，再运行会核验完成记录并退出。篡改或缺失已标记完成的文件会被报告，不会自动覆盖修复。

指定Python解释器或新的输出目录：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1 -Python 'python' -Output '.\output_6306_engineering_joint_v1\session_custom'
```

`-Python`可以换成env2中python.exe的完整路径。不同配置必须使用不同输出目录。

如果确实无法恢复旧运行环境，可显式选择成套重训：

```powershell
.\risk_6306_engineering_joint\run_joint.ps1 -Policy refit -Output '.\output_6306_engineering_joint_v1\session_refit'
```

这会训练全部24个模型，仍固定15轮，不自动执行。只有CPU时再加 `-Device cpu`。该选项不跳过原任务、源码、数据和初始权重的身份核验；不能用来绕过损坏数据。它是环境不兼容时的备选，不是默认追加要求。

## 输出和回传

默认目录：`output_6306_engineering_joint_v1/session_main`。

|文件|用途|
|---|---|
|`engineering_joint_results.zip`|运行结束后回传这个文件即可；不含大模型、断点、原始目录|
|`REPORT.md`、`SUMMARY.json`|说明、预算与完成情况|
|`metrics.csv`、`metrics_mean_sd.csv`|全部24组及每组种子均值/标准差|
|`paired_differences.csv`|工程增益、结构差异、交互差异的逐种子结果|
|`contrast_summary.csv`|上述差异按时期汇总|
|`parameter_counts.csv`|参数量与初始化指纹|
|`daily_scores.csv`、`event_cell_ranks.csv`|逐日期预测和事件格空间排名|
|`time_head_metrics.csv`、`time_bin_scores.csv`|TX/TY/TZ均报告；主时段输出预先固定为TX|
|`view_metrics.csv`|六投影各自的占用AP|
|`consistency_daily.csv`、`consistency_summary.csv`|六投影总量、共享轴和日/时段关系，共28项/天|
|`comparison.png`、`interaction.png`|四组结果及交互差异|
|`case_*.png`|各时期首/中/末事件日、种子42的六投影图，按时间选例|
|`audit/`|工程来源、缺失掩码、逐样本时间限制和训练期缩放|
|`models/`、`predictions/`|本地保留权重、续跑断点和预测数组|

CSV同时生成90KB以内的分片，便于后续完整分析。结果包包含日期、工程进尺和网格信息，应按原数据用途保管。`ARCHIVE_MANIFEST.json`记录包内文件校验值。

## 如何解释结果

主预测指标是网格AP和日级AP。有效面积覆盖、Brier、时段AP、日内条件NLL及一致性是并列补充。AP不是准确率；覆盖率不等于日期预警准确率；由期望计数转概率使用Poisson工作假设。

四项成对比较分别是：共同场加工程减仅微震、独立头加工程减仅微震、仅微震下共同场减独立头、加工程下共同场减独立头。交互差异是两种结构工程增益之差。`delta`保留原指标方向；`signed_advantage`调整为越大越有利。

工程分支增加参数，本轮检验的是“该工程信息接入方案”的整体效果，不能严格证明纯粹的信息增益；两种输出结构参数化不同，也不能把所有差异归因于一致性。原损失权重来自共同场内部选择，因此不声称分别充分调参后的最优对比。

A/B此前已反复查看，本轮属于探索性补充；三个种子不是三个独立事件样本，不给出显著性或创新性保证。若结果有升有降，如实报告并结束这组实验，不为追求提升扩展变量清单。

## 常见问题处理

|提示|处理|
|---|---|
|缺少torch等模块 / CUDA unavailable|先进入原env2，或用 `-Python` 指定正确解释器；脚本不会自动安装或升级环境|
|PowerShell禁止执行脚本|使用上述 `python -u -m ... run` 入口；不必修改系统执行策略|
|Old runtime differs|恢复原PyTorch 2.1.1+cu118与CUDA设备环境；或显式新目录 `-Policy refit`|
|多个旧session / 找不到baseline|按上面的 `-Baseline`、`-SourceRun` 显式指定原目录|
|缺少独立头模型|检查 `-Structure` 是否指向已完成结构对照；备选为显式整套refit|
|Report CSV differs|恢复与原 `source.json` 匹配的日报CSV，不能手改哈希掩盖差异|
|Configuration/input/code changed|保持原代码、配置与输入继续；有意变更时使用新输出目录|
|stale lock|确认旧进程已停止后加 `-ClearLock`；脚本仅允许清理本机已结束进程的锁|
|CUDA out of memory|关闭占GPU的其他任务后同命令续跑；不自动减batch size破坏冻结协议|
|模型训练完成但绘图中断|使用 `-Action report -SkipTests`，保留现有目录|

## 验证范围

交付前在CPU上实际通过16项合成测试，包括坐标距离、D−2时间限制、未来扰动、重复/缺失日报、仅训练历史缩放、零初始化同预测、两结构梯度、28项一致性、准确续跑、文件篡改拦截、原微震模型训练复现、四组差值、空事件指标、文件锁及完整24组流程/归档/重复执行。

同时核验了你的真实日报提取文件哈希和解析：1531条原始记录形成1528个日期，位置有效1523日。它只是源数据解析验证，不代表6306真实训练已经完成。

容器没有CUDA和Windows PowerShell，因此尚未执行真实GPU训练或Windows PowerShell入口。Python入口、模型训练和报告流程已通过CPU合成验证；实际运行时会在原env2再执行同一套测试。
