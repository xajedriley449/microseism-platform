# Stage13：生产活动与次日预测

当前版本：Fix1。修复PyTorch 2.1 CPU自检autocast类型与Windows GBK默认编码问题；原版覆盖runtime.py、test_core.py、test_production.py即可。详见FIX1_修复说明.txt。

本版完成“已有采动日报进入模型”的下一步。四组为 `P3_N / P6_N / P3_ACT / P6_ACT`，每组三个种子。继续使用A主干与现有次日四能级标签；只评价未知次日。

## 一次运行

把本文件夹放在 `chazhi_6306_new2` 内，与 `stage06_models` 并列，在env2执行：

```powershell
powershell -ExecutionPolicy Bypass -File .\stage13_production\run_production.ps1
```

或直接 `python .\stage13_production\run.py all --device cuda:0`。

入口会向上寻找包含stage06_models的项目根目录，因此解压在项目内的子目录也可找到数据。若安装在项目外，请显式指定 `--root E:\bye\code\chazhi_6306_new2`（PowerShell包装器用 `-Root`）。路径存在空格时加引号。

需要的现有资料：

- `data/raw/production/reports_raw.csv` 与 `source.json`，即已经迁移的1531条日报及其来源，不需要重新手工录入。
- `stage04_coarse/outputs`、`stage05_domain/outputs`、`stage06_models`。
- 正式完成的 `outputs/stage08_selection_v1` 与 `outputs/stage09_sixviews_v1` 来源协议和数据审计。

不依赖旧项目运行，也不依赖另一个下载的采动审计包或已训练Stage12权重。原始日报须与source.json散列一致；原始行数、工作面与字段错误会显式终止。

## 固定实验

| 组 | 微震输入 | 生产输入 | 输出监督 |
|---|---|---|---|
| P3_N | 7日历史 | 无 | 空间三投影，固定时间先验 |
| P6_N | 相同 | 无 | 空间与时间六投影 |
| P3_ACT | 相同 | 日进尺与节奏 | 与P3_N相同 |
| P6_ACT | 相同 | 相同 | 与P6_N相同 |

种子42/43/44，最多100轮、最少20轮、耐心20轮，有效批量32。沿用Stage12损失权重、训练期时间先验及统一验证选模目标，所有模型从零训练。验证目标为高能日总量、空间分配及条件时间偏差的固定组合，同分按Brier；不按测试AP挑模型。

ACT通过两条路径进入模型：每个历史帧的活动向量经零初始化调制进入时序主干；最后一帧和序列均值通过零初始化MLP形成日总量的有界对数修正（默认界0.75）。这样活动信息能影响日间事件数量及空间表示，不只影响日内分配。P3/P6共用该方式。

N组不执行活动分支。全部模型保留相同尺寸的活动参数容器，便于同初始化和缺失中性检查；分配参数相同不等于有效容量完全相同，报告单列活动参数量。不预设ACT或P6一定优于对照。

## 数据与时间

默认预测D日：微震D-7…D-1；7条生产日报D-8…D-2。每个历史帧h使用h-1日报。3/7日进尺及零进尺持续长度都只在这7条日报内计算，绝不再向前叠加7天。初始短前缀和缺失导致滚动量无效时保留掩码，不把不完整和完整总量混淆。

10个输入分量依次为：日进尺、3日进尺、7日进尺的log归一化值；上限7天的连续零进尺长度；零进尺后恢复推进标记；前5项各自有效掩码。连续零进尺碰到窗口边界或未知日时不冒充完整持续时长。停止和恢复是进尺派生表征，不是独立核实的作业状态。

日进尺的95%尺度只拟合训练目标所用历史，3/7日尺度分别取其3/7倍；不截断异常大值，不使用验证/测试拟合尺度。原始累计进尺和剩余长度用于检查一致性，不输入模型；生产意见保留在审计，不输入模型。日报能量、事件数、危险等级、预警和处置结果均不参与采动特征。

明确的40条多余零日期按旧版规则规范化，保留原值与说明。重复日期不猜测正确日期；原行全部保留，相应日期失效。不使用未来行插值或回填。日进尺与累计增量不一致时标记进尺无效；累计与剩余冲突时分别标记累计值，不混成一种有效性。

默认 `lag_assumption` 明示报送时间尚未核实，D-2并非已证实发布时间。若提供真实报送时间，晚于该历史帧截止的记录会被屏蔽，不能用滞后假设覆盖已知晚报事实。最终版历史档案不等同预测当时收到的档案版本，本轮报告保留这一限定。

真实报送表格式：`source_day,available_at,source`。available_at必须包含时区，来源不得空。没有证据时保持缺失，不填造。

```powershell
# 只核查真实资料，正式全分期，不训练
.\stage13_production\run_production.ps1 -Action prepare

# 额外再滞后一天，目标日最多使用D-3；自动产生不同身份目录
.\stage13_production\run_production.ps1 -LagDays 2

# 有真实报送表时才使用；没有足够核实记录会拒绝训练
.\stage13_production\run_production.ps1 -AvailabilityPolicy verified_only -ReleaseFile data\raw\production\release_times.csv

# CPU真实小子集工程验收（不是研究实验）
.\stage13_production\run_production.ps1 -Smoke -Device cpu -Precision fp32 -CudaGraphs off
```

每个分期最近日报覆盖默认须至少80%，这是预设工程门槛，不是学术定律。本次真实原始资料在滞后假设下：训练675/679、验证355/358、测试375/375；七条齐全比例另报。真实报送时间核验比例目前为零，不与数据内容覆盖混为一谈。

## GPU与Windows

保留单进程CPU/GPU缓存、自动选择8/16/32物理批量、AMP以及原生CUDA Graphs。有效批量固定32；物理批量不足时梯度累积。测速仅使用训练数据，不用验证或测试分数选执行方式。

日总量两个MLP、输出概率归一化、损失保持FP32，避免BF16造成日级概率并列。AMP需通过损失和梯度误差检查；CUDA Graphs需通过两步参数更新等价性检查。失败自动回退可用方式，不依赖torch.compile或Triton。

显存预算默认80%；是否常驻缓存依据可用显存决定。记录每轮吞吐、显存峰值和GPU负载，不承诺显存占满或固定利用率。`--device cuda`与cuda:0都可识别；默认cuda:0。未检测到CUDA时显式报错，不偷偷转CPU跑正式训练。

模型断点写成独立版本文件，再更新小型指针，避免反复覆盖可能被Windows锁住的last.pt。运行目录加互斥锁。Ctrl+C后在完整更新边界保存；再次执行同命令续训。已经完成的同身份模型会跳过。不要同时启动同一输出目录。

环境使用现有Python 3.11、PyTorch 2.1.1+CUDA、NumPy/Pandas/Matplotlib即可；脚本不会自动升级或安装依赖。交付环境使用CPU验证，实际Windows/CUDA能力由本机测速核验。

## 自动输出

输出在 `outputs/stage13_production_v1/run_/<身份>/`；`latest.json`记录具体位置。代码、配置、源资料或时间策略变化都会改变身份，原结果保留。

- `report.html`：四组结果、同种子差值、六视图的采动增益交互、收敛表、日级误报漏报及案例。
- `production_daily.csv`：每天的清洗值、独立有效掩码和源行号。
- `production_row_audit.csv`、`production_issues.csv`：原始行、日期规范化和待核对记录。
- `production_frame_availability.csv`、`production_join_audit.csv`：逐帧、逐目标追溯使用的日报、时间依据和不可用原因。
- `auxiliary_audit.json`：内容覆盖、7日完整率、真实报送核验比例和训练尺度。
- `evaluation/paired_differences.csv`：ACT−N及P6−P3，四能级、全部种子。
- `evaluation/interaction_effect.csv`：`(P6_ACT-P6_N)-(P3_ACT-P3_N)`，检验六视图是否获得更大采动增益。
- `evaluation/activity_use_diagnostic.csv`：保持权重、活动数值置零但保留掩码的推理扰动；检查是否真的使用数值，不当作公平重训对照或物理停产情景。
- `evaluation/daily_metrics_by_availability.csv`：所有模型在相同可用日期子集上的补充评价，主结果仍保留全部目标日。
- `gpu_utilization.csv`、`execution.json`、各模型`history.json`：实际负载、测速选择、吞吐与收敛。

`all`完成后自动生成旁边的`<身份>_feedback.zip`，包含上述审计、结果、代码和预测；排除大体积缓存及模型权重。将这个反馈包发回即可分析，不需要整个输出目录。

## 解释结果

以未知次日的高能日级AP、Brier和冻结阈值下误报漏报为主要关注；同时报告空间AP/覆盖及条件时间NLL。空间覆盖是三个二维投影各自面积预算后的平均，不称为三维体积覆盖。P3使用固定训练时间先验，P6学习日内修正；保留均匀/固定/近期时间先验对照及Historical_mean、Recent7/28日级基线。

达到100轮但未早停的组标记needs_convergence_review，不自动给表现较差的模型追加训练。若后续统一扩大预算，应另立协议对所有组实施。

六视图是共享日总量的二维边缘，不保证唯一恢复四维联合分布。当前测试期已用于开发，本轮仍为探索性比较。未接煤壁距离和地质，本包也不会生成伪造的mining_positions.csv；位置锚点和报送时间可以后续有证据时接续补齐。

## 常见错误

1. 缺Stage08/09正式来源：先检查是否在chazhi_6306_new2根目录及对应outputs；不要复制另一个项目的协议冒充。
2. 日报SHA256不符：保留原件，核对source.json；不要为通过检查随意改散列。修订应有新的来源记录。
3. CUDA不可用：确认当前终端为env2，执行 `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`。
4. 已冻结执行精度冲突：同输出身份的执行方式固定；需要强制FP32/eager时用新的 `--output outputs/stage13_fp32_check`，避免混用断点。
5. 主目录已被运行锁定：结束另一同目录进程后重试，不重复启动竞争GPU。
6. PowerShell策略限制：使用上面的`-ExecutionPolicy Bypass`命令或直接调用run.py。

纯软件测试：`python -m unittest stage13_production.test_core stage13_production.test_production -v`。测试使用合成夹具；真实CPU smoke也只有小样本和2轮，均不能用于宣称研究精度。
