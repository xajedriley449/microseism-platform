# 6306 Stage08：通用指标复核与A/B/C统一比较

这轮取消“高能日AP必须达到0.5”的预设门槛。主表改为日级Precision、Recall、F1、TP/FP/FN、报警天数比例；空间部分保留固定1%、2.5%、5%体积下事件覆盖率；四个能级的日计数给出MAE、RMSE和R²。AP、PR面积、ROC-AUC、Brier与NLL作为辅助诊断，完整保留，不隐去不理想的结果。

## 放置

将整个 `stage08_selection` 文件夹放进 `chazhi_6306_new2` 根目录，与 `stage04_coarse`、`stage05_domain`、`stage06_models`、`stage07_refinement` 并列。只新增文件夹，不覆盖前阶段，不处理旧项目或raw资料。

沿用env2环境与前阶段依赖（PyTorch、NumPy、pandas、SciPy、scikit-learn、Matplotlib）。本包没有安装依赖的联网动作。Formal CUDA运行仍需在你的电脑执行。

## 先看现有结果，无需重训

本包 `verified_stage07_review/report.html` 已用你上传的正式Stage07结果和原始输入计算。其来源身份、公式文件和计数选择均核验过；复核脚本可重复运行：

```powershell
conda activate env2
python .\stage08_selection\review_stage07.py
```

默认读取 `outputs/stage07_refinement_v1` 和 `outputs/stage06_abc_v1`，输出 `outputs/stage08_metric_review/report.html`。来源另有名称可用 `--source` 指定Stage07路径；Stage06协议仍需位于默认正式输出目录。

该复核只对可由冻结公式精确恢复的高能日计数方法进行补充评价，不读取旧float32体素和作为日分数。若另一来源的高能计数仍选择neural，脚本会说明不适用，避免假装恢复原始头输出。

## A/B/C统一比较，一条命令

```powershell
.\stage08_selection\run_stage08.ps1
```

这会自动自检、审计来源、训练、冻结验证选择、评价、出图、打包。不需要逐个模型运行。断电后重复同一命令，按批次断点恢复，已完成任务跳过。错误时自动输出failure.txt及诊断ZIP。

默认A/B/C × 42/43/44三种子，共9次训练。每个模型最多80轮、至少20轮；总体验证损失与高能验证联合NLL均连续10轮无改善时停止。相同训练中分别保存 `best_overall.pt` 与 `best_high.pt`，不是18次训练。整个训练损失沿用Stage06。

为什么从第1轮重新开始：Stage06仅保存总体损失最佳权重，不能从现有文件恢复早期各轮的高能最佳权重。原A/C只训练20轮，B已延长，不能直接据此判定哪个编码器更好。本轮给三者相同训练机会，仍需报告参数量差异。

主权重用验证集高能联合NLL选择，用于连续概率场的稳定早停；AP不是选模目标。总体损失最佳权重作为同一路径的选择方式对照。最终编码器只根据各种子验证分数均值选择，不按测试F1选赢家。

每个权重的日报警阈值在验证集上最大化F1（完全同分优先更高阈值），随后固定到测试集；不使用测试集最佳阈值，也不把全测试期排名前若干天冒充实时警报。验证期仅6个高能日，阈值估计仍应结合完整混淆矩阵理解。

## 输出

- `outputs/stage08_selection_v1/report.html`：通用指标主表、损失分解、训练成本、种子明细、图集入口。
- `comparison_per_seed.csv`、`comparison_mean.csv`、`comparison_seed_std.csv`：四能级、两种权重选择、全日与有记录日子集。
- `selection_frozen_before_test.json`：架构、各模型/能级报警阈值、色标和KDE尺度，均由训练或验证确定。
- `evaluations/*/test/daily_metrics.csv`：逐日计数、发生概率、空间覆盖与损失分解；`rates.npy`保留原日总量，`event_ranks.csv`保留各事件空间名次。
- `visuals/A`、`B`、`C`：高能三投影对照、四能级、3D体素。验证选择的主编码器输出所有测试日；其余输出全部高能日+8个均匀日历案例。统一验证色标。
- `outputs/stage08_selection_v1_feedback.zip`：回传结果包，含指标、日志、完整案例图，不含权重及全量体素预测；完整逐日图保留在本地。

主图显示泊松模型下投影列至少发生一次事件的概率，三维图展示固定预算内空间排名。工作面轮廓只是静态CAD参考，尚未引入每日推进线或岩性；不对既往破裂点做硬性禁止。

## 指标口径

|指标|定义与用途|
|---|---|
|Precision|TP/(TP+FP)，报警日里真正高能日的比例|
|Recall|TP/(TP+FN)，实际高能日的检出率|
|F1|2TP/(2TP+FP+FN)，兼顾两者|
|FPR|FP/(FP+TN)，无高能日中误报的比例|
|False_alarm_fraction|FP/(TP+FP)，报警中误报的比例，与FPR分开|
|空间覆盖率|每天选相同体积预算，按实际事件数加权命中；不是日级Recall|
|AP|scikit-learn非插值average_precision；直接按原日总量μ排序|
|PR-AUC_trapezoid|PR曲线梯形积分；与AP不同，大量同分时尤其要分开解释|
|MAE/RMSE|各能级每日事件数误差；不对大量0日使用MAPE|

零报警时Precision约定为0；无实际阳性时Recall为null；无预测/实际阳性时F1约定0。数值约定写入评价说明。Accuracy保留辅助：你当前测试期即便天天报无高能，也有365/375=97.33%的Accuracy，因此不能把它作主要成绩。

原网络的float32长向量softmax有微小累加误差，守恒校验容许相对2e-4；主日分数直接取原始μ，避免微小误差把本应同分的日期排成不同先后。验证损失分解省略与模型无关的计数阶乘常数。低能日计数很大时概率可能饱和为1，所以排序也用μ。

## 研究边界与文献

固定下一自然日、E≥10^5 J、原研究域与原日期划分；不为了指标分数修改标签、能量阈值或测试阳性比例。已看过的测试期是开发迭代，不作为新的盲测证据。三个种子反映训练变动，不构成三份独立事件样本。

文献对照采用以下原文；任务、时间窗、阳性比例不同，数值不直接当作你的达标线：

- Zhan et al. (2026), An early warning method for high-energy mine seismic events based on spatiotemporal clustering and fractal dimension analysis. https://doi.org/10.1007/s40948-026-01113-x
- Chen et al. (2026), Interpretable Tree-Based Models for Predicting Short-Term Rockburst Risk Considering Multiple Factors. https://doi.org/10.1002/ese3.70513
- 秦长坤等 (2024), 基于模态分解和深度学习的煤矿微震时序预测方法. https://doi.org/10.13225/j.cnki.jccs.2023.1151
- AP定义：https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html

## 其他入口与交付验证

```powershell
.\stage08_selection\run_stage08.ps1 -Action doctor
.\stage08_selection\run_stage08.ps1 -Action test -Device cpu
.\stage08_selection\run_stage08.ps1 -Action smoke -Device cpu
.\stage08_selection\run_stage08.ps1 -Action report
.\stage08_selection\run_stage08.ps1 -Action pack
```

`smoke`使用真实数据子集与全21840体素网格，仅运行1种子2轮，输出明确标为SMOKE，不能解读为正式预测结果。交付前已检查原始日总量与输出一致、NLL分解、验证阈值冻结、同分AP、概率饱和、双选择早停、CPU断点恢复，以及A/B/C端到端小样本训练评价出图。未在交付环境运行完整GPU实验。
