# 6306最后一轮补充：输入融合、空间图和论文证据

继续当前项目，主体为已有risk_6306_levels。四级risk_6306_fusion保留为探索记录。
不修改原模型、训练、数据准备、指标函数和已有结果，保持原checkpoint代码哈希可复用。

## 一次运行

在项目根目录、已有env2环境执行：

```powershell
.\risk_6306_levels\run_finish_6306.ps1
```

默认依次执行：原核心测试 → 新测试 → 真实数据完整性审计 → 核验并复用A/B两期all输入seed42 →
训练A-count、A-energy、B-count、B-energy四组 → 逐文件核验 → 汇总CSV、PNG、PDF和REPORT.md。
固定原实现、15轮、隐藏通道16、batch16、lr0.001、weight_decay0.0001、过去10天预测下一天、目标E>=1e5 J。
不会重训all模型，不扫描阈值，不自动运行四级、辅助特征或三种子。

若PowerShell脚本被系统策略拦住，不修改系统策略，可直接用等价Python命令：

```powershell
python risk_6306_levels/test_core.py
python risk_6306_levels/test_finish_6306.py
python risk_6306_levels/finish_6306.py run
```

仅做真实数据审计，不训练：

```powershell
python risk_6306_levels/finish_6306.py audit
```

已完成训练，只重新生成一份报告：

```powershell
python risk_6306_levels/finish_6306.py report
```

使用原Python/CUDA环境，不重新安装或替换PyTorch。
`--device cuda`可以要求GPU，设备不可用时原训练脚本会报错；默认auto沿用GPU优先行为。
如确实需要跨种子证据，可显式运行：

```powershell
python risk_6306_levels/finish_6306.py run --three-seeds
```

它复用已经完成且核验通过的seed42，并补seed43/44共8次；累计新增上限12次。
默认四次结果属于seed42探索性输入消融，不能据此声称跨种子稳定。

## 输出位置与恢复

统一位于output_6306_levels/finish_input_ablation_v1/：

- protocol.json：冻结原数据、核心代码、补充脚本、设置与允许的实验范围。
- audit.json：源目录、逐日输入和标签重建、时间边界、监测状态和A/B事件数。
- references_42.json：复用的all模型完整文件哈希。
- train_A_high_count_seed42等：四次补充训练，保留原训练脚本的所有输出。
- report_seed42_时间戳/REPORT.md：补充结果入口。

可重复运行同一命令：完整且来源一致的训练跳过，报告另建时间戳目录。
遇到只有半次训练的目录会停止，不删除或覆盖它；检查错误后使用
`--session output_6306_levels/finish_input_ablation_v2`新目录重跑。
若数据/核心代码变动，不能继续混用已有all模型；脚本会拒绝。先查明变动原因，不关闭哈希检查。
部分训练的重跑不支持优化器续训，避免改变固定15轮比较含义。

## 报告包含什么

- metrics.csv：A、B分期AP/Brier/log loss，5/10/20%覆盖；A+B合并事件数与命中数。
- daily_metrics.csv：保留全部有效日，包括无高能事件日。
- coverage_curves.csv及coverage.png/.pdf：0至全部网格的完整面积覆盖曲线。
- paired_differences.csv：all相对count、energy、近期能量的配对分块差异；主块14日，7/28日敏感性。
- average_precision.png/.pdf：分期AP；每个点是一个种子，A/B不混算AP。
- case_index.csv、cases/：全部有效高能日期，以及每期首/中/末无高能日期，统一seed42。
- case_grid_values.csv：绘图背后的原始分数、排名和面积分配权重；不更改预测数组。
- case_observed_events.csv：对应原始事件ID、真实X/Y和能量，用于复查图中的星号。
- provenance.json、completed.json：来源、完成状态；没有completed不算完整报告。

每幅案例含6个面板：近期频次排名、近期能量排名、融合模型排名；仅频次概率、仅能量概率、融合概率。
排名图固定0—1，常数图所有格同为0.5，不凭空制造热点；它不表示跨日危险程度。
概率图固定对数色标1e-7—1，零仅在显示中映射到下限；原值完整保留，不重新标定概率。
星号是真实事件坐标，青色边框是10%面积选择；分数并列的分配用点线标注。
保留原100m左右网格，不用平滑伪造更高定位精度。全部真实图在本机实际数据运行后生成。

## 审计与复用依据

读取input_6306_levels及input_6306_daily_xy。重新从清洗事件逐日构造输入和硬标签，验证：
唯一事件ID、目标能量阈值、网格上边界、每个日历日、输入日期严格早于目标日、监测缺测排除、
逐日高斯表示与原数组相等、目标格只含当日事件、已有模型训练日期/尺度/设置/实现与当前一致。
不反向修改原6306_all.csv，不把unknown日伪装成正常监测，不增加任何虚构地质辅助资料。
这能核对目录处理，不能替代对原始仪器数据、能量单位、人工震源或监测停机记录的现场核实。

## 论文怎么收口

研究目标：利用历史微震空间分布和能量信息，预测未来一天高能事件的潜在发生区域。
保留7303的核平滑、图像序列、多通道和ConvLSTM方法来源；正式预测以6306因果数据流程为准。
核平滑解释为统计聚集表示，历史加权解释为信息记忆，不直接称应力场、物理能量扩散或信息无损。

当前三个输入是频次与低/高能量密度。all/count/energy才检验输入融合；single/dual检验输出联合学习。
输入通道数不同会略改变参数量，不能声称严格等参数消融。双阈值旧结果继续保留作对照，不要求重训。
主要预算沿用10%，5%和20%是补充；A/B、所有种子和失败案例均报告，不能按较好结果改主指标。
若收益随期间改变或区间包含0，结论写“未显示稳定增益”，可以解释适用条件，不继续无限加模块。
高能标签不是冲击地压事故标签。是否称矿震须与矿方口径一致。
每日面积排名只证明空间筛选，不证明哪天要报警，不能将事件覆盖率称为预测准确率。
固定矩形尚不是核验的工作面边界。现场优先补：单位/事件类别、监测状态、工作面边界与坐标资料。

## 验证状态

见安装包VALIDATION.md。新测试使用临时合成数据，图和分数不能作为真实论文结果。
本机运行完成后以真实报告和completed.json为准；安装包测试通过不代表6306预测效果已提升。
