# 6306 分级预测与辅助特征融合 v1

本模块延续现有 `risk_6306_levels`，不修改旧源码、原始CSV、旧输入或实验结果。
目标：过去10个自然日（实际从基础配置读取），预测下一天每个格网的最大单次事件能量等级。
输出为尚未校准的事件发生概率，不是冲击地压事故概率，不是已标定的工程预警系统。

## 安装与第一阶段

将整个 `risk_6306_fusion` 文件夹放入6306项目根目录，与 `risk_6306_levels` 同级。
以下所有命令均在项目根目录运行。建议先保存当前版本并建立 `research/6306-fusion` 分支；本包不自动提交或推送。
建议使用已有PyTorch环境，避免无必要地替换GPU版PyTorch。Python >=3.10。

```powershell
python -m pip install -r risk_6306_fusion/requirements.txt
python -m risk_6306_fusion.test_core
python -m risk_6306_fusion.audit_raw
python -m risk_6306_fusion.prepare
python -m risk_6306_fusion.run baseline --output output_6306_fusion/baseline_development
```

也可运行 `./risk_6306_fusion/run_first_stage.ps1`，仅执行自检、原始字段审计、准备数据和基线，不执行训练。
每个输出目录必须为空；重复运行请换新路径，不删除旧结果。
`audit_raw`在本地读取完整6306 CSV，输出列名和“面前/面后”文本候选，不自动将候选当作可靠特征。

**先看 `input_6306_fusion/level_audit.csv` 再决定是否采用四级。**
它同时统计全目录、有效样本、train/val/test的事件数、发生天数和格网日数。
exclusive事件数是按每次事件能量划档；exclusive格网日数是按当天该格网最大单次事件能量划档，两者含义不同。
全目录事件数包含越界事件；格网日统计只含网格内事件。有效样本沿用原清单已排除越界日的口径。

## 分级与数据来源

| 类别 | 最大单次事件能量 |
|---|---|
| L0 背景级 | 小于10000 J，或目录无事件（监测状态限制见下） |
| L1 | 大于等于10000、小于50000 J |
| L2 | 大于等于50000、小于100000 J |
| L3 | 大于等于100000 J |

默认三个累积输出为 q1=P(Emax>=1e4)、q2=P(Emax>=5e4)、q3=P(Emax>=1e5)。
网络使用条件概率累乘，保证q1>=q2>=q3；互斥概率为(1-q1,q1-q2,q2-q3,q3)。
使用稳定logit和等权未加权边际BCE，不做重采样。支持 `--task high` 作为同框架高能单任务对照。
如果中间档过少，可用 `prepare --scheme three --output input_6306_fusion_three`，得到1e4/1e5两阈值、三个互斥等级；不自动根据测试成绩选择方案。

默认来源：`input_6306_levels` 的原三通道输入、格网、样本日期；从 `input_6306_daily_xy/events_selected.csv` 重建标签。
逐一核对来源哈希，重建后的1e4及1e5事件计数必须逐格逐日与旧数据一致。
保留基础配置实际格网（本次审阅为13×19、约100m），不改成64×64图片格网。
阈值作用于原始单次事件能量，不作用于平滑后的能量密度。
源数据、基础数据变动时拒绝继续；须重新审计基础数据。无需读取PNG，不把旧模型权重直接当成新模型。

监测状态继承基础数据。当前基础口径为exploratory，unknown空目录日并不证明监测正常。
本模块不擅自将unknown改成normal；需要严格监测口径时先补充状态资料并重建基础数据。
L0不能在论文中解释为“无危险”。四级仅为候选研究表征，需经样本审计与导师确认。

## 先完成基础分级模型

```powershell
python -m risk_6306_fusion.run train --features base --task ordinal --seed 42 --figures --output output_6306_fusion/base_ordinal_dev_seed42
python -m risk_6306_fusion.run train --features base --task high --seed 42 --output output_6306_fusion/base_high_dev_seed42
```

默认development使用原train训练、原val评价，固定15轮，保存最后一轮，不按评价分数选轮次。
这两组构成新框架内部的对照。新脚本包含梯度裁剪等实现细节，不能将旧实验与新实验直接声称为只改变输出头的严格消融。
`--period A`与`--period B`分别采用2023-01-01与2023-07-01为推进训练截止；B评估延伸至实际目录末尾。
只有方案固定后再执行A/B；这些历史资料已经查看，统一称历史回测。
不自动跑所有特征、种子和期间的组合，不保证网络超过历史能量基线。

## 可选辅助特征

默认无辅助资料也能运行基础模型。模板只有表头或未确认声明，没有虚构现场数据。
按实际资料复制并填好 `templates/` 内相关文件；未使用的模板不传入命令。

| 文件/开关 | 内容 | 生成通道 |
|---|---|---|
| event_features.csv / --event-features | 唯一event_id,dist_to_face_m；面前正、面后负 | 面前、面后、面上、距离未知四类历史事件密度 |
| face_positions.csv / --face-positions | date,x1,y1,x2,y2；每天已知的工作面线段 | 格网到线段距离、位置已知掩码 |
| faults.csv / --faults | fault_id,vertex_order,x,y；按顺序的断层折线顶点 | 格网到最近断层线段的平面距离 |

event_id必须来自清洗事件表，通过原 `source_event_map.csv`核对原始记录；禁止按行号直接拼接。
工作面事件特征是历史相对位置密度，不是格网距离，不能混用名称。
工作面几何仅使用对应历史日的已知位置；缺日为距离0+known=0，不前后插值，也不解释成确实贴近工作面。
断层为在数据开始前已知的固定几何。使用原始X,Y米制坐标，不能混入7303旋转坐标或像素坐标。
XY平面距离不是到三维断层面的距离。埋深、厚度、岩性第一版不虚构接口数据或自动推导，待可靠资料到位再增加。

任何辅助输入都必须同时提供 `--aux-metadata`。填写：

1. `base_config_sha256`：用PowerShell `(Get-FileHash input_6306_levels/config.json -Algorithm SHA256).Hash.ToLower()`取得。
2. 确认坐标后设置 `coordinate_system` 为 `same_xy_as_base_in_meters`。
3. 仅对本次使用的资料填写来源，并确认 `available_by_history_day_end=true`；这是人工溯源声明，代码不能替代现场资料核实。
4. 使用断层时填写 `known_before`（YYYY-MM-DD），不得晚于基础目录首日；晚获得的断层不作为全时期静态先验。

示例：

```powershell
python -m risk_6306_fusion.prepare --event-features data/6306_event_features.csv --aux-metadata data/6306_aux_metadata.json --output input_6306_fusion_face_events
python -m risk_6306_fusion.run train --data input_6306_fusion_face_events --features base --task ordinal --output output_6306_fusion/paired_base_dev
python -m risk_6306_fusion.run train --data input_6306_fusion_face_events --features face-events --task ordinal --output output_6306_fusion/face_events_dev
```

`--features`可选base、face-events、face-grid、fault、face-fault、all；请求缺失特征时直接报错。
同一数据集切换特征可以保持目标、日期及格网一致。每通道缩放只由实际训练输入历史拟合，保留距离符号的通道使用signed_log1p，不能统一套用非负log1p。
目前实际提供的辅助密度和无符号几何距离使用log1p，known掩码使用identity；signed_log1p为后续有符号通道提供已测试支持。

## 评价、图与复核

每个累积阈值报告AP、Brier、log loss、5/10/20%面积覆盖、1%至100%面积覆盖曲线、逐日命中及可靠性分箱。
基线包括训练期空间发生率、历史累积占据、历史频次、历史总能量。非概率基线不计算Brier或log loss。
并列分数采用期望覆盖权重，命中数可为小数，不是实际确切报警次数；面积预算使用floor(格数×预算)。
四级输出另存互斥概率、argmax等级、混淆矩阵、各类precision/recall/F1和支持数，缺失类别用null。
图中概率固定0至1色标，不做逐日重拉伸、CDF映射或人为画红色；argmax全背景也如实展示。
叠加点是观测阳性格网中心，不是假装准确的原始震源坐标。选图按时间顺序，非挑最好案例。

```powershell
python -m risk_6306_fusion.run evaluate --checkpoint output_6306_fusion/base_ordinal_dev_seed42/last_model.pth --output output_6306_fusion/reload_base
python -m risk_6306_fusion.run forecast --checkpoint output_6306_fusion/base_ordinal_dev_seed42/last_model.pth --date 2023-06-01 --figures --output output_6306_fusion/forecast_20230601
python -m risk_6306_fusion.compare output_6306_fusion/paired_base_dev/evaluation/predictions.npz output_6306_fusion/face_events_dev/evaluation/predictions.npz --output output_6306_fusion/comparison
```

evaluate/forecast必须使用训练时完全相同的数据目录（必要时传--data）和代码哈希；拒绝静默重配。
forecast仅支持已准备日历内、样本可用且晚于训练目标的日期，预测只使用此前历史，不导出未来真值。
它是历史日期预测接口，仍读取并验证完整准备数据；不是新日数据在线追加/实时系统。
compare核对评价日期、网格、最高阈值、标签及事件计数后，比较最高能级指标。不能把多种子当新增独立观测。

## 文件说明与验证边界

`prepare.py`标签与审计；`features.py`辅助特征；`model.py`有序ConvLSTM；`run.py`训练与重载；
`evaluate.py`评价绘图；`audit_raw.py`原始字段审计；`compare.py`同口径比较；`core.py`校验与缩放；`test_core.py`合成自检。
自检包含能量阈值边界、同格多事件、上边界落格、训练期缩放、缺失掩码、ID误配拒绝、概率单调及反传、训练重载与预测闭环。
合成数据仅在临时目录中用于测试，不随包提供成现场资料，不代表真实6306性能。
真实6306准备、辅助资料审计、GPU兼容性与正式训练仍需在项目机器上执行；详见VALIDATION.md。
