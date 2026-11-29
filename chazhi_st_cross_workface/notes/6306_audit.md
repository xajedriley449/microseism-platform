# 东滩 6306 的 C+D 管线与旧权重迁移审计

## 目录、坐标和分母

- 规范输入为 `chazhi_6306_new6/data/source/events_local.csv`。使用 `timestamp` 的北京时间自然日、`event_id` 与 `source_row` 勾稽、`energy_j` 分能级。边界 1,000、10,000、100,000 J，对应 A/B/C/D，C+D 为 ≥10,000 J。当前源目录按完整 XYZ 矩形域限定事件，ABCD 分别为 6,553、6,088、637、54。
- 网格由同级 `config/domain.json` 给出。X `[−50,1470]` m，Y `[0,535]` m，Z `[−659.61,−288.68]` m，平面 5 m 网格，Z 最后一格不足 5 m。源 CSV 仍带旧粗网格 `ix/iy/iz/voxel_id`。空间输入与目标均从连续坐标重分箱。已有审核覆盖 175 个冻结事件键，旧索引与 5 m 重算索引全部不符，见 [空间索引对齐报告](E:/bye/code/chazhi_6306_new6/results/new6_spatial_index_alignment_check_v1/root_cause.md)。
- 6306 原目录覆盖 2020-02-14 至 2024-01-18。原时间头剔除最早 9 天后有 678 训练日、365 验证日、383 评价日，C+D 次数分别为 515、36、139。原空间条件场分母为 164、29、107 个 C+D 阳性日，事件分母分别为 515、36、139。计数全日目录零保留，监测完整性仍待核。时间头与空间事件概率的分母不能互换。
- 6306 本地坐标为既有刚性变换。CAD 控制点、X 轴正向与绝对 Z 基准仍待现场核实。1208 用其独立本地米制格和旧研究的冻结日期，平面经验迁移不依赖两矿共同 Z 基准。全 3D 场还涉及实际 Z、各自的岩性表和垂向实体，不能由纯 XY 结果推断。

## 原时间 H/HM 的兼容性

- 可用冻结权重位于 `chazhi_6306_new6/results/new6_count_field_integration_v1/checkpoints/{H,HM}_seed{42,43,44}_best.pt`。PyTorch 头为 `134 → 32 → 1`，SiLU 和 softplus，输出自然日 C+D 泊松强度。源标准化在 `chazhi_6306_new4/results/multiview_count_head_v1/input_features.npz`，原标准化算法在 `chazhi_6306_new4/scripts/run_multiview_count_head.py` 的 `h_features`。
- 固定槽 96–113 为近 9 日 A+B/C+D 逐日 `log1p`，按 D−1 到 D−9 倒序交错。114–123 为目标日采动工况，包括当日位置相对格点的均值/掩码、进尺/有效性及生产意见/有效性。124–133 为 D−8 至 D−2 已滞后采动槽。HM 使用额外槽 0，为过去 C+D 总量的因果连续指数记忆，时间尺度 60 日，使用目标日更新前状态的 `log1p` 和源训练期标准化。纯标量递推对原 HM 展平的最大绝对误差约 `1.78e−15`，源训练均值和标准差分别 0.427823 和 0.473709。
- 1208 冻结空间协议以目标日北京时间 00:00 发行，采动最迟 D−2。当前未见可还原并证明目标时点可获得的十个目标日接口。把 6306 评价日的这十个槽替换成源训练均值后，六模型的平均 `|Δμ|` 为 0.195–0.260，383 日中有 282–336 日的 `|Δμ|` 超过 0.05。最小对应权重列 L2 范数 0.467。另有 64 个 1208 目录日 C+D 未知，长记忆与日历中缺失状态还需独立约定。因而目前 H/HM 只核验原权重与源域敏感性。
- 复现 [源诊断](E:/bye/code/chazhi_st_cross_workface/existing_6306_count/audit_count_heads.py)，查看 [诊断结果](E:/bye/code/chazhi_st_cross_workface/existing_6306_count/source_sensitivity.csv) 和 [来源哈希](E:/bye/code/chazhi_st_cross_workface/existing_6306_count/audit.json)。原 1426 日六权重回放的最大误差为 `3.58e−7`。诊断使用源评价日 383 日/139 事件，无目标面 H/HM 前向。

## 原空间模型与空间先验

- `chazhi_6306_new6/imported_results/triview_joint_field_v1/checkpoints` 存三视图权重。`Sxy` 仍是由 XY、20 通道目标日采动工况和 170 号孔层位静态代理解码的三维场。XY 单视图的意思是启用哪个平面输入，和是否依赖采动、垂向代理是两件事。`T` 同时启用 XY/XZ/YZ。Z 绝对基准、各矿静态岩性槽的语义、目标日采动实际可用性均需确认后才有完整冻权重接口。
- 历史项目另有真正纯目录的 `N`。`chazhi_6306_new4/results/xy_clean_legacy_protocol_v1` 的三个 `N_seed*_best.pt` 是原 6306 训练后选择的权重。`XYModel(False)` 使用 9 帧直接投影 A+B/C+D 次数，按 D−9 到 D−1 顺序，源 `xy_plan_conditioned_v1/protocol.json` 归档每通道均值和标准差。全卷积支持旧 107×304 和 1208 的 149×693 目标格。可运行的冻结迁移在 [空间迁移实验](E:/bye/code/chazhi_st_cross_workface/existing_6306_xy/README.md)。
- 6306 短窗 KDE 历史选择由 36 个验证 C+D 事件的 XYZ 密度 NLL 决定，A+B 原选 `σXY=40 m，σZ=80 m`。按目标与历史事件日前两天日报的累计进尺之差做 X 平移，在 139 事件评价中，九日前窗版本相对固定坐标的 XYZ NLL 差为 +0.0254。长期训练期 C+D 先验有 513/516 个有效 D−2 锚点，工作面相对长期先验相比固定长期先验改善 −2.3051，但比短窗固定 A+B 的 NLL 高 0.1577。这些是 6306 的既有三维结果，D−2 报表可用性仍是回测假设。来源为 [短窗平移研究](E:/bye/code/chazhi_6306_new6/results/new6_face_relative_kde_v1/阶段小结.md) 和 [长期先验研究](E:/bye/code/chazhi_6306_new6/results/new6_long_term_kde_priors_v1/阶段小结.md)。

## 运行

从 `E:/bye/code/chazhi_st_cross_workface` 执行，读取兄弟目录时保持只读。

```powershell
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_count\audit_count_heads.py
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_xy\run_frozen_xy.py
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_xy\run_local_n.py
& D:/ProgramData/miniconda3/envs/env2/python.exe -B .\existing_6306_xy\run_temperature_calibration.py
```
