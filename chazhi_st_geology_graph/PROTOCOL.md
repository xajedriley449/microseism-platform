# 东滩 6306 地质结构与工程图对照

## 主分析

- 目标为北京时间预测日 D 的域内 C+D 事件，阈值为 10,000 J。用 D−9 至 D−1 的 A+B 目录事件构造共同历史先验。D 不参与当天输入；从具有完整九日回看窗口的 2020-02-23 开始拟合增量参数，训练止于 2021-12-31。用 2022 年选择超参数，2023-01-01 至 2024-01-18 保留作固定历史评价。
- 沿用 `rect5m_xyz_20261108_v1` 和连续事件坐标重新落格。排序用 XYZ 概率密度，以真实单元体积累计到 5% 和 10%，保留完整的最后一格。主指标是逐事件密度 NLL（自然对数，密度单位 m⁻³），同时报告事件命中与到入选体素并集的距离。用同一事件键做成对月份块重采样。
- A 组为冻结 A+B 历史 KDE，XY 带宽 40 m、Z 带宽 80 m，按格高斯积分。先复现 2022 和留后期原 KDE 逐事件评分，同时引用原冻结 T。
- B 组以 A 为先验，乘以静态特征的指数权重后重新归一。平面要素距离按 0–25、25–75、75–150、150 m 以上编码。3 煤锚点的相对 Z 按 −150、−50、−15、15、50、150 m 分箱，未知保持中性。训练按逐事件密度 NLL 拟合加性系数，2022 年从 L2 强度 0.01、0.1、1 和禁用修正中选择。距离输入仅使用审查后同一坐标系的明确类别，证据和近似规则随结果保留。
- C 组共享 B，只加工程图条件场。候选为 B 与图条件场的凸组合，验证期选择固定图权重 0、0.10、0.25 或 0.50。图条件场以相同历史输入为种子，无附着事件的目标日回退到 B。固定混合权重的直线距离对照保留节点、附着和回投，仅用直线节点距离替换图最短路径。
- 最终比较以验证选定模型为主。额外报告预先固定的 L2=0.1 和图权重 0.25 的历史敏感性，保留验证期选择关闭特征时的结果。若 Z 锚点可计算，补做仅平面要素的敏感性，并以训练 C+D 的 Z 中位数居中、用同样的分箱及估计规则做全局 Z 校正，对照在该校正上叠加地质特征的增量。

## 可用时间与结论边界

入模类别、同一米制坐标系证据、图件中的历史信息、可用时间和缺失编码在结果中逐项记录。若无法证明预测日前可用，使用该输入得到的评分归入历史回放。若现有资料无法形成可验证的工程图，图结果须明确归属代理及其构造，不据此推断实测拓扑效果。主项目在本研究前已多次查看留后期，因此留后期为历史评价，独立确认仍需新增资料。

## 复现

在专用目录 `E:/bye/code/chazhi_st_geology_graph` 执行以下 PowerShell 命令，复用已有 `env2`。图件和地质输入从同级资料只读提取，所有脚本的产物位于专用目录。

```powershell
$experimentPython = 'D:/ProgramData/miniconda3/envs/env2/python.exe'
& $experimentPython -B -X utf8 .\cad_audit.py
& $experimentPython -B -X utf8 .\strata_audit.py
& $experimentPython -B -X utf8 .\graph_smoke.py
& $experimentPython -B -X utf8 .\graph_audit.py
& $experimentPython -B -X utf8 .\run_experiment.py --baseline-only
& $experimentPython -B -X utf8 .\run_experiment.py
& $experimentPython -B -X utf8 .\run_experiment.py --config .\plan_graph_config.json
& $experimentPython -B -X utf8 .\strata_sensitivity.py
```

`experiment_config.json` 的 `coal_z_offset_m` 描述输入栅格所用零偏移假设。偏移敏感性由 `strata_sensitivity.py` 在栅格上实际施加，再按相同训练及验证规则拟合。把原目录 Z 和物理域固定，便可比较层位代理偏移的影响。
