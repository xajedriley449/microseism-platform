# new6 既有空间证据综合

状态：`completed_and_stopped`。本任务仅重算既有 CSV，training=0、optimizer_steps=0、neural_forwards=0、checkpoint_selection=0、hyperparameter_search=0。

## 核心结果

- TL−TR，评价 CD、XYZ、三 seed 算术均值：密度 NLL **-0.057817907**，5% 覆盖 **+0.002398082**，全事件 5% 距离 **+0.075197452 m**。按方向仅 NLL 与覆盖偏向 TL，距离为正表示变差。
- 2000 次月配对 bootstrap（固定 seed 20261116，seed 不作为独立样本）：NLL 95% 区间 **[-0.146488531, +0.048285379]**，跨 0；因此不能声称稳定显著改进。
- TL−T0，评价 CD、XYZ：**-0.035679336 / -0.004796163 / +0.034857179 m**（依次为 NLL/覆盖/距离）。
- 但评价 D 事件 XYZ NLL 的 TL−T0 三 seed 为 **+0.194662090 / +0.164790159 / +0.130902465**，全部退化；TL−T0 的 YZ 5% 距离为 **+0.629487682 m**，同样变差。
- T 仍保留为原主方案，TL 仅为补充对照；未按评价结果重选权重或新冠军。评价集已被反复查看，全部结论属于探索性证据。

## 口径

验证与评价、C/D/CD、XYZ/XY/XZ/YZ 均分开保存于 `spatial_summary.csv`；验证 CD=36（D=6），评价 CD=139（D=10）的断言只用于共同口径结果。共同 XYZ 场投影与独立单视图输出严格分组；不同维度 NLL 不作绝对比较，5% 体积不等同于 5% 面积。固定 10% 指标在源具备时保留，缺失写为 `not_available`。

## 长期历史总量证据

new4 的 `multiview_count_head_v1`、`height_memory_count_v1`、`multiview_count_synthesis_v1` 仅登记为已完成历史证据；new6 的 count_module 仍为 `planned_not_implemented`。这表示“尚未迁移实现”，不表示“从未做过实验”。本轮没有实现、训练或前向总量模块。

## 持续限制

Z 绝对基准、监测完整性、目标日实绩采动代理、未知地质仍 pending。L06–L20+unknown 只是 170 号孔层序静态代理，不是真实三维岩性。
