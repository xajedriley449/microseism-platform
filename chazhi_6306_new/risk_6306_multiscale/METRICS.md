# 指标与结果字段

## 预测对象

`rate[t,z,y,x]` 是一个时空格的预期事件数量。聚合时求和。采用泊松工作假设时，至少发生一个事件的概率为 `1-exp(-sum(rate))`；此假设需与实际校准结果区分，均值一致不自动证明分布假设正确。

## 主表 metrics.csv

每行固定 `period, seed, model, method, scale`。`days/events` 为该时期评价天数/事件数，含无事件日期；不同模型、种子、尺度重复使用相同事件。

| 字段 | 定义与方向 |
|---|---|
| poisson_nll_per_day | 整个时空网格的平均日泊松负对数似然，包含零事件格与 log(n!)；越小越好，只在同尺度比较 |
| joint_conditional_nll | 将每一天预测强度归一化后，真实事件在 TXYZ 联合分布上的平均负对数概率 |
| xyz_conditional_nll | 同一天事件的三维空间定位 NLL |
| time_conditional_nll | 同一天事件在日内时段上的定位 NLL |
| time_given_xyz_conditional_nll | joint NLL 减 xyz NLL；评价给定真实空间格后，时间分配的条件对数得分，不是新的部署输入 |
| xyz_given_time_conditional_nll | joint NLL 减 time NLL |
| joint_information_gain_bits | `(训练期静态先验的同尺度 joint NLL - 模型 joint NLL)/ln(2)`；正值表示优于该基线 |
| time_information_gain_bits | 与训练期时间先验相比的时间信息增益；24 小时尺度恒为零 |
| poisson_nll_gain_per_day | 静态先验 NLL 减模型 NLL；正值表示平均日计数分布得分改善 |
| day_ap | 将整天是否有高能事件作为标签的 AP，仅描述日期排序，不衡量日内时间 |
| day_brier | 全天至少一事件概率的 Brier 分数，越小越好 |
| predicted_events | 评价期预测事件数总和；可与真实 events 对照 |
| time_top1_recall | 最高概率时段的事件命中比例；并列时段使用均分的期望命中率 |
| txyz_coverage_0.05 等 | 在每一天固定体积×时间预算下按强度密度排序的事件覆盖率 |
| xyz_coverage_0.05 等 | 固定三维体积预算下的事件覆盖率 |
| xy_coverage_0.05 等 | 固定二维有效面积预算下的事件覆盖率 |

空间/时空预算固定为 1%、2.5%、5%、10%、20%。排序用 `预期计数/物理测度`。预算边界允许部分格、同分格均分，因此结果是随机化选择的期望覆盖。各尺度分别排序；不把粗格命中率上升直接解释为精度改善。

无高能事件的评价集：条件定位 NLL、AP/覆盖率等需要事件分母的值为缺失，不补成 0；全日期泊松 NLL 和 Brier 仍保留。

## 方法字段

- `learned`：该模型的原始四维预测。
- `fixed_time`：保留模型的 XYZ 分布和总量，用训练期时间分布代替日内时间分配。
- `independent_time`：保留模型自己的 T 与 XYZ 两个边缘，用乘积替代联合分布，诊断时空依赖。
- `reference / train_static`：仅训练期计数拟合的静态联合先验；总计一个按物理时空测度分布的平滑伪事件。
- `reference / recent10`：预测日前十天的真实已观测事件，加一个训练期均值日的平滑项；不读目标日或未来数据。

所有参考场先在基础尺度构建，再使用与模型完全相同的聚合操作。

## 配对和统计

`paired_deltas.csv` 为同一时期、种子、尺度的 `multiscale - fine`。NLL 负值为改善，覆盖率/信息增益正值为改善。

`paired_block_intervals.csv` 先在同一日期平均各随机种子的损失差，再对各时期分别使用 7/14/28 天日历块进行 2000 次重采样。定位指标以事件数加权；没有事件的抽样无法定义定位指标，会记录 `zero_event_resamples`。泊松 NLL 则以天数为分母。区间只描述这一数据上的不确定性，不把多尺度、多指标探索包装为预注册的显著性检验。

`metrics_mean_sd.csv` 的标准差仅为种子间变动。`unique_events.csv` 去重后的 event_id 数才是该阶段独立目录事件数。

## 损失与结构检查

训练使用半泊松偏差，评价使用完整泊松 NLL。训练损失不包含与模型参数无关的 log(n!)，不会影响同标签下的优化。

`coherence.csv` 验证聚合前后总量以及先合并时间/先合并空间的一致性。这是代数结构检查，不是泛化表现。两个训练组都满足这种结构。

## 文献脉络（方法设计参考）

- Rangapuram et al. (2023), Coherent Probabilistic Forecasting of Temporal Hierarchies. https://proceedings.mlr.press/v206/rangapuram23a.html
- Kolaczyk & Nowak (2004), Multiscale likelihood analysis and complexity penalized estimation. https://doi.org/10.1214/009053604000000076
- Girolimetto et al. (2024), Cross-temporal probabilistic forecast reconciliation. https://doi.org/10.1016/j.ijforecast.2023.10.003

本包是针对现有 6306 项目的固定多尺度计数监督适配，不是对上述论文网络和算法的逐项复现，也不宣称首次提出通用层级预测。
