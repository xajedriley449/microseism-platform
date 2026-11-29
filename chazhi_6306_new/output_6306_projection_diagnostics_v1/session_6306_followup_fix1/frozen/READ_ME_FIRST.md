# 固定模型诊断完成

18 个原模型只前向计算及求导，没有执行优化器更新。先看 SUMMARY.json、time_paired.csv、event_spatial_paired.csv。
时间 AP 混合了日期排序和日内分配；event_nll 越低越好，event_top1 越高越好。
same_day_train_time 固定该模型每天的总强度，只把时段比例替换为训练目标日期的高能事件频率（每格加 0.5）。
space_day_six_time 和 six_day_space_time 分开检验总风险与时段比例；它们是边际分布反事实，不是重新训练的模型。
空间指标使用原物理面积预算、并列分数分摊。train_hotspot 是训练期位置频率基线，uniform_physical_area 是面积先验。
event_spatial_paired 列出全部测试事件及面积预算的 six-space 变化，负 coverage_delta 表示退化。
gradients.csv 分别汇总正样本日、负样本日、按训练实际正例比例混合后的梯度；负余弦只是局部冲突线索。
原训练在线损失不能直接和固定检查点损失作同口径比较。收敛由独立的内部重训曲线判断。
大表的 readable_parts 子目录提供小于 90 KB 的独立 CSV 分片。CSV 空白表示指标未定义。
训练和测试汇总分列；训练期先验不使用测试事件。每个种子仍是同一批事件，不按三个独立样本集解释。

- A：3/3 个种子的条件时间 NLL 优于同日强度的训练时段先验；平均差 -0.131211
- B：0/3 个种子的条件时间 NLL 优于同日强度的训练时段先验；平均差 0.016566