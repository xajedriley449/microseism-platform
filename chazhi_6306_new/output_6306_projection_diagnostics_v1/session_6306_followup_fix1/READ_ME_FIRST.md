# 6306 后续诊断结果

先看 SUMMARY.json。frozen 是原18个模型的固定检查点诊断；inner_controls 是仅内部数据的训练对照。
diagnostic_results.zip 汇总全部诊断报告、图和 CSV 分片，不包含原始数据、模型检查点或预测数组。
frozen/conditional_time.png：模型与训练时间先验、均匀先验比较；低 NLL 更好。
frozen/spatial_regressions.png：全部测试事件 ~5% 面积预算下的覆盖变化。
inner_controls/convergence.png：固定检查点的训练/验证损失曲线。
readable_parts 中每片 CSV 小于 90 KB；阅读大文件时用这些分片。
运行记录 runtime.json 包含本次 PyTorch 显存峰值。显存结果不代表完整四维输入网络的成本。
A/B 只有少量事件且已查看多次；多种子稳定性不等于独立样本置信区间。