# 内部对照完成

只训练内部训练段，并在既定内部验证段评分，没有生成新的 A/B 测试预测。
base、space、six_weak、six、six_ramp 共五组；每期三个相同种子，默认每组45轮。
每个检查点同时评估完整训练和验证分割，避免把在线训练损失误当成最终模型损失。
SUMMARY.json 的候选/轮次按跨种子共同主损失均值选择，包含零时间权重；该最小值存在选择乐观偏差。
paired_against_zero_time_weight.csv 提供相同轮次、相同种子与 space 的比较；不能只看最终推荐的一行。
convergence.png 区分训练和验证曲线；损失不下降或两者分离需要结合各分量和稀少事件数判断。
每个 epochs/NNN/checkpoint.pth 保存模型、优化器和随机状态。中断后用完全相同参数和 -Output 续跑。