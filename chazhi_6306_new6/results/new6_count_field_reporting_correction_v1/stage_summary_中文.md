# 计数场报告纠偏总结

## 执行边界
本任务只读已存 CSV/NPZ，不加载模型；训练、优化、全部神经前向、重选和搜索均为 0。软件验收通过不等于监测完整、Z 基准或地质证据缺项已解决。

## 总量表现
评价集完整 Poisson NLL：H=0.708119，HM=0.693541，history9=0.788082，constant=0.922590；HM-H=-0.014578。固定月块 bootstrap 的 HM-H NLL 95% 区间为 [-0.022512, -0.006484]。HM 的 MAE/RMSE 为 0.446952/0.710882，H 为 0.483004/0.763583。

## 改善来源
HM-H 的零日/活动日全期 NLL 贡献分别为 -0.026227/+0.011649：净改善来自零日压低高估，而活动日 NLL 有 +0.011649 的代价。活动日绝对误差贡献 -0.009825，说明活动日 NLL 代价并非普遍的绝对误差恶化，而与 Poisson 对低估的非对称惩罚有关。history9 的均值几乎无偏（+0.000001），且 MAE/RMSE=0.387584/0.615951 优于 H/HM，但 NLL=0.788082 更差；这表明平方/绝对误差排序不能替代概率计数似然，尤其需要检查其低强度预测对活动事件的惩罚。

## 联合与空间案例
`joint_verified.csv` 使用本轮已存 mu、父 T 概率质量项和体素阶乘常数重算；基线总量 seed=NA 分别与三个 T seed 配对。固定同日同 T 时联合差与总量差最大误差见 `numeric_checks.json`。四个活动案例的 T 5% 事件覆盖分别为 0/1、0/1、3/3、0/2；总量误差和空间定位误差必须分开解释。HM×T仍为探索性，不声明新冠军。

## 交付索引
主表：`count_summary.csv`；贡献：`zero_active_decomposition.csv`；月块 CI：`monthly_bootstrap.csv`；可靠性：`calibration_bins.csv`；联合核验：`joint_verified.csv`；案例：`case_metrics.csv`；图件：`figures/` 和 `figure_manifest.csv`。
