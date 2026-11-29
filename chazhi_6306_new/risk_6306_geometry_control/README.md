# 6306 固定几何对照（v1）

解压到 E:\bye\code\chazhi_6306_new，使本目录与 risk_6306_mining、risk_6306_levels 并列。只增加本目录，不覆盖原代码、数据、模型。

在现有 env2 / CUDA 环境及项目根目录运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\risk_6306_geometry_control\run_control.ps1
```

默认读取上一轮 output_6306_mining_v1/session_20261031_224956_978069，新增输出在 output_6306_geometry_control_v1/session_时间戳。不安装或更换依赖，不自动降级CPU。

流程：核对数据/代码/日报身份和旧模型文件哈希 → 从旧预测重算指标 → 输出旧结果逐事件网格诊断 → 训练A/B×42/43/44共6个固定几何模型 → 四组同口径比较。

可只做现有结果的二进制校验与诊断，不新增训练：

```powershell
powershell -ExecutionPolicy Bypass -File .\risk_6306_geometry_control\run_control.ps1 -Action audit
```

固定组使用切眼 u=0、v∈[0,250] 线段的距离和前后位置。动态组使用日报累计进尺。生产信息、缺失掩码、D−2日报限制均一致，两组都是10通道且参数量完全相同。切眼固定位置事先确定，不根据本轮结果选择。

空间AP是所有评估日×网格合并排序；原面积覆盖指标保持不变。主要对照为 face−fixed 的3个种子配对差异，同时保留全部四组结果。没有为了让结果更好而新增参数搜索。A/B已经被查看，本轮仍为探索性补充。

这只能检验一个静态空间编码对照，不能证明采动因果机制。固定组依然有日报推进量等时间信息。即使对照无收益，也保留结果。完成这次检查后再进入Z信息和多视图模块，不对A/B反复调参。

关键输出：

- metrics.csv、metrics_mean_sd.csv、control_comparisons.csv：全结果、随机种子波动、配对差异。
- event_cell_ranks.csv：每个正例网格在当天及全时空的排名、并列范围、对应日报距离。重数在event_count中；不是原始事件ID表。
- daily_ranks.csv：全部日期的最大网格分数及排名，不选择日期报警阈值。
- parameter_counts.csv：核验固定组与动态组参数量完全一致。
- prior_verification.json：复用结果的哈希与指标重算审计。
- REPORT.md、ap_comparison.png：解释和可视化。
- completed.json：全部6次训练、校验和后处理完成的标志。

断点策略：全部完成的子目录可以校验后复用；中断留下的未完成子目录不会直接续训，保留其证据并改用新输出目录。用 -Output 指定已有完整输出时会重新核验并复用，不重复训练。代码/数据变化会拒绝复用。

prior_review 是从真实上一轮读取的汇总和训练日志核查，不是新对照结果。VALIDATION.json 中的训练是合成数据验证，不能当真实实验结果。
