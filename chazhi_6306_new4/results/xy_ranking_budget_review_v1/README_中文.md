# 纯XY排序监督收尾：距离口径纠正与预算交叉只读复核

本任务仅解析冻结CSV：训练、optimizer、backward、模型实例化和神经前向均为0。

## 口径纠正

原 `distance_mean_m` 与 `distance_p90_m` 都基于全事件距离（命中距离为0），并非仅漏点。正确的各自漏点、共同漏点固定集合以及全事件分解见 `corrected_distance_summary.csv` 与 `distance_contributions.csv`。

evaluation 5%共同漏点固定集合平均距离PR-P：seed42 -1.665m, seed43 -3.215m, seed44 -3.573m。
全事件均距变化：seed42 -0.492m, seed43 -0.801m, seed44 -1.079m。

## 预算交叉

5%命中均退步；10%命中P→PR：seed42 122→123, seed43 121→125, seed44 122→124。完整0–20%事件加权曲线与正/零/负连续区间见CSV和静态图；区间平均差仅为事后描述，不用于选择新预算。

## 结论

共同漏点确实变近，但5%覆盖和NLL退步；不同预算存在交叉，不能宣称全范围胜出或退步。原P继续作为现有主模型，不启动TopK/OT或任何新实验。