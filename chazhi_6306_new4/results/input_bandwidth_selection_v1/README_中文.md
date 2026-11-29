# 原始计数监督带宽选择结论

## 最终冻结

- 神经输入：**80m高斯计数输入**（`input_mode=gaussian_count`, `sigma_input_xy_m=80`）。
- KDE：**XY 80m，Z 10m**。
- 选择仅使用2022验证期；未进行2023–2024后期历史评价。

## 输入三种子C+D复核

|候选|XYZ NLL/事件|每日MAE|5%覆盖|10%覆盖|20m球并集质量|
|---|---:|---:|---:|---:|---:|
|40m|13.4221334833|0.2160694054|0.4537037037|0.5555555556|0.001812865404|
|80m|13.2962548382|0.2184058791|0.5092592593|0.5555555556|0.001868069742|

40m在三种子均值复核中未通过：**xyz_nll,coverage_5pct,ball20**。因此本轮未找到满足全部预设容差的小输入带宽替代，保留80m参考；这不表示80m是普适最优。

KDE 0–40m均未同时通过空间规则。失败项为：kde_0m:xyz_nll,coverage_5pct,coverage_10pct,ball20；kde_5m:xyz_nll,coverage_5pct,coverage_10pct,ball20；kde_10m:xyz_nll,coverage_5pct,coverage_10pct,ball20；kde_20m:xyz_nll,coverage_5pct,coverage_10pct；kde_40m:xyz_nll,coverage_5pct,coverage_10pct。因此KDE同样保留XY 80m，垂向固定10m。

## 范围与图件

比较表见 `input_seed_summary.csv`、`input_selection_checks.csv`、`kde_metrics_by_level.csv`、`kde_selection_checks.csv`。五类固定案例图为本目录下 `validation_*.png`，仅展示已有C+D XY投影，采用候选间统一线性色标、原始真实点且未额外平滑。`Z网格边界附近`与`z_bin_mass_l1`仅是Z网格诊断，不是岩层验证。峰F1和假峰数完整保留在表中；相对容差与云图均不能证明逐点清晰预测。Z绝对基准、监测完整性和未知地质仍为pending。

本次仅缓存收尾：新增训练0、优化器步数0、模型forward 0、KDE场生成0；累计新增二维训练7次，复用16组完整评价缓存。
