# 6306 日次数与 D 级分层对照

本目录对应《基于多视图融合的高能矿震时空概率预测研究》全文排版终校稿第 4.4.2 和 4.4.3 节。各方法沿用 6306 固定三维域和 D−2 的统一起报截点。C+D 目标阈值为 10 kJ，D 级阈值为 100 kJ。模型选型使用 2022 年验证资料，评分采用主评价 383 日和顺延 93 日。

| 对照 | 代码 | 聚合表 |
| --- | --- | --- |
| Chronos-2/3 日次数与固定区域概率 | [数值回放](temporal/run_forecasts.py)、[评估方案](temporal/protocol.md) | [日次数](temporal/已核验结果/count_summary.csv)、[固定区域](temporal/已核验结果/regional_summary.csv) |
| 窗口、原生分布及生产状态文本 | [敏感性](temporal/run_sensitivity.py)、[原生分布](temporal/check_native_distribution.py)、[文本配对](temporal/run_text_conditioning.py)、[日期独立性检查](temporal/verify_no_cross_date_context.py) | [窗口](temporal/敏感性结果/context_count_summary.csv)、[原生分布](temporal/已核验结果/native_distribution_summary.csv)、[文本配对](temporal/文本复核结果/matched_text_delta.csv) |
| TabICLv2 与同输入小树 | [表格模型](tabular/run_tabular.py)、[同队列复核](verify_and_plot.py) | [日次数](tabular/控制核验/daily_summary.csv)、[配对区间](tabular/控制核验/paired_tabicl_vs_small_tree.csv) |
| Qwen2.5 日次数与生产状态 | [数值历史](text/run_qwen_trials.py)、[生产状态](text/run_qwen_operations.py)、[统计对照](text/analyze_forecast.py)、[验证截点复核](text/check_selection_cutoff.py) | [相同输入对照](text/results/count_control_comparison_strict.csv)、[生产状态对照](text/results/operations_comparison.csv)、[固定区域](text/results/operations_fixed_regions_strict.csv) |
| D 级直接估计与固定占比推算 | [统一占比对照](temporal/compare_d_counts.py) | [论文表 4.8](temporal/d_mark_summary.csv)、[配对区间](temporal/d_mark_intervals.json) |

## 核对随附结果

在 `thesis_experiments` 中运行以下命令。两项结果检查只需 Python 3.11 或更新版本。

```text
python verify_reported_results.py
python dongtan_foundation_20261208/verify_count_results.py
```

## 持有授权档案时复算

工作目录为 `thesis_experiments`。脚本沿用相对路径定位原工程及冻结输出。回放需要在本地恢复下列输入。逐日输出和原始提示存入本地结果目录。

- `chazhi_6306_new6/results/dongtan_engineering_prior_v3/temporal_forecasts.csv`
- `chazhi_6306_new6/results/6306_frozen_temporal_extension_v1/` 下的 `daily_forecasts.csv` 和 `extension_events_local.csv`
- `chazhi_6306_new6/data/` 下的 `source/events_local.csv` 和 `reference/production_daily.csv`，以及本地 `config/domain.json`
- `dongtan_multilevel_coupling_20261205/coupling/results_convgru/axes.npz`
- `dongtan_validation_optimization_20261205/risk/results_exact/` 下的 `regional_forecasts.csv` 和 `daily_covariates.csv`

实验使用 NumPy、pandas、SciPy、scikit-learn、threadpoolctl、Matplotlib 和 PyTorch。Chronos 实测环境为 `chronos-forecasting==3.0.0`、`transformers==5.6.0` 和 `torch==2.7.1+cu118`。将 `amazon/chronos-2` 和 `amazon/chronos-3` 对应版本的模型文件分别放入 `temporal/weights/chronos-2/` 和 `temporal/weights/chronos-3/`。生产状态文本分支另需 `Qwen/Qwen3-Embedding-0.6B`，放入 `temporal/weights/qwen3-embedding-0.6b/`。各模型的固定版本见脚本，`revision.txt` 记录同一版本哈希。TabICL 使用 `tabicl==2.0.2`，在 `tabular/models/` 放置符合代码校验值的 `tabicl-classifier-v2-20260212.ckpt`。Qwen2.5 数值实验调用本机 Ollama 的 `qwen2.5:7b`，并使用已校验日报字段。

每天独立起报。先用 `temporal/run_forecasts.py --out <本地结果目录>` 生成 Chronos 对照。`run_sensitivity.py` 和 `compare_d_counts.py` 复用 `temporal/已核验结果/` 下的日期级归档，需把复算得到的文件恢复到脚本读取的位置。D 级对照另外需要 `temporal/敏感性结果/verification.json` 中的 D 级固定占比和拟合截止日。Qwen 先运行 `run_qwen_trials.py --stage numeric --out <本地结果目录>`，再把同一 `--out` 传给 `analyze_forecast.py`、`run_qwen_operations.py` 和 `check_selection_cutoff.py`。Qwen 同时核验 `data/reference/production_reports_raw.csv`、`data/reference/production_source.json` 和主期 `temporal_summary.json` 的档案哈希。TabICL 用 `run_tabular.py --out <本地结果目录>` 单独回放，同队列复核需要按 `verify_and_plot.py` 恢复各方法的逐日评分归档。论文 [次数配对区间图](thesis_revision/plot_count_intervals.py) 使用 Windows 宋体和 Times New Roman。
