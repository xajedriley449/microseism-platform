# 6306 冻结联合评价复现

结果和章节建议见 [中文报告](REPORT.md)，区域、时间窗和评分定义见 [评价协议](PROTOCOL.md)。

## 运行

在原研究工作目录中，将本目录置于冻结研究档案目录的同一级。原有的 `dongtan_mainline_review_20261205`、`dongtan_multilevel_coupling_20261205`、`dongtan_foundation_20261208`、`chazhi_6306_new6` 等输入目录需仍能按原布局读取。完整依赖及文件指纹见本地空间清单和发布的时序核验。以下命令在原 `env2` Python 环境下于本目录执行。空间回放要求 CUDA:0 为 RTX 4080 SUPER，并需要原三种子检查点。其余步骤可在 CPU 上执行。

```powershell
python -B temporal.py
python -B spatial.py
python -B evaluate.py
python -B verify.py
python -B -m unittest discover -p 'test_*.py'
```

空间回放默认每 14 日写一个块，逐块保存文件校验值。同一版本和 `--block-days` 配置下重跑会验证并跳过已经完整保存的块。可以用 `--max-blocks` 限定单次执行的块数。逐日评分和数据回放默认写入本地 `results/`。公开的汇总表可直接查看各模型、档位与配对效应，完整复现需要权限范围内的原研究目录。

| 路径 | 内容 |
| --- | --- |
| `results/temporal/window_sensitivity.csv` | 7／14／28／60 日的原选型窗和严格可用窗复核 |
| `results/spatial/summary.json` | 115 日冻结回放、361 日补齐、逐震锚点及物理掩膜核验摘要 |
| `results/spatial/replay_receipt.json` | GPU、网格、原检查点指纹及固定参考区的登记摘要 |
| `results/spatial/region_summary.csv` | 各期各档的实际体积、平均空间质量和命中统计 |
| `results/evaluation/summary.csv` | 四臂的 Brier、二值 Log loss、精确次数 NLL、期望总次数和实测总次数 |
| `results/evaluation/paired_ci.csv` | 六组对比在 14 日块和自然月块下的配对区间 |
| `results/evaluation/label_overlap.csv` | 两种圈区方式的掩膜和观测标签差异 |
| `results/evaluation/count_summary.csv`、`count_paired_ci.csv` | 全域次数预报的独立核验与头间对比 |
