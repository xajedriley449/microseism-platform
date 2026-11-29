# CHIM 402 工作面条件空间外部复核

在 2019-09-03 至 2020-05-02 的 243 个日期，共同评分覆盖 51 天 66 个目录高能事件。分档局部带宽相对于同分档固定带宽，每震 XYZ 密度 NLL 降低 0.339697。七日、十四日、自然月配对分块区间均支持同方向。三组模型的 1% 与 2.5% 体积预算命中完全相同。 [逐震评分](results/event_scores.csv) · [配对区间](results/paired.csv) · [逐块结果](results/blocks.csv)

| 方法 | 密度 NLL／震 | 1% 体积命中 | 2.5% 体积命中 |
|---|---:|---:|---:|
| 固定带宽、全能级等权 | 17.982998 | 65/66 | 66/66 |
| 固定带宽、全能级分档 | 17.957593 | 65/66 | 66/66 |
| 局部带宽、全能级分档 | 17.617896 | 65/66 | 66/66 |

| 配对减法 | 密度 NLL 差 | 七日块区间 | 十四日块区间 | 自然月块区间 |
|---|---:|---:|---:|---:|
| 局部分档 − 固定分档 | −0.339697 | [−0.419331, −0.288476] | [−0.418749, −0.289671] | [−0.429018, −0.283085] |
| 固定分档 − 固定等权 | −0.025405 | [−0.038941, −0.014640] | [−0.040765, −0.012820] | [−0.035303, −0.010139] |

固定 100 m 格下，以 2019-02-11 至 2019-08-22 的 4667 条事件定域并计算各能档中位数。早窗每轴极值外扩 100 m 并向外取整，得到 79 × 57 × 20 格。实际两档预算分别为总域的 0.9993% 和 2.4994%，对应 0.900 和 2.251 km³。域由早窗目录极值构成，范围较宽，体积命中接近饱和。留后零条高能目标落于域外，三种方法使用共同 66 震。 [预先锁定规则](protocol.json) · [输入和边界审计](results/audit.json) · [域外目标表](results/outside_targets.csv)

候选留后目录由 2019-08-25 至 2020-05-02 的 252 个每天至少有一条目录记录的自然日组成。8 月 23 日和 24 日均无目录记录，按未知处理，后窗先积累九日历史。每次预报使用起报午夜以前九个完整自然日。所有模型使用相同的窗口、时间衰减、背景质量、目标及概率域。局部带宽只由此前的坐标和时间估计。 [逐日起报和历史可用性](results/coverage.csv) · [实现](replay.py)

内蒙古 402 目录来自 CHIM-Net 数据开放声明链接的仓库。该工作簿含日期、时间、XYZ 和“能量”，无单独单位字段。CHIM-Net Fig. 10 以 J 标注同仓实验的观测能量，DTFNet Table 1 的 402 日期范围和 11662 条事件与固定工作簿相符。本回放据此采用 10000 J 目录阈值，未获得 402 台网的独立能量校准说明，跨矿阈值没有共同仪器标定。 [CHIM-Net 数据声明](https://link.springer.com/article/10.1007/s00603-024-04179-9#data-availability) · [CHIM-Net Fig. 10](https://media.springernature.com/full/springer-static/image/art%3A10.1007%2Fs00603-024-04179-9/MediaObjects/603_2024_4179_Fig10_HTML.png) · [DTFNet Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC11906799/) · [固定提交中的工作簿](https://github.com/haipingmian/datasets_chim/blob/3cbbcb5aa4f7cf61c18bb45f806ff59df2009071/402.xlsx)

结果适用于已记录事件的条件空间密度。逐日有目录只能证明每个纳入日有观测记录。仓库公开了事件表，论文还提供静态工作面图。上述资料均未提供全天台网状态、真实零事件标签、逐日进尺或已发布预报。工作簿没有震源类型或爆破标记。本对照支持局部带宽可以改善另一矿的目录位置密度，无法据此判定本矿主论文方向的日发生预警、体积命中或者采动因素的优势。 [GitHub 数据目录](https://github.com/haipingmian/datasets_chim/tree/3cbbcb5aa4f7cf61c18bb45f806ff59df2009071) · [DTFNet 工作面图和数据说明](https://pmc.ncbi.nlm.nih.gov/articles/PMC11906799/)

从 `E:/bye/code` 运行。代码核对协议、输入和外部核函数的 SHA256。原始工作簿在内存中读取。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B .\chazhi_st_independent_forecast\replacement_check\chim_402\replay.py
```
