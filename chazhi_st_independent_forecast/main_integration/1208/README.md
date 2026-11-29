# 1208 三视图与高能标记空间场联合复核

沿用本矿 5 m 真体素网格、北京时间零点起报和目标能量阈值 10,000 J。用 2023 年 3 月的 31 日、56 震选择三视图权重，在 4–7 月的 120 日中评价同一批 105 条高能事件。验证权重按 0% 至 100% 每 5% 一档，以三种子平均概率场的每震密度 NLL 选择。密度与命中评价均先匹配日期、事件 ID、原始行和 XYZ 体素。此次没有重训或重估既有组件。1208 的前述日期曾用于历史研究。 [权重锁](selection.json) · [验证逐候选](validation_candidates.csv)

| 空间方案 | 三视图占比 | 验证 NLL／震 | 留后 NLL／震 | 1%／2.5%／5%／10% 命中 |
|---|---:|---:|---:|---:|
| 原稿 A+B KDE＋XYZ | 10% | 14.97890 | 15.75981 | 100／100／100／103 |
| 纯三视图 XYZ_MS | 100% | 16.35428 | 17.84932 | 93／95／98／103 |
| 路线 3 固定带宽标记场 | 0% | 14.94937 | 15.71057 | 100／102／102／103 |
| 固定标记场＋XYZ_MS | 5% | 14.93860 | 15.68332 | 100／102／102／102 |
| 固定标记场＋原稿实际 XYZ | 5% | 14.93997 | 15.68388 | 100／102／102／102 |
| 局部标记场＋三视图，验证优选 | 0% | **14.85245** | **15.63944** | 100／102／102／103 |

固定标记场加入 5% 的 XYZ_MS 后，留后相对原稿融合降低 0.07649 NLL／震，14 日块区间 [−0.18083, +0.05624]，四月块区间 [−0.15380, −0.03264]。同一组合相对纯固定标记场降低 0.02724 NLL／震，14 日块区间 [−0.12655, +0.03423]，四月块区间 [−0.12162, +0.04322]。加入原稿实际 XYZ 得到近似结果。两种 95%＋5% 组合在前 3 档预算与纯固定场逐震命中相同，在 10% 档均少命中 1 震。 [留后配对区间](evaluation_paired.csv) · [预算逐震文件](evaluation_event_hits.csv) · [预算配对](evaluation_hit_pairs.csv)

三月验证在局部标记场选择了 0% 三视图。它相对原稿融合在留后降低 0.12038 NLL／震，14 日块区间 [−0.23937, +0.04798]，四月块区间 [−0.17474, −0.07303]。在 2.5% 和 5% 档分别新增 2 震且保留原有命中，1% 档交换 1 震。核对两个候选方向后，现有结果支持优先考察统计空间场。三视图相对强统计场的额外增益仍需验证。 [逐震密度评分](evaluation_event_density_nll.csv)

§5.5.1 原稿 90%／10% 融合的深度组件为 XYZ。带采动和静态参考层序的 XYZ_MS 另列。这里用三种子平均概率后计算 NLL，原稿权重选择档报告先按种子求 NLL 再平均。105 条留后目标均为 C 级，次数模型与空间模型的组合用同一日率时，本复核只改变空间分配项。 [原稿融合复演](../../replacement_check/1208_replacement_evidence.md)

两组三视图共 6 个冻结检查点用原 BF16 CUDA 路径复演。逐种子目标 NLL 与归档的最大绝对差为 7.11×10⁻¹⁵。新增两组融合的全格落点 NLL 与精确逐震质量结果最大绝对差为 1.32×10⁻⁷。按 ZYX 扁平顺序破除等分并列，并向下取整到完整体素。 [全格审计](rank_audit.json)

在 `E:/bye/code` 复现。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$integrationPython = 'D:/ProgramData/miniconda3/envs/env2/python.exe'
& $integrationPython -B .\chazhi_st_independent_forecast\main_integration\1208\score.py select
& $integrationPython -B .\chazhi_st_independent_forecast\main_integration\1208\score.py evaluate
& $integrationPython -B .\chazhi_st_independent_forecast\main_integration\1208\replay_ranks.py
```
