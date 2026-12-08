# 东滩六采区高能矿震论文实验

对应《基于多视图融合的高能矿震时空概率预测研究》全文排版终校稿。本快照包括6306时空预测、同采区初采迁移、6307设计情景和离线回放所用的源程序与聚合结果。主要目标为能量≥10 kJ的C+D级事件，≥100 kJ的D级事件单独评价。6306逐日回放只使用截至目标日前两日的资料。

## 按论文查阅

| 内容 | 入口 |
| --- | --- |
| 第2、3章的样本、前缘和环境信息 | [6306模型项目](chazhi_6306_new6)、[档案与阈值](dongtan_followup_20261204)、[环境对照](dongtan_environment_extension_20261205)、[深入实验](dongtan_deep_experiments_20261205) |
| 第4章的严格日期、三视图、日次数和区域日概率 | [主线实验](dongtan_mainline_review_20261205)、[输入及供体耦合](dongtan_multilevel_coupling_20261205)、[时段及阈值敏感性](dongtan_experiment_closeout_20261205)、[独立日期检验](dongtan_validation_optimization_20261205) |
| 第4章的预训练日次数和 D 级分层对照 | [数值、表格与语言模型](./dongtan_foundation_20261208/README.md)、[同占比 D 级推算](./dongtan_foundation_20261208/temporal/compare_d_counts.py) |
| 三维空间的体积覆盖 | [固定覆盖率反查](dongtan_followthrough_20261207/coverage_inverse/体积覆盖反查.md)、[预算代码](dongtan_reinforcement_20261207/budget/run_budget.py) |
| 双边缘对照及位置容差 | [双边缘代码](dongtan_followthrough_20261207/dependence/run_marginal_control.py)、[联合容差实验](dongtan_followthrough_20261207/coordinate_uncertainty/joint/实验小结.md) |
| 第5章的初采迁移、供体组成与6307条件落点图 | [跨面先验](dongtan_mainline_review_20261205/transfer/run_adaptive_transfer.py)、[供体限幅](dongtan_reinforcement_20261207/transfer/实验小结.md)、[离线导出](microseism-platform/scripts/export_thesis_replay.py), [论文6306案例导出](lunwen/6306论文修订/东滩六采区整合工作稿/学术复核写作/export_final_replay.py) |

[详细章节和依赖](实验与章节索引.md) · [新增实验总览](dongtan_followthrough_20261207/后续实验小结.md) · [聚合结果核验脚本](verify_reported_results.py) · [文件校验清单](MANIFEST.json)

## 核验与本地复算

将当前目录作为实验根目录。直接查看聚合表，或以 Python 3.11及以上运行以下检查，无需矿方数据或训练环境。

```text
python verify_reported_results.py
python dongtan_foundation_20261208/verify_count_results.py
```

检查包括聚合样本数、1%和5%体积的命中数、固定90%覆盖所需体积，以及双边缘与坐标窗口对照的主要数值。其功能是验收随附表格并核验相互一致性。

逐震复算沿用原 Windows 研究工作区。需在相同目录位置恢复授权矿震目录、工程几何、日报采动记录、冻结模型权重、共享格网和预测缓存。部分历史脚本采用原盘符或工程根路径，运行前应按本机档案映射。训练依赖见 `chazhi_6306_new6/requirements.txt`，后续冻结场回放使用 CUDA，归档锁定使用 `filelock`。离线界面在本地导入导出程序生成的案例数据后读取同一份冻结预测。6307结果为给定设计进尺和供体信息下的条件落点图，其现场精度需用实际回采记录检验。

断层与6307配准分别从对应脚本所在目录的 `dated_fault_controls.local.json` 和 `registration_controls.local.json` 读取工程控制点。本机发布工作区的 `local_inputs` 中按原相对路径保存了这两份输入。其余程序沿用原始源码与输入口径。

执行论文第5.6节的离线案例时，使用上表的论文6306案例导出脚本。它复用通用回放的场打包与HTML输出函数，并从精简前缘三视图的冻结档案核对论文案例。完整HTML包含逐震资料，由持有授权输入的本机生成。
