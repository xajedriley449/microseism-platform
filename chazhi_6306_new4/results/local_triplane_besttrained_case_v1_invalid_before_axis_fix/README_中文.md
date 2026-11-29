# 单日训练后局部形态诊断（2023-06-09）

本任务只读B/C best-trained epoch 1；训练、optimizer、编码器前向和全年评价均为0。正式验证选择仍回退A，本单日不用于重选模型。

## 结论
- B相对A总变差为0.00770857，最大强度绝对差7.16466e-08；C分别为0.00539189和5.26907e-08。训练后局部分配确有上述幅度变化。
- 此日C+D位置NLL/事件：A=12.691508，B=12.715768，C=12.709679。只能描述对这3个已看过事件的贴近程度，不能升级为泛化收益；更尖也不等于更准。
- 垂向图使用实际dz将柱内概率质量换算为密度，并同时标注柱质量。170孔层界仅为水平参考；Z绝对基准pending，5m网格不能辨识亚网格薄层，也不能认定事件实际所属层。

图件：`01_local_comparison`、`02_narrow_sections`、`03_event_vertical_profiles`（PNG+PDF）。数值见`case_metrics.csv`、`event_comparison.csv`和`numeric_checks.json`。
