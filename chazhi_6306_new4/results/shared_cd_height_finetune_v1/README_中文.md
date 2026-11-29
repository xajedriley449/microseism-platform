# 共享CD高度直接学习：解冻XZ/YZ编码器的单候选GPU对照

状态：`completed_and_stopped`。唯一seed42训练一次，selected epoch=9，不自动替换主模型。

## 重点结果
- 严重错高 >50m：validation 20→20，evaluation 21→18；>100m：12→12 / 4→4。
- 固定500k m³命中：validation 0.167→0.139，evaluation 0.360→0.338。
- 条件高度NLL：validation 3.9752→3.9258，evaluation 3.2325→3.4126。验证用于选点，后期为已查看历史回顾；方向不一致即存在跨期取舍。

## 边界
- 冻结B0的XY与mu；更新父参数初始化的新XZ/YZ Branch和一个共享CD高度头。收益不能拆分归因于共享标签或解冻任一项。
- 共享高度无法修复原水平漏点；Z绝对基准、监测完整性和未知地质仍pending。候选不自动推广，不补seed/结构。
