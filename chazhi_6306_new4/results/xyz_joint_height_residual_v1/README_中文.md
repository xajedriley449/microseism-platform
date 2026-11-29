# XYZ联合条件高度残差：冻结XY与总量的单候选GPU对照

状态：`completed_and_stopped`。唯一seed42训练一次；最多50轮/patience8，实际训练8轮。validation唯一选点选择 **epoch0**，因此正式候选与B0逐值完全相同，不能声称高度修正成功。

## 三个重点结果
1. 严重错高没有减少：validation >50m 20→20、>100m 12→12；evaluation >50m 21→21、>100m 4→4。
2. 固定500k m³命中没有提高：validation 0.167→0.167，evaluation 0.360→0.360。
3. 无验证/后期相互牺牲，因为epoch0回退使两期均严格不变。条件高度NLL validation 3.9752，evaluation 3.2325；完整XYZ NLL分别 13.1171/11.6346。

## 计算与边界
- 冻结v2主干、history-preserving candidate XY及mu；一次预计算301个所需事件/案例模型日，没有空日全域前向。训练仅事件柱FP16特征，FP32归一。
- 全域三维评价复用同一冻结B0已验收的175条共同三维场评价；由于epoch0残差恒为0，candidate无需重复前向或排序，全部差值严格为0。
- best.pt/last.pt、训练历史和父权重均保留；finalize未构造optimizer、未训练。没有自动推广、补seed或补结构。
