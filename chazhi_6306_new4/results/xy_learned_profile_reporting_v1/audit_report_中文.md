# 可学习剖面残差只读验收报告

## 边界与状态
本任务仅CPU读取既有checkpoint字典、缓存、CSV和NPZ；训练=0、optimizer=0、神经前向=0、模型重选=0。旧runner未运行，父目录及其SHA未修改。结论状态为`completed_with_limitations`：P缓存复现与checkpoint选择已通过，但修正头完整预测场未保存，故修正头全场概率归一、5/10%完整选区图标记为`not_checked`，没有用逐事件命中伪造。

## checkpoint与选择核验
9组best/last、selection、内嵌history和CSV history的epoch、步数及validation NLL一致；best均按包含epoch0的最小验证NLL和1e-7规则确认。seed43的R0/RX/RXY均选择epoch0（R0 Δ=+0, RX Δ=+0, RXY Δ=+0），因此不能声称三个seed都获得学习增益。RX42的elapsed可能只覆盖恢复后的最后一段；训练曲线已有累计history，但旧runner未保存GPU同步计时、峰值显存、利用率或完整推理成本，不追认性能基准。

## 原P复现
按缓存meta day-id与旧`fields.npz`对齐，而非按数组顺序假设；概率场、事件概率/NLL、5/10%命中和距离结果见`p_cache_reproduction.csv`。总状态：`passed`。seed42来源仍是既有grid_best经state_from_old_grid兼容路径，身份核验通过，不将其直接判错。

## 独立复算结果
评价CD三seed均值：RX-P密度NLL -0.05263268，5%覆盖 -0.00000000，全事件距离 -0.353440m；RX-R0为 -0.03520910/+0.00959233/-0.288447m；RXY-RX为 +0.04842305/+0.00000000/+0.356592m。负NLL、正覆盖、负距离分别偏向前者。

RX-P评价CD月bootstrap 95%区间：NLL [-0.07040553,-0.03882812]，覆盖 [-0.01495726,+0.01886971]。验证使用完整12月、评价完整13月（含空月），2000次、seed=20261115；每次逐seed求配对差后再平均，有效次数和零分母NA均已记录。

## 结论与限制
RX相对P主要体现事件格概率质量/NLL改善，主5%覆盖三seed均值没有提高；RX相对R0同时显示剖面X信息的正向证据。RXY相对RX的NLL明显退化、覆盖为0增量，当前接口未体现YZ增量；这不是对YZ信息的纯因果否定。D评价仅10事件，收益与距离取舍见`D_event_review.csv`，不能替代CD总体。原P暂不替换；RX只登记为有正向证据的候选。评价已反复查看，属于追加探索。Z绝对基准、监测完整性和未知地质继续pending。

`chapter_singleview_results_reviewed_copy.md`仅为既有reviewed章节的只读副本；lambda来源仍按既有selection/阶段材料陈述，本任务未重选。四日案例已补齐于`case_analysis_中文.md`，但完整修正头场、带5/10%选区和色标/轴单位的案例图仍缺，未补推理。
