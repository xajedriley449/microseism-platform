# 高能C/D事件同日同格重复统计

规范事件入口 `data\source\events_local.csv`，仅取完整研究域内 E≥1e4 J；北京时间自然日，既定5m cell_index，保留source_row。以下计数是‘格日’，不是事件对数。

|投影|阶段|重复格日|涉及事件|最大同格计数|C+C|C+D|D+D|
|---|---:|---:|---:|---:|---:|---:|---:|
|XYZ|all|24|49|3|23|1|0|
|XYZ|train|20|41|3|19|1|0|
|XYZ|validation|0|0|0|0|0|0|
|XYZ|evaluation|4|8|2|4|0|0|
|XY|all|49|104|3|48|1|0|
|XY|train|43|92|3|42|1|0|
|XY|validation|1|2|2|1|0|0|
|XY|evaluation|5|10|2|5|0|0|
|XZ|all|56|135|6|55|1|0|
|XZ|train|47|116|6|46|1|0|
|XZ|validation|0|0|0|0|0|0|
|XZ|evaluation|9|19|3|9|0|0|
|YZ|all|56|124|5|55|1|0|
|YZ|train|50|112|5|49|1|0|
|YZ|validation|0|0|0|0|0|0|
|YZ|evaluation|6|12|2|6|0|0|

结论：‘一天内基本无重复落格’不能仅由总体稀疏度推出；上表给出实际重复。训练目录中的有效日515与全训练自然日516属于既有样本有效性口径差异，本统计按规范事件表自然日直接汇总，不改标签、不训练。

具体日期、cell、source_row与event_id见 `daily_cd_cell_multiplicity.csv`。
