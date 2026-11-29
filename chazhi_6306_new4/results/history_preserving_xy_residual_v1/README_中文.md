# XY历史热点保留与受约束残差：评价修复与收尾

状态：`completed_and_stopped`。既有训练共29轮后早停，best为epoch **21**；本收尾训练新增0、optimizer step 0。best/last及训练日志SHA保持不变。

## 修复口径

- 高度按`bx[Z,X][:,None,:] + cy[Z,Y][:,:,None] + log(thickness)[Z,None,None]`构造，并沿Z归一；不再使用越界四维切片。
- C+D按`(muC*pC+muD*pD)/(muC+muD)`先合并场，再在所有C+D事件计算NLL和覆盖；不再平均C/D自身指标。epoch21不因修复后指标重选。
- 表内均值按原始事件计数加权；validation C/D=30/6、evaluation C/D=129/10。总量表保留全部365/383日，空日空间指标不填0。

## 核心结果

|时期|方法|C+D XY NLL|C+D XYZ NLL|5% XY覆盖|10% XY覆盖|日总量MAE|
|---|---|---:|---:|---:|---:|---:|
|validation|history|9.2245|13.2217|0.586|0.700|0.2333|
|validation|v2|8.9828|12.9840|0.500|0.694|0.2333|
|validation|candidate|9.1419|13.1172|0.583|0.722|0.2333|
|evaluation|history|8.4858|11.7138|0.735|0.846|0.4086|
|evaluation|v2|8.6976|11.9284|0.496|0.820|0.4086|
|evaluation|candidate|8.4021|11.6346|0.755|0.863|0.4086|

## 解释边界

- 历史参照的XYZ是“历史XY×冻结v2逐能级条件高度”的混合参照；总量mu与高度头均未训练。合并C+D条件高度会随C/D的XY混合权重改变。
- `stratified_summary.csv`区分历史热点<=5%、边缘5–10%、热点外>10%；该分层使用未来事件，仅作事后归因。D样本仅6/10，不能作稳定胜负结论。
- 后期evaluation是已查看历史回顾，不是盲测。Z绝对基准、监测完整性、未知地质继续pending。
- 六日静态PNG/PDF使用真实米制extent、真实C/D点、历史点、top面积边界、固定R80及XZ/YZ；nearest显示、无平滑。
- 已结束训练进程的正式总时长/GPU利用率未可靠落盘，未用microbatch预检吞吐伪造。完成后停止，不追加训练、种子、结构或高度实验。
