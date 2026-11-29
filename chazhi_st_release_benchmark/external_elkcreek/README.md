# Elk Creek 煤矿高能事件条件定位复核

冻结协议后，在公开的美国科罗拉多州 Elk Creek 长壁煤矿目录上，从头拟合空间核分辨尺度并完成独立历史留后评分。使用四种相同窗口和空间核的近期历史表示，比较原始能量权重是否改善已发生高能事件的三维位置概率。**原始能量加权相对全部事件不加权降低 0.027553 nats/事件，5 个自然月的配对区块区间为 [−0.040637, −0.016794]，11 个十四日区块的区间为 [−0.041385, −0.017735]。** 本实验复核能量标记这一结构，未移植国内矿井的模型参数。 [冻结方案](protocol.json) · [留后配对区间](results/paired_blocks.csv)

## 数据与准入

- 固定使用 NIOSH 公开档案 Git 提交 `e29080051f5290a7cb612c428ed07b97ff02ea43` 下的 BEMIS/RockSigma 原始 Parquet。源论文第 3.1 节明确给出辐射能量单位 J，表 5 给出矿坐标的 m 和计算域。发布方代码将 `totalRadiatedEnergy` 直接用作 `energy_total`，无量纲换算。原件均以匿名 HTTPS 读取，未写入原始 Parquet，逐月源文件路径、SHA-256 和行数保存在审计表。 [Boltz 等原文](https://doi.org/10.1007/s42461-026-01497-0) · [NIOSH 论文存档](https://stacks.cdc.gov/view/cdc/258791/cdc_258791_DS1.pdf) · [固定提交的数据目录](https://github.com/niosh-mining/elkcreek/tree/e29080051f5290a7cb612c428ed07b97ff02ea43/data/raw) · [发布方字段映射](https://github.com/niosh-mining/elkcreek/blob/e29080051f5290a7cb612c428ed07b97ff02ea43/a010_combine_catalogs.py) · [逐文件审计](results/catalog_audit.json)
- 使用官方坐标范围 X 9800–12800 m、Y 4200–6500 m、Z 1400–2100 m。限 BEMIS 分类 `e`、有效正能量、具有可核实定位误差且误差小于 80 m 的事件。未混合早期 JMTS 目录，也未对高能事件豁免质量条件。原始时间为 UTC，按 America/Denver 本地自然日分组。训练为 2012 年 1–4 月、验证 5–6 月、留后 7–11 月，时段止于论文所载 12 月 2 日 UTC 批处理缺口前。档案记录设备随着工作面移动而重布设，定位精度和灵敏度可能变化。
- 论文与美国 CDC 官方目录都直接指向 GitHub 发布的数据。CDC 对波形资源标明美国政府公有领域，论文注明美国政府作品及境外版权保留条件，GitHub 目录无单独声明的许可证。本报告仅使用署名的研究性本地分析，不重新分发原始目录和第三方代码。 [CDC 数据声明](https://data.cdc.gov/National-Institute-for-Occupational-Safety-and-Hea/Elk-Creek-Seismic-Waveforms-2011-Part-1-of-19-/3cfg-ckag) · [GitHub 发布说明](https://github.com/niosh-mining/elkcreek/tree/e29080051f5290a7cb612c428ed07b97ff02ea43)

## 同信息留后对照

每个预测日从该日当地 00:00 截断历史，使用此前九个完整自然日。四臂共用三日指数衰减、真实区域内归一化的三维 Gaussian 核和 5% 均匀背景。用全部能级不加权臂在验证期的 131 条目标事件锁定共同带宽 **80 m**，候选范围 80–270 m。能带权重以 0、1000、10000、100000 J 分段，取训练期各段能量中位数。留后 153 个日历日共有 **1,420 条**达到 10⁴ J 且符合质量规则的事件，分布于 **148 日**，没有因缺历史窗而需要退化到均匀场的目标。 [验证锁定](results/selection_frozen.json) · [带宽验证成绩](results/validation_bandwidth.csv)

| 四臂使用的信息 | 留后 NLL，nats/事件 |
|---|---:|
| 近期 A+B（低于 10⁴ J） | 18.273380 |
| 近期所有能级，不按能量加权 | 18.256631 |
| 近期所有能级，按原始 J 的 1＋log(1＋E/10⁴ J) 加权 | **18.229077** |
| 同一公式，用训练能带中位数代替原始 J | 18.232895 |

相对 A+B 历史，原始 J 权重的配对改善为 0.044302 nats/事件。原始 J 相对能带权重另改善 0.003818 nats/事件，月块区间 [−0.005125, −0.002363]。原始 J 优于不加权在五个留后月份方向一致。10–11 月贡献 1044/1420 个目标，月块区间仅由五个月构成。分数衡量目录估计震源位置的概率密度，依赖采集覆盖和定位误差；暂未核实独立逐日在线记录，因此本实验不评分零事件日、次数及报警，也不把 80 m 模型解释为精确到矿井内部几米。 [逐月](results/test_monthly.csv) · [逐日配对](results/paired_dates.csv) · [逐事件](results/test_event_scores.csv)

## 复现

在本目录用 Python、NumPy、SciPy、Pandas 和 PyArrow 执行。网络读取固定提交的 13 个月档案，12 月 2011 和 12 月 2012 档案仅补齐时区边界及历史窗。验证选择文件先落盘，再计算留后评分。

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
& 'D:/ProgramData/miniconda3/envs/env2/python.exe' -B .\evaluate.py
```

论文所述的波兰 Bobrek 官方目录可匿名读取元数据，但实际下载目录及推进文件返回 HTTP 401。国内塔山矿 8222 有官方元数据描述 2020-01-14 至 2020-03-04 的位置及能量，当前未核到直接可读目录或再用条款。这两个候选均未进入本次评分。 [Bobrek 发布记录](https://doi.org/10.25171/InstGeoph_PAS_ISEPOS-2017-003) · [塔山 8222 元数据](https://nbsdc.cn/general/dataDetail?id=61a604881cf85f5d6d0bbc34&type=1)
