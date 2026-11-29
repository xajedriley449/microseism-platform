import html,base64
from core import REGION_NAMES

def write_report(out,s,stats,domain,sensitivity,vertical):
    rows=[r for r in stats if r['period']=='all_descriptive']
    hist={r['region_id']:r for r in stats if r['period']=='history_before_2022'}
    table='| XY投影位置 | 2022年前事件 | 全目录事件 | 全目录高能事件 |\n|---|---:|---:|---:|\n'
    for r in rows:table+=f"| {r['region_name']} | {hist[r['region_id']]['events']:,} | {r['events']:,} | {r['high_energy_events']} |\n"
    sensitivity_table='| 6306参照区外扩距离 | 纳入事件数 | 纳入高能事件数 | 仍在外的高能事件数 |\n|---|---:|---:|---:|\n'
    for r in sensitivity:
        sensitivity_table+=f"| {r['reference_buffer_m']}m | {r['events_within']:,} | {r['high_energy_within']} | {56-r['high_energy_within']} |\n"
    text=f'''# 6306及邻近区域：研究域核查与第一版范围

## 本次落实的结论

研究对象采用“6306及邻近区域微震活动”。保留原有历史规则生成的固定三维观测域：u=[−300,1800]m、v=[−500,800]m、原始Z=[−1050,−50]m；默认50m立方网格，42×26×20，共21,840格。此处“固定”表示第一版复现口径，不表示已测得采动影响边界或整个外框均可有效监测。

这是**区域预测的观测计算范围**。它不等于工作面煤体轮廓，不等于6306独有的震源因果范围，也不等于地质数据的可靠覆盖范围。正式现场工程归属和有效监测覆盖仍未核实。

## 新增工程依据

1. **6306巷道围限参照区**：从原生CAD实体读取切眼侧轮廓、两条顺槽内缘，构造闭合参照多边形，面积约{s['polygon_areas_m2']['6306_reference']/1e6:.3f}km²。东端仅连接两条主要直线顺槽的端点，**不能把该线称为实际停采线**。南侧几个短缺口作直线连接。CAD实体句柄和顶点均保留；该面积不宣称等于报告中的设计面积。
2. **6305已采范围参照区**：用2017/2018年度回采色带外沿和末端回采线围限。图载停采文字为“2018.08.31日停采”（18EBF），早于本目录2020年的起点。其下方或上方层位、邻近采动影响仍需另判，不能把该XY区内事件自动认定为6305回采事件。
3. **6304已采外包络**：根据回采色带构造粗外包络；图载“2016.12.11日停采”（1725A）。
4. **6307方向**：找到07运顺、07中间巷和07切眼导硐等CAD标注，但尚未形成可靠闭合面域。南侧事件统一标为“南侧外围（含6307巷道附近）”，不伪造6307工作面边界。

以上来自2024年4月版本CAD，适用于回顾性空间解释。它们不是2022年前已知几何版本的证明，也尚未作为历史模型输入。

## 事件位置审计

{table}

上述分类是**XY投影位置**。同一平面位置可以对应不同Z、不同岩层或不同煤层，不能据此确定震源来源。

全目录{s['events']:,}条事件中，{s['inside_6306_reference']:,}条落在6306参照区内，{s['outside_6306_reference']:,}条在参照区外。56次高能事件中，{s['high_inside_6306_reference']}次位于参照区内，{s['high_outside_6306_reference']}次在外。它们均被保留，没有按工作面外沿裁掉。

固定三维观测域包含{s['inside_domain']:,}条事件；{s['outside_domain']}条域外事件另列，域外高能事件{s['outside_domain_high_energy']}次。当前唯一域外事件在2023-09-05，u≈1801.787m，能量约1441J；没有为包含这条后期事件而重选外框，也没有把它吸附到边界格。

历史期/后期/全目录分别统计。所有后期数字都是诊断，不参与边界选择。“边缘25m/50m/100m”仅是敏感性统计，不是已实测的定位误差或采动影响半径。

{sensitivity_table}

14次参照区外高能事件中，仅2次距参照边缘不超过25m；即便描述性外扩100m，仍有8次在外。因此，外围事件并不全是贴着巷道边线的点。这里没有据此选100m为研究域缓冲。

## 垂向与地质的处理

Z保持原始目录值。报告中6306煤层标高为−605.0～−668.4m，但微震Z与钻孔标高同基准尚未独立核实，因此不据此删除高于或低于煤层的事件，也不将整个观测域铺成单一煤层或岩性。既有钻孔仅在有资料支持处提供条件版背景，未知区域继续保留。

新发现的井田开拓方式剖面只有原生文字已读取，剖切位置与完整界面线条尚未定位；本次没有用该剖面收紧垂向边界。

## 第一版规则与之后的修改条件

- 外框沿用2022年以前3725条事件，水平150m、垂向50m缓冲，再按100/100/50m向外取整；缓冲是预先工作参数，不是物理影响距离。
- 6306/6305/6304参照多边形作为工程解释和分区统计对象，不作为删样本掩膜。
- 默认整个外框保留；地质未知不等于不能发生事件，也不等于监测不到。
- 只有独立工程资料、监测覆盖或定位质量证据支持时才修订有效域。不能看测试事件或模型成绩后选择范围。若增加有效域掩膜，所有比较模型必须使用同一版本，并重新说明面积/体积分母。
- 日历中无事件记录不自动代表监测正常。训练前应明确监测状态与标签有效性规则。
- 不要求继续加密钻孔或细分岩性。剩余核查集中于实际停采线、高程基准、有效监测覆盖；这些限制与第一版区域数据准备可以同时记录。

## 文件与使用

`observation_domain_v1.json`记录固定外框和限制；`engineering_reference_polygons.geojson`使用局部米制坐标，**不是经纬度GeoJSON**；`engineering_reference_vertices.csv`同时保存矿区坐标和局部坐标。`face_polygon_reference_world.csv`特意使用reference名称，不能直接冒充现场核验后的正式工作面轮廓。

`events_domain_audit.csv`保留全部事件和新增空间分类；`high_energy_domain_audit.csv`逐条列出56次高能事件；`outside_6306_reference.csv`列出参照区外事件；`outside_observation_domain.csv`列出真正外框越界事件。各表保留event_id与source_row。原表中旧的in_study_domain、ix/iy/iz等字段作为前阶段快照原样保留，本阶段范围判断以in_observation_domain_v1为准；未重新生成或覆盖网格索引。

从项目根目录运行：

```powershell
python -m pip install -r .\\stage05_domain\\requirements.txt
python .\\stage05_domain\\run.py
python -m unittest discover -s .\\stage05_domain -p test_core.py -v
```

仅写stage05_domain的输出，不改原始资料、旧项目、stage04网格或正式face_polygon_world.csv。不启动训练。
'''
    (out/'研究域核查说明.md').write_text(text,encoding='utf-8')
    tr=''.join(f"<tr><td>{html.escape(r['region_name'])}</td><td>{hist[r['region_id']]['events']:,}</td><td>{r['events']:,}</td><td>{r['high_energy_events']}</td></tr>" for r in rows)
    def img(name):return '<img src="data:image/png;base64,'+base64.b64encode((out/name).read_bytes()).decode()+'">'
    doc='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>6306研究域核查</title><style>body{font-family:system-ui,"Microsoft YaHei",sans-serif;color:#203240;background:#edf2f5;margin:0}main{max-width:1100px;margin:auto;background:white;padding:40px}h1{font-size:29px}h2{margin-top:32px}p,li{line-height:1.8}img{width:100%;height:auto}table{border-collapse:collapse;width:100%}th,td{padding:11px;border-bottom:1px solid #dde5ec;text-align:left}th{background:#eef5f5}.note{background:#f1f6fa;border-left:4px solid #216d7d;padding:15px}.muted{color:#5f7080}pre{white-space:pre-wrap;font:14px/1.65 system-ui}</style><main>'''
    doc+=f'<h1>6306及邻近区域：第一版研究域核查</h1><p class="note">固定外框：u −300～1800m，v −500～800m，原始Z −1050～−50m。<br>工作面轮廓用于工程位置解释，外围事件继续保留。</p><p>全目录 {s["events"]:,} 条；高能事件 56 次。6306参照区外有 {s["high_outside_6306_reference"]} 次高能事件；观测外框之外有 {s["outside_domain"]} 条事件、0次高能事件。</p>'
    doc+=img('6306_domain_scope.png')+'<h2>分区统计：只表示平面位置</h2><table><tr><th>XY参照区</th><th>2022年前事件</th><th>全目录事件</th><th>全目录高能</th></tr>'+tr+'</table>'
    doc+='<p class="muted">高能阈值 E≥10⁵J。2024版CAD为回顾性参照；平面投影不确定震源工作面归属。</p>'+img('6306_domain_vertical.png')+img('6306_domain_history_check.png')
    doc+='<h2>完整依据、限制和复现说明</h2><pre>'+html.escape(text)+'</pre></main></html>'
    (out/'6306_domain_review.html').write_text(doc,encoding='utf-8')
