"""Preserve the local PowerPoint masters, charts and images while updating the deck."""

from copy import deepcopy
from pathlib import Path
import sys
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as ET

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'peer_gain_clarity_6306'))
from package_helpers import A, P, R, NS, dump, notes, read, replace_slide

SOURCE = Path('E:/bye/实验记录/23/原培轩_组会汇报_环境辨识版_增益说明.pptx')
AUTHORED = [18, 19, 20, 24, 22, 23]
ORDER = [*range(1, 15), 18, 16, 19, 20, 24, 21, 15, 17, 22, 23]


def shape_value(shape):
    return '\n'.join(''.join(p.xpath('.//a:t/text()', namespaces=NS)) for p in
                     shape.xpath('p:txBody/a:p', namespaces=NS))


def replace_shape(slide, start, *lines):
    matches = [shape for shape in slide.xpath('p:cSld/p:spTree/p:sp', namespaces=NS)
               if shape_value(shape).startswith(start)]
    if len(matches) != 1:
        raise ValueError(f'Expected one match for {start}, found {len(matches)}')
    body = matches[0].find(f'{{{P}}}txBody')
    old = body.findall(f'{{{A}}}p')
    for p in old:
        body.remove(p)
    for i, text in enumerate(lines):
        template = old[min(i, len(old) - 1)]
        copy = deepcopy(template)
        runs = copy.xpath('./a:r|./a:fld|./a:br', namespaces=NS)
        props = next((x.find(f'{{{A}}}rPr') for x in runs if x.find(f'{{{A}}}rPr') is not None), None)
        for run in runs:
            copy.remove(run)
        run = ET.Element(f'{{{A}}}r')
        if props is not None:
            run.append(deepcopy(props))
        ET.SubElement(run, f'{{{A}}}t').text = text
        marker = copy.find(f'{{{A}}}endParaRPr')
        if marker is not None:
            copy.insert(copy.index(marker), run)
        else:
            copy.append(run)
        body.append(copy)


TEXT_EDITS = {
    1: [('2026 年 11 月 19 日', ('2026 年 11 月',))],
    2: [('工作面下一步推进时', (
        '回采继续推进时，工作面周边哪些区域值得优先核查？研究以历史活动、采动和地层条件刻画区域环境，给出次日活动量和空间概率，并用较晚日期的目录记录检验。',))],
    3: [('原表缺逐震震源类型。', (
        'E ≥ 10⁴ J 用于选取本研究的高能活动样本。原目录未逐条标注震源类型。',))],
    5: [('采动资料描述', (
        '将回采位置、进尺和生产状态对应到工作面网格。整理 170 号孔参考层序，并用七孔的 3 上煤顶标高建立垂向参照。',)),
        ('33组月度推进记录', ('33 组月度推进记录用于回采线校准。170 号孔提供参考层序，七孔煤顶用于相对高度带。',))],
    6: [('利用目标日前 9 个自然日', (
        '输入取目标日前 9 个自然日。逐震记录保留完整 XYZ，同时按低能与高能两组生成 XY、XZ、YZ 三类逐日计数图。采动按目标日前两日的台账处理。',
        '目标日以域内 E ≥ 10⁴ J 的 C+D 级事件作研究标签，分别估计日活动量与有事件条件下的位置概率。',))],
    7: [('用 170 号孔参考层序', ('用 170 号孔参考层序和七孔煤顶界提供垂向位置参照。',)),
        ('估计有事件时的条件位置概率', ('估计有事件时的位置概率，可按四区和相对煤顶高度带汇总。',)),
        ('在给定体积或巷道长度下排序', ('在给定体积预算下排序，回验实际目录落点。',)),
        ('现阶段以同一工作面次日留后回放', ('当前检验以同一工作面为对象，结论对应次日时间窗和区域尺度。',))],
    9: [('用同样的体积或巷道长度圈区', ('用相同空间预算圈区，比较实测事件的命中和漏点。',))],
    10: [('在纯历史网络 N 上加入采动条件', (
        '在早期模型中加入采动条件后，5% 面积覆盖提高 24.22 个百分点，事件距离由 8.93 m 降为 7.21 m。',))],
    11: [('以AB、CD历史热点作为直接参照', (
        '采动加热点初始化模型 PH 的落点评分较好，10% 辅助预算覆盖提高。5% 主预算下 C+D 历史热点覆盖 72.66%，PH 为 70.50%。',))],
    12: [('独立层位记忆检验', (
        '170 号孔参考层序的单项检验，τ = 60 日。实际占比与概率质量均按事件权重统计。',))],
    14: [('下一页的双视图和三视图比较', ('主对照见下一页。早期双视图和三视图的直接解码对照见备用页。',))],
    15: [('早期双视图与三视图的直接解码对照', ('备用  早期双视图与三视图对照',)),
         ('评价139条C+D', ('早期直接解码实验，139 条 C+D，三种子均值。D 为双视图模型代号。',)),
         ('15', ('21',))],
    16: [('当日目录记录 1 条 D 级事件', (
        '这个历史案例中有 1 条 D 级目录事件，其三个投影落入各自的 5% 面积关注区。',)),
         ('目录 Z 为 −571.55 m', ('目录高程 −571.55 m，与参考回采线沿轴向相距约 74 m。按 170 号孔参照对应 L08。',))],
    17: [('6 月 9 日', ('备用  6 月 9 日工作面附近的历史落点',)), ('17', ('22',))],
    21: [('2026 年 11 月 19 日', ('2026 年 11 月',))],
}


NOTES = {
    1: ('工作面下一步推进时优先看哪里', [
        '老师好，我汇报的是东滩 6306 工作面。我关注的问题是，在已有采动和地层条件下，怎样用历史活动建立统计参照，让下一时段的重点空间能够对应到矿图对象。',
        '我会先讲研究对象和资料整理，再说明模型输出，最后用同一批留后日期检查它对工程分区和高度带有什么用。']),
    2: ('给定环境条件，辨识值得关注的范围', [
        '左边是工作面及周边采动空间，右边是历史记录实际落在哪里。采动资料告诉我们煤壁推进到哪里，地层资料提供垂向参照，目录告诉我们历史活动在哪里集中。',
        '目前研究把时间窗口固定为次日，给出区域活动量和空间概率。下一推进阶段和其他工作面的实际应用需要按对应条件核验。']),
    3: ('先说能量和研究域两条筛选规则', [
        '我从两份监测导出表开始，统一时间和 XYZ，保留源记录编号，按统一三维研究域排除 824 条域外记录。再用 E 大于等于一万焦筛出 691 条 C+D 级记录。',
        'A+B 用于描述历史活动背景，目标日以 C+D 样本评价。这里的一万焦是本研究的高能活动操作门槛。原表缺少逐条震源类型和工程损害标注。',
        '严格留后部分只有 254 个有效日期、137 条达标记录。这个分母和 691 条全时段研究样本要分开。']),
    5: ('本页回答进尺、层序是怎样变成可用特征的', [
        '我把矿图、进尺台账、钻孔和事件目录统一到一套工作面坐标。煤壁跟进尺移动，历史活动就可以按相对煤壁的距离和前后位置解释。',
        '170 号孔保留具体参考层序。另提取七个孔的 3 上煤顶标高，供后面构建相对高度带。距孔缺少约束的地方列为未知。',
        '七孔煤顶是地质参照。微震定位和钻孔图件的高程误差会影响细层归属，备用页有量化复核。']),
    6: ('前九个自然日做输入，目标日目录做标签', [
        '例如检验 6 月 9 日，我只用此前九天的事件构建历史底图和三视图。采动使用 6 月 7 日及更早的台账。6 月 9 日的达标记录用于核对结果。',
        '九天内每天做一帧，三个空间方向各自形成一个序列。逐震底图另保留三维坐标，用来避免只看投影带来的信息缺失。']),
    7: ('工程对象来自已知条件，输出是区域活动统计', [
        '历史记录、回采以及地层环境都落在同一网格。我最后同时回答活动量和空间分配，工程上可以把空间概率汇总到煤壁前后方、邻采区和相对煤顶高度范围。',
        '这些量用来排出下一时段的重点观察范围，后面我用目录落点和同样的空间预算检验。']),
    10: ('采动是有效线索，早期实验采用实绩代理计划', [
        '在早期 XY 网络中加入采动条件，5% 面积覆盖提高 24.22 个百分点。相应的模型同时改变了输入和容量，目标日采动使用实绩代理计划。',
        '这页用来说明为什么采动条件值得保留。后面主结果的采动信息按目标日前第二日，可以和这页的实验口径区分开。']),
    11: ('历史热点是需要保留的强对照', [
        '放进去一个学习模块，首先要和只看历史热点的方法相比。PH 的实际落点评分优于历史热点，10% 面积下也有覆盖改善。',
        '如果只圈 5%，C+D 历史热点为 72.66%，PH 为 70.50%。指标随预算改变，因此我在主结果里同时报告概率评分和固定预算覆盖。']),
    12: ('单孔层序参照下的历史活动高度变化', [
        '先看动态活动记忆能否减轻模型把概率过多地分到 L18 至 L20 的情况。把近期活动纳入后，参考层段上的总体高度分布更接近目录。',
        '这是单孔参考层序下的分布对照。后面实际工程展示用七孔煤顶的相对高度带，其验证是另外一组。']),
    14: ('比较时共用参考场和事件集合', [
        '先用完整逐震记录和近期活动建三维参考场，在同一个场上用三个投影视图学习概率校正，再保留同一个体积域检验。',
        '这样对照的变化就能具体解释为校正使实际落点的概率提高多少，以及固定体积下增加多少命中。早期独立解码的对照移到备用页。']),
    18: ('严格主结果看落点，再看覆盖', [
        '两种方案都用同一批 137 条事件。事件落在哪个格子，就查两种方案在那个格子给多少概率。把实际落点整体评分后，从 11.007 降到了 10.874。',
        '真正固定只选研究域 1% 的体积时，覆盖从 103 条变成 104 条。概率评分改善的证据更清楚，覆盖净增幅度较小。',
        '数据和配对区间见 trained_optimization/6306/extended/evaluation_pairs.csv。']),
    16: ('例子只负责说明怎么把图读到现场坐标', [
        '这个例子展示同一个目录落点如何在三个方向、回采线和参考层序中找到。红点为目录记录，关注轮廓是各视图有限面积下的结果。',
        '单个案例可以帮助读懂图。全期覆盖和均值差异以上一页严格回放为准。']),
    19: ('累计和逐日是两种精度', [
        '这里先把区域位置放在一边，单看整个研究域一天有多少万焦级记录。同样是 254 天，目录共 137 次，期望累计是 118.56 次。',
        '比简单近九日均值，原 Route3 的日次数评分和误差都更好。再调高一部分日期可以把累计做得更接近，但是无记录日多报，整体逐日误差没有下降。',
        '数据由 trained_optimization/results/count_forecasts.csv 和 experiment_v3/count/6306/evaluation.json 复算。']),
    20: ('左平面四区，右煤顶高度带', [
        '左边是一天的平面分区例子，煤壁依据两天前日报重建。可把工作面各网格的期望次数相加，得到前方、后方、邻采空区和其余区域各自的活动量。',
        '右边使用七个钻孔的 3 上煤顶标高来解释高度。50 到 150 米表示离煤顶多高。缺少煤顶约束的地方列为未知。这比读一个孤立的绝对高程更容易对应到矿图和剖面。',
        '比较增益时固定同一套七孔参照、同一分带和同一批事件。相对逐震参考场，三视图的落带 NLL 由 0.956 降到 0.895。四区在本页承担平面表达功能，误差取舍见备用页。',
        '数据见 engineering_remediation_6306/strata/coal_evaluation_summary.json。']),
    24: ('用已验证的结果收束汇报', [
        '第一步整理两份原始目录、矿图、进尺和钻孔，并完成样本筛选及时间切分。第二步用强逐震参考场作为起点，检验三视图在同一批事件上的空间增量。',
        '目前明确的工程表达是，平面按四区汇总，高度按煤顶参考分带。对于实际点位，体素和高度带评分都有改善证据。固定小预算能多覆盖多少，要看同口径回放。',
        '结论对应 6306 已有日期的回顾检验。用于其他开采阶段或同采区下一工作面时，要按当地已知条件和现场工作流程核验。']),
    15: ('早期解码实验的双视图和三视图', [
        '这组旧对照直接在同一组投影视图的模型内比较两视图和三视图。加第三个方向的这一组表现较好。论文正文采用更强逐震参考场来问额外增益，因而主结果另见第 15 页。']),
    17: ('6 月 9 日的另一幅历史案例', [
        '三个 C 级事件分布在工作面附近。图上的层号是按 170 号孔参考层序投影读出的对应层段。这个案例便于说明怎么看图，层位精度和全期增益另用配对实验检验。']),
    22: ('解释为什么四区与细层只作有边界的表达', [
        '更复杂的四区调整能给后方增加概率，但是无事件日误差可能增加。和之前较强的历史重分区相比，概率评分差值很小，按相同天数查也没有多选对日期。',
        '170 号细层的结果对高程很敏感，参考层界上下动五米，超过四成事件会换层。输出短一些的候选清单仍可以供复核。正文优先讲煤顶高度带。',
        '资料见 experiment_v3/regions/调权时机与活动状态复核.md 和 experiment_v3/strata/结果.md。']),
    23: ('连续沿巷里程和覆盖的几何回放', [
        '图上的预算是两条巷道各自从煤壁交点到端点的单程之和，走到远段必须经过近段。固定的历史率和三视图组合到 275 米时，覆盖了同一走廊内 17 条。原整段排序到 300 米达到这个覆盖。',
        '如果把候选带扩大到巷道两侧各 100 米，275 米覆盖 21 条，分母为 23 条。1208 的旧名义预算也发现选段与连续走法不同。这里给的是图上可达的几何对照，实际通行和省时还依赖现场。',
        '数据见 experiment_v3/road/连续路线实验结论.md。']),
}


def main():
    with ZipFile(SOURCE) as z:
        parts = {name: z.read(name) for name in z.namelist()}
    index = read(parts, 'ppt/presentation.xml')
    relationships = {item.get('Target'): item.get('Id') for item in read(parts, 'ppt/_rels/presentation.xml.rels')}
    assert len(index.find(f'{{{P}}}sldIdLst')) == len(ORDER) == 24
    for file_index, changes in TEXT_EDITS.items():
        slide_path = f'ppt/slides/slide{file_index}.xml'
        doc = read(parts, slide_path)
        for match, replacements in changes:
            replace_shape(doc, match, *replacements)
        parts[slide_path] = dump(doc)
    with ZipFile(HERE / 'authored.pptx') as authored:
        for i, file_index in enumerate(AUTHORED, 1):
            replace_slide(parts, f'ppt/slides/slide{file_index}.xml', authored, i)
    for file_index, (cue, say) in NOTES.items():
        notes(parts, f'ppt/slides/slide{file_index}.xml', {'cue': cue, 'say': say})
    ordered = index.find(f'{{{P}}}sldIdLst')
    id_attr = f'{{{R}}}id'
    elements = {s.get(id_attr): s for s in ordered}
    for s in list(ordered):
        ordered.remove(s)
    for number in ORDER:
        link = relationships[f'slides/slide{number}.xml']
        ordered.append(elements[link])
    parts['ppt/presentation.xml'] = dump(index)
    with ZipFile(HERE / 'candidate.pptx', 'w', ZIP_DEFLATED) as z:
        for name, data in parts.items():
            z.writestr(name, data)
    print('Assembled', len(ORDER), 'slides')


if __name__ == '__main__':
    main()
