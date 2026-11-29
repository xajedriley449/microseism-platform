"""Insert the verified 6306 supplement into a versioned thesis copy."""

from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile

from lxml import etree as ET


WORKSPACE = Path(__file__).resolve().parents[2]
FOLDER = WORKSPACE / "lunwen/6306论文修订"
SOURCE = FOLDER / "基于多视图融合的高能矿震时空概率预测研究_术语与研究综述修订稿.docx"
OUT = FOLDER / "基于多视图融合的高能矿震时空概率预测研究_6306能量补充试验稿.docx"

NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = {"w": NS}
SECTION = "4.7.5　东滩6306次日累计能量场补充试验"
CAPTION = "表4.12　东滩6306严格留后数据上的累计能量评分"
SECTION_MARK = "energy_6306_supplement"
TABLE_MARK = "energy_6306_result_table"

OPENING = (
    "本节在第4.7.4节的同一预测域和严格留后日期上补充评价达标事件的累计能量，目标为次日能量不低于10 000 J的目录事件的原始焦耳数之和。"
    "整域日总量的误差统计包括254个目标日，其中有达标事件105日，共137震。"
    "空间份额用同一批事件、原三维网格和固定物理体积预算评价。"
)
DIAGNOSIS = (
    "首先，以起报前九日的低能及达标事件累计能量投影为输入，独立训练三视图模型并输出日总量和空间能量份额。"
    "该模型的留后日均预测量为117.79 kJ，实测为28.52 kJ。6306训练期日均量为103.69 kJ，单个峰值日贡献了训练日能量平方和的52.8%。"
    "因此改用受极端历史记录影响较小的总量估计，并保留已验证的次数空间份额作为能量分配的起点。"
)
DAILY = (
    "日总量估计先把每条历史达标事件的能量上限设为训练期单震能量的第90百分位（88.86 kJ），再以4个自然日为半衰期对历史日累计量作指数平滑。"
    "训练期采用扩展起点滚动比较，验证期选定方案。评价仍使用未截尾的实测能量。对照取起报前九个自然日的原始日累计能量均值。"
)
SPACE = (
    "空间分配沿用原次数场的归一化体素份额。按训练期单震能量的第50与第85百分位（25.93和64.19 kJ）把达标事件划为三档。"
    "在五个等厚高程带估计各档发生比例，各带加入相当于20个事件的全域档位频率作平滑，再按各档训练期截尾平均能量换算相对强度。分档平均能量的截尾上限取训练期单震能量的第95百分位。"
    "将体素的原次数份额乘以对应相对强度的0.5次幂后重新归一化。校正强度按验证期选择。"
    "日累计能量估计乘以各体素能量份额，得到单位为J的次日体素累计能量估计。"
)
TABLE_ROWS = (
    ("留后评分", "对照", "补充方案", "配对增益的95%区间"),
    ("日总量MAE（kJ/日）", "36.62", "30.19", "[2.61，11.86]"),
    ("日总量RMSE（kJ/日）", "83.50", "80.29", "[1.10，8.09]"),
    ("能量加权格质量NLL", "11.611", "11.543", "[0.034，0.100]"),
    ("1%体积实测能量捕获", "63.75%", "64.37%", "[0.00，1.97]个百分点"),
)
OUTCOME = (
    "表4.12的区间采用14个自然日区块配对重抽。日总量改善主要来自149个零达标日，其MAE由25.33降至15.37 kJ。"
    "105个有达标事件日的MAE由52.64降至51.23 kJ。剔除留后期能量最大的三条事件后，空间能量加权NLL仍改善0.066。"
    "将总量和空间份额合成后，以九日均值与原次数份额的乘积为对照，两场总量同加1 J计算广义KL损失，平均改善11.80 kJ/日，95%区间为[6.16，18.45] kJ/日。"
    "把共同加数改为100或1 000 J，增益区间仍在零以上。"
)
SCOPE = (
    "这是东滩6306既有留后期上的回顾性试验。相对未经截尾的指数平滑基线，日总量MAE的配对区间仍显示改善，RMSE的增益区间跨零。"
    "最高能量日实测752.52 kJ，方案估计11.34 kJ，显示极端日的量级仍难以估计。"
    "石拉乌素1208采用10 000 J阈值，赵楼7303、7304采用5 000 J阈值。三个面的既定留后日期均缺少日总量和空间份额同时改善的证据。"
    "累计能量结果作为6306案例的补充，仍需用包含完整逐震能量和位置的后续资料作独立检验。"
)
SUMMARY = (
    "在6306的补充试验中，截尾历史能量平滑与高程分档校正分别改善了留后日总量误差和空间能量份额评分，为计数场之外的累计能量估计提供了回顾性结果。"
)


def tag(name):
    return f"{{{NS}}}{name}"


def text(node):
    return "".join(node.xpath(".//w:t/text()", namespaces=W))


def local(node, name):
    return node.find(f"w:{name}", W)


def with_text(para, value):
    runs = para.findall("w:r", W)
    sample = next((run for run in runs if local(run, "t") is not None), None)
    for child in list(para):
        if child.tag != tag("pPr"):
            para.remove(child)
    run = ET.SubElement(para, tag("r"))
    props = local(sample, "rPr") if sample is not None else None
    if props is not None:
        run.append(deepcopy(props))
    ET.SubElement(run, tag("t")).text = value
    return para


def paragraph(template, value, mark=None, ident=None):
    target = with_text(deepcopy(template), value)
    if mark:
        start = ET.Element(tag("bookmarkStart"), {tag("id"): str(ident), tag("name"): mark})
        end = ET.Element(tag("bookmarkEnd"), {tag("id"): str(ident)})
        target.insert(1 if local(target, "pPr") is not None else 0, start)
        target.append(end)
    return target


def contents_line(template, value, mark):
    row = deepcopy(template)
    strings = row.xpath(".//w:t", namespaces=W)
    instruction = row.xpath(".//w:instrText", namespaces=W)
    assert len(strings) == 2 and len(instruction) == 1
    strings[0].text = value
    instruction[0].text = f" PAGEREF {mark} \\h "
    return row


def find(body, prefix, style=None):
    for item in body:
        if item.tag != tag("p"):
            continue
        sty = item.find("w:pPr/w:pStyle", W)
        if text(item).startswith(prefix) and (style is None or (sty is not None and sty.get(tag("val")) == style)):
            return item
    raise ValueError(prefix)


def result_table(template):
    table = deepcopy(template)
    rows = table.findall("w:tr", W)
    for row in rows:
        table.remove(row)
    for i, strings in enumerate(TABLE_ROWS):
        row = deepcopy(rows[0 if i == 0 else 1])
        cells = row.findall("w:tc", W)
        assert len(cells) == len(strings)
        for cell, value in zip(cells, strings, strict=True):
            paras = cell.findall("w:p", W)
            assert len(paras) == 1
            with_text(paras[0], value)
        if i == 0:
            properties = local(row, "trPr")
            if properties is None:
                properties = ET.Element(tag("trPr"))
                row.insert(0, properties)
            if local(properties, "tblHeader") is None:
                ET.SubElement(properties, tag("tblHeader"))
        table.append(row)
    return table


def assemble(root):
    body = local(root, "body")
    hold = find(body, "4.8", style="4")
    head = find(body, "4.7.4", style="5")
    toc_section = find(body, "4.8", style="169")
    toc_previous = find(body, "4.7.4", style="169")
    list_table = find(body, "表5.1", style="169")
    list_previous = find(body, "表4.11", style="169")
    caption_template = find(body, "表4.11", style="165")
    table_template = caption_template.getnext()
    text_template = head.getnext()
    final_summary = hold.getnext().getnext()
    assert table_template.tag == tag("tbl") and final_summary.tag == tag("p")
    identifiers = [int(x) for x in root.xpath(".//w:bookmarkStart/@w:id", namespaces=W)]
    names = set(root.xpath(".//w:bookmarkStart/@w:name", namespaces=W))
    assert SECTION_MARK not in names and TABLE_MARK not in names
    section_id = max(identifiers) + 1
    toc_section.addprevious(contents_line(toc_previous, SECTION, SECTION_MARK))
    list_table.addprevious(contents_line(list_previous, CAPTION, TABLE_MARK))
    hold.addprevious(paragraph(head, SECTION, SECTION_MARK, section_id))
    for value in (OPENING, DIAGNOSIS, DAILY, SPACE):
        hold.addprevious(paragraph(text_template, value))
    hold.addprevious(paragraph(caption_template, CAPTION, TABLE_MARK, section_id + 1))
    hold.addprevious(result_table(table_template))
    for value in (OUTCOME, SCOPE):
        hold.addprevious(paragraph(text_template, value))
    final_summary.addnext(paragraph(text_template, SUMMARY))


def main():
    with ZipFile(SOURCE) as original:
        root = ET.fromstring(original.read("word/document.xml"))
        assemble(root)
        document = ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)
        tmp = OUT.with_suffix(".tmp.docx")
        with ZipFile(tmp, "w") as archive:
            for entry in original.infolist():
                archive.writestr(entry, document if entry.filename == "word/document.xml" else original.read(entry))
    tmp.replace(OUT)
    print(OUT)


if __name__ == "__main__":
    main()

