"""Edit the engineering review deck in place in a new PPTX package."""
from pathlib import Path, PurePosixPath
import json
import posixpath
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree as ET

HERE = Path(__file__).resolve().parent
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"
NS = {"a": A, "p": P, "r": R}
REL = f"{{{PR}}}Relationship"


def dump(root):
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)


def read(parts, name):
    return ET.fromstring(parts[name])


def paragraph_replace(root, before, after):
    edited = 0
    for para in root.xpath("//a:p", namespaces=NS):
        runs = para.xpath(".//a:t", namespaces=NS)
        all_text = "".join(node.text or "" for node in runs)
        if before not in all_text:
            continue
        for node in runs:
            if node.text and before in node.text:
                node.text = node.text.replace(before, after, 1)
                break
        else:
            runs[0].text = all_text.replace(before, after, 1)
            for node in runs[1:]:
                node.text = ""
        edited += 1
    if edited != 1:
        raise ValueError(f"Expected one occurrence of {before!r}; found {edited}")


def sldrels(slide):
    return f"ppt/slides/_rels/{PurePosixPath(slide).name}.rels"


def attachment_target(relatives):
    target = PurePosixPath(relatives)
    return posixpath.normpath(posixpath.join("ppt/slides", target)).lstrip("/")


def add_relationship(root, rid, kind, target):
    ET.SubElement(root, REL, Id=rid, Type=f"{R}/{kind}", Target=target)


def replace_slide(parts, slide, authored, item):
    rels_path = sldrels(slide)
    oldrels = read(parts, rels_path)
    refs = {r.get("Type").rsplit("/", 1)[-1]: r.get("Target") for r in oldrels}
    imported_name = f"ppt/slides/slide{item}.xml"
    new = ET.fromstring(authored.read(imported_name))
    new.attrib.pop("showMasterSp", None)
    imported_rels = ET.fromstring(authored.read(sldrels(imported_name)))
    newrels = ET.Element(f"{{{PR}}}Relationships", nsmap={None: PR})
    claimed = {elem.get("Id") for elem in imported_rels}
    for elem in imported_rels:
        kind = elem.get("Type").rsplit("/", 1)[-1]
        rid = elem.get("Id")
        if kind == "slideLayout":
            add_relationship(newrels, rid, kind, refs[kind])
        elif kind == "image":
            source = attachment_target(elem.get("Target"))
            media = f"peer_{PurePosixPath(slide).stem}_{PurePosixPath(source).name}"
            parts[f"ppt/media/{media}"] = authored.read(source)
            add_relationship(newrels, rid, kind, "../media/" + media)
        elif kind != "notesSlide":
            raise ValueError(f"Unrecognized slide relationship {kind}")
    note_id = next(f"rId{i}" for i in range(1, 30) if f"rId{i}" not in claimed)
    add_relationship(newrels, note_id, "notesSlide", refs["notesSlide"])
    parts[slide], parts[rels_path] = dump(new), dump(newrels)


def notes(parts, slide, script):
    links = read(parts, sldrels(slide))
    note = next(r for r in links if r.get("Type").endswith("/notesSlide"))
    name = attachment_target(note.get("Target"))
    doc = read(parts, name)
    body = doc.xpath("//p:sp[.//p:ph[@type='body']]/p:txBody", namespaces=NS)
    if len(body) != 1:
        raise ValueError(f"Unexpected note body count on {name}")
    body = body[0]
    for old in body.findall(f"{{{A}}}p"):
        body.remove(old)
    lines = ["提词  " + script["cue"], *script["say"]]
    for line in lines:
        p = ET.SubElement(body, f"{{{A}}}p")
        run = ET.SubElement(p, f"{{{A}}}r")
        ET.SubElement(run, f"{{{A}}}rPr", lang="zh-CN")
        ET.SubElement(run, f"{{{A}}}t").text = line
    parts[name] = dump(doc)


def crop_legacy_view(root, rels):
    rid = next(r.get("Id") for r in rels if r.get("Target").endswith("/image11.png"))
    pic = root.xpath("//p:pic[.//a:blip[@r:embed=$rid]]", namespaces=NS, rid=rid)
    if len(pic) != 1:
        raise ValueError("Expected one historical browsing screenshot")
    fill = pic[0].find(f"{{{P}}}blipFill")
    crop = fill.find(f"{{{A}}}srcRect")
    if crop is None:
        crop = ET.Element(f"{{{A}}}srcRect")
        fill.insert(1, crop)
    old_top, old_bottom = int(crop.get("t", "0")), int(crop.get("b", "0"))
    new_top = max(old_top, 14300)
    crop.set("t", str(new_top))
    xfrm = pic[0].xpath("./p:spPr/a:xfrm", namespaces=NS)[0]
    off, ext = xfrm.find(f"{{{A}}}off"), xfrm.find(f"{{{A}}}ext")
    old_h = int(ext.get("cy"))
    new_h = round(old_h * (100000-new_top-old_bottom) / (100000-old_top-old_bottom))
    ext.set("cy", str(new_h))
    off.set("y", str(int(off.get("y")) + (old_h-new_h)//2))


COPY = {
  1: [
    ("高能矿震活动时空概率建模研究","面向矿震孕育环境辨识的高能活动时空建模"),
    ("采动与地层信息融合","东滩煤矿 6306 工作面")],
  2: [
    ("研究背景与工程目标","研究问题与工程目标"),
    ("微震事件目录记录了煤岩体活动的时空变化。结合历史震动记录、采动与地层等环境信息，分析工作面邻域高能事件的时空分布规律。在固定次日窗口内，估计事件期望次数及条件空间分布，并通过留后回放检验其对重点关注区域筛选的价值。",
     "工作面下一步推进时，哪些空间在给定的采动和地层条件下更值得关注？用历史达标记录定位已有活动，结合矿图、进尺和钻孔资料描述环境。在固定次日窗口内估计区域活动量与位置概率，再用留后目录核验。"),
    ("东滩煤矿6306工作面；当前研究对象为 E≥10⁴ J 的 C+D 级高能微震。",
     "两图红点为展示范围内的 D 级记录（E ≥ 10⁵ J）。建模样本另按第 3 页的研究域与能量门槛筛选。")],
  4: [
    ("微震活动的多视图与网格化表达","历史活动的多视图表达"),
    ("旧稿sixviews5_2.html表达示例；本页为历史数据展示，当前预测主体采用逐日三空间视图。",
     "六视图用于浏览历史活动。模型用三个逐日空间视图和保留完整坐标的逐震历史场。")],
  5: [
    ("采动与地层信息的构建","采动与地层环境的构建"),
    ("环境信息围绕采动和地层两类组织：采动描述工作面推进位置与活动状态，地层提供事件高程的层位参照。两类信息与微震历史共同描述目标工作面邻域的环境条件。",
     "采动资料描述回采位置、进尺和生产状态，钻孔提供活动高度的层段参照。将这些工程条件与起报前的历史落点对应，描述工作面邻域的活动环境。")],
  6: [
    ("次日高能活动的建模与评价","次日分析的样本与时间口径"),
    ("目标日以 C+D 级目录记录为评价对象。","严格回放用目标日前第 2 日的采动资料，日报实际到达时刻待核。")],
  8: [
    ("以目标日每个体素内的真实事件数 Y(v)构造监督目标：事件落在哪个体素决定空间分布，全域累加决定发生次数。空间与次数来自同一批未来事件，并非两个互不相关的任务。",
     "以目标日 C+D 目录记录构造体素计数 Y(v)。域内计数相加得到当日总次数，有达标记录时再用其体素分配表示位置。"),
    ("目标日真实事件","目标日目录记录"),
    ("预测空间分布 p(v) 与期望次数 μ","条件位置概率 p(v) 与期望次数 μ"),
    ("预测目标的期望","体素期望次数")],
  10: [("评价期139条C+D，seed42/43/44均值；P与N的输入和容量共同变化，结果对应整体策略。",
        "139 条 C+D，三种子均值。目标日采动实绩代理计划，P 与 N 的输入及模型容量同时变化。")],
  12: [("预测质量","模型概率质量")],
  15: [("双视图与三视图的直接解码对照","早期双视图与三视图的直接解码对照")],
  16: [
    ("当天仅发生 1 个 D 级事件，在 XY、XZ、YZ 三个投影上均落入全域 5% 面积关注区。",
     "当日目录记录 1 条 D 级事件，其三个投影分别落入各自的 5% 面积关注区。"),
    ("事件高程为 −571.55 m，对应 L08 细粒砂岩。沿 X 轴，事件坐标比当日回采线小约 74 m。",
     "目录 Z 为 −571.55 m。按 170 号孔参考层序投影对应 L08。沿 X 轴距回采线约 74 m。")],
  17: [("与 170 号孔参考层序对照，其中 2 个事件对应 L09 泥岩，1 个对应 L11 中粒砂岩。",
        "按 170 号孔参考层序水平投影，两条记录对应 L09 参考层段，一条对应 L11。")],
  18: [("根据 6306 工作面以往的 C+D 事件次数预测次日次数，历史记录的权重每隔 2 天减半。",
        "用 6306 的历史 C+D 目录计数估计次日活动量，历史记录的权重每隔 2 天减半。")],
  19: [
    ("根据前一日及更早的记录预测次日 C+D 事件次数。灰柱表示实测次数，紫线表示指数加权预测。",
     "用前一日及更早的目录估计次日 C+D 期望次数。灰柱为目录计数，紫线为指数加权估计。"),
    ("6 月 9 日实测发生 3 次。6 月 10 日的指数加权预测升至 1.42 次，近 9 日均值为 1.00 次。",
     "6 月 9 日目录记录 3 条。6 月 10 日的指数加权估计为 1.42 次，近 9 日均值为 1.00 次。")],
}


def main():
    with ZipFile(HERE / "source.pptx") as original:
        parts = {name: original.read(name) for name in original.namelist()}
    ids = read(parts, "ppt/presentation.xml").find(f"{{{P}}}sldIdLst")
    relmap = {rel.get("Id"): rel.get("Target") for rel in read(parts, "ppt/_rels/presentation.xml.rels")}
    ordered = [posixpath.normpath(posixpath.join("ppt", relmap[node.get(f"{{{R}}}id")])).lstrip("/") for node in ids]
    if len(ordered) != 24:
        raise ValueError("Source deck is not the confirmed 24-slide version")
    with ZipFile(HERE / "authored.pptx") as authored:
        for i, index in enumerate((3, 7, 9, 14, 23), 1):
            replace_slide(parts, ordered[index-1], authored, i)
    for number, edits in COPY.items():
        name = ordered[number-1]
        root = read(parts, name)
        for before, after in edits:
            paragraph_replace(root, before, after)
        if number == 4:
            crop_legacy_view(root, read(parts, sldrels(name)))
        parts[name] = dump(root)
    script = json.loads((HERE / "script_content.json").read_text(encoding="utf-8-sig"))
    for number, (slide, speech) in enumerate(zip(ordered, script["slides"], strict=True), 1):
        if number != speech["n"]:
            raise ValueError("Lecture script and presentation ordering do not match")
        notes(parts, slide, speech)
    with ZipFile(HERE / "candidate.pptx", "w", ZIP_DEFLATED) as out:
        for name, data in parts.items():
            out.writestr(name,data)


if __name__ == "__main__":
    main()

