"""Update the main-talk slides and prune the removed appendix from the source package."""
from collections import deque
from pathlib import Path
import posixpath
import re
from urllib.parse import unquote
from zipfile import ZipFile, ZIP_DEFLATED

from lxml import etree
from assemble import HERE, NS, R, dump, notes, read, replace_shape, replace_slide
from package_helpers import paragraph_replace


source = Path("E:/bye/实验记录/23/原培轩_组会汇报_环境辨识与工程表达_更新版.pptx")
build = HERE.parent / "full_main_build"
output = build / "candidate.pptx"
talk = (HERE.parent / "talk_main_text.txt").read_text(encoding="utf-8")
fields = re.split(r"^## (\d\d) (.+)\n", talk, flags=re.M)
spoken = [(int(n), title, body.strip().splitlines()) for n, title, body in
          zip(fields[1::3], fields[2::3], fields[3::3])]
assert [n for n, _, _ in spoken] == list(range(1, 23))
assert "备用" not in talk

with ZipFile(source) as archive:
    parts = {item: archive.read(item) for item in archive.namelist()}


def reachable(package):
    found = {"_rels/.rels"}
    work = deque([("", "_rels/.rels")])
    while work:
        directory, rels = work.popleft()
        for relationship in read(package, rels):
            if relationship.get("TargetMode") == "External":
                continue
            target = unquote(relationship.get("Target").split("#", 1)[0])
            if target.startswith("/"):
                target = target.lstrip("/")
            else:
                target = posixpath.normpath(posixpath.join(directory, target))
            if target in found:
                continue
            assert target in package, target
            found.add(target)
            parent, name = posixpath.split(target)
            next_rels = posixpath.join(parent, "_rels", name + ".rels")
            if next_rels in package:
                found.add(next_rels)
                work.append((parent, next_rels))
    return found


old_reachable = reachable(parts)
presentation_path = "ppt/presentation.xml"
rels_path = "ppt/_rels/presentation.xml.rels"
presentation = read(parts, presentation_path)
rels = read(parts, rels_path)
slide_list = presentation.find("p:sldIdLst", namespaces=NS)
old_items = list(slide_list)
new_order = [*range(1, 14), 21, 14, 15, 16, 22, 17, 18, 19, 20]
slide_id_at = {n: elem.get(f"{{{R}}}id") for n, elem in enumerate(old_items, 1)}
target_at = {elem.get("Id"): "ppt/" + elem.get("Target") for elem in rels}
new_paths = [target_at[slide_id_at[number]] for number in new_order]
for elem in old_items:
    slide_list.remove(elem)
for number in new_order:
    slide_list.append(old_items[number - 1])
removed = {slide_id_at[number] for number in range(1, len(old_items) + 1) if number not in new_order}
for elem in list(rels):
    if elem.get("Id") in removed:
        rels.remove(elem)
parts[presentation_path] = dump(presentation)
parts[rels_path] = dump(rels)

edits = {
    2: [
        ("回采继续推进时", "回采继续推进时，工作面周边哪些区域值得优先核查？结合历史落点、采动和地层条件，估计次日矿震活动量及区域分布，并用较晚日期的记录检验。"),
    ],
    3: [
        ("C+D 研究样本", "C+D 矿震研究样本"),
        ("A+B 描述历史背景。", "历史输入按万焦分组，C+D 用于目标日评价。"),
        ("E ≥ 10⁴ J 用于选取", "E ≥ 10⁴ J 为本研究的矿震样本筛选阈值。源目录未逐条标注震源类型。"),
    ],
    6: [
        ("严格回放用目标日前第", "分级下限暂定一百焦。域内有一百零七条低于下限，暂列疑似噪声待核。既有回放含这类历史输入。"),
        ("输入取目标日前 9 个自然日", 
         "输入取目标日前 9 个自然日。保留逐震 XYZ，按低能与高能两组生成 XY、XZ、YZ 逐日计数图。采动按目标日前两日的台账处理。",
         "目标日以域内 E ≥ 10⁴ J 的 C+D 级矿震研究样本作标签，估计日活动量和有事件时的位置概率。"),
    ],
    7: [
        ("将起报前的活动", "用历史落点、采动和地层条件辨识矿震孕育环境，估计次日的区域活动量和位置概率。"),
    ],
    14: [
        ("备用  早期双视图", "早期双视图与三视图的直接解码对照"),
        ("三视图T在评价期", "两个模型分别用双视图和三视图直接生成三维分布。在同一批评价记录上，比较实际落点的密度评分和固定体积内的覆盖。"),
        ("21", "14"),
    ],
    15: [
        ("主对照见下一页。", "评价沿用同一三维研究域和体素网格。"),
        ("14", "15"),
    ],
    16: [("15", "16")],
    17: [
        ("6 月 5 日回放中的 D 级", "6 月 5 日单个 D 级事件的三视图"),
        ("2023 年固定日期案例。", "历史读图案例，使用早期冻结 T 模型。回采线由 CAD 与进尺重建，层界按 170 号孔水平投影。"),
        ("16", "17"),
    ],
    18: [
        ("备用  6 月 9 日", "6 月 9 日同日三个 C 级事件的三视图"),
        ("当天 3 个 C 级事件", "当天记录 3 条 C 级矿震研究样本，目录高程为 −601.35 至 −579.34 m。"),
        ("按 170 号孔参考层序水平投影", "三张视图显示同一批落点。按 170 号孔参考层序，2 条对应 L09，1 条对应 L11。"),
        ("2023 年固定日期案例。", "历史读图案例，使用早期冻结 T 模型。层界按 170 号孔水平投影，参考层段供核查。"),
        ("22", "18"),
    ],
    19: [("17", "19")],
}
for number, changes in edits.items():
    slide_path = new_paths[number - 1]
    page = read(parts, slide_path)
    for prefix, *replacement in changes:
        replace_shape(page, prefix, *replacement)
    if number == 6:
        paragraph_replace(page, "E < 10³ J", "10² ≤ E < 10³ J")
        assert page.xpath(".//a:tbl//a:tc//a:t[contains(.,'10²')]", namespaces=NS)
        foot = page.xpath("./p:cSld/p:spTree/p:sp[.//a:t[starts-with(., '分级下限暂定')]]", namespaces=NS)[0]
        off = foot.find("p:spPr/a:xfrm/a:off", NS)
        off.set("x", str(52 * 9525))
        off.set("y", str(687 * 9525))
        foot.find("p:spPr/a:xfrm/a:ext", NS).set("cy", str(23 * 9525))
        for properties in foot.xpath(".//a:rPr | .//a:defRPr | .//a:endParaRPr", namespaces=NS):
            properties.set("sz", "1150")
            rgb = properties.find("a:solidFill/a:srgbClr", NS)
            if rgb is not None:
                rgb.set("val", "354C5C")
    parts[slide_path] = dump(page)
with ZipFile(build / "authored.pptx") as authored:
    for artwork, slide_path in enumerate(new_paths[19:21], 1):
        replace_slide(parts, slide_path, authored, artwork)

notes_sources = {
    14: "数据见 chazhi_6306_new6/results/new6_research_story_ppt_ready_v1/results_for_ppt.csv。",
    16: "数据见 trained_optimization/6306/extended/evaluation_pairs.csv。",
    19: "数据见 trained_optimization/results/count_forecasts.csv 和 experiment_v3/count/6306/evaluation.json。",
    20: "数据见 strata/coal_evaluation_summary.json、experiment_v3/regions/调权时机与活动状态复核.md 和 experiment_v3/strata/结果.md。",
}
for (n, title, paragraphs), slide_path in zip(spoken, new_paths):
    slide = read(parts, slide_path)
    title_runs = slide.xpath("./p:cSld/p:spTree/p:sp[1]//a:t/text()", namespaces=NS)
    assert "".join("".join(title_runs).split()) == "".join(title.split()), (n, title)
    assert "备用" not in "".join(slide.xpath("//a:t/text()", namespaces=NS)), n
    cite = [notes_sources[n]] if n in notes_sources else []
    notes(parts, slide_path, {"cue": title, "say": [*paragraphs, *cite]})

new_reachable = reachable(parts)
discarded = old_reachable - new_reachable
for name in discarded:
    parts.pop(name)
types = read(parts, "[Content_Types].xml")
for elem in list(types):
    if elem.get("PartName", "").lstrip("/") in discarded:
        types.remove(elem)
parts["[Content_Types].xml"] = dump(types)

app_path = "docProps/app.xml"
app = read(parts, app_path)
ap = {"ep": app.nsmap[None], "vt": app.nsmap["vt"]}
app.find("ep:Slides", ap).text = str(len(spoken))
titles = app.find("ep:TitlesOfParts/vt:vector", ap)
heading_counts = app.xpath("./ep:HeadingPairs/vt:vector/vt:variant/vt:i4", namespaces=ap)
slide_titles_start = sum(int(elem.text) for elem in heading_counts[:-1])
for elem in list(titles)[slide_titles_start:]:
    titles.remove(elem)
for _, title, _ in spoken:
    etree.SubElement(titles, f"{{{ap['vt']}}}lpstr").text = title
titles.set("size", str(len(titles)))
heading_counts[-1].text = str(len(spoken))
parts[app_path] = dump(app)

assert len([name for name in parts if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]) == len(spoken)
assert all(not Path(name).is_absolute() for name in parts)
with ZipFile(output, "w", ZIP_DEFLATED) as archive:
    for name, data in parts.items():
        archive.writestr(name, data)
print(f"Composed {len(spoken)} slides. Pruned {len(discarded)} unused package parts.")
