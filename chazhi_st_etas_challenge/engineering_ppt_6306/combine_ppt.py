"""Graft the authored engineering slides into a copy of the original presentation."""
from copy import deepcopy
from pathlib import Path, PurePosixPath
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import json
import posixpath
import re
import sys

from lxml import etree as ET
from openpyxl import load_workbook

BUILD = Path(__file__).resolve().parent
P = "http://schemas.openxmlformats.org/presentationml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
NS = {"a": A, "p": P, "r": R, "pr": PR}
REL = f"{{{PR}}}Relationship"


def dump(root):
    return ET.tostring(root, encoding="UTF-8", xml_declaration=True, standalone=True)


def part(part_name):
    return ET.fromstring(original[part_name])


def append_relationship(root, id, kind, target):
    ET.SubElement(root, REL, Id=id, Type=f"{R}/{kind}", Target=target)


def update_any_text(original_content, phrase, new_text):
    edited = 0
    for paragraph in original_content.xpath("//a:p", namespaces=NS):
        texts = paragraph.xpath(".//a:t", namespaces=NS)
        combined = "".join(node.text or "" for node in texts)
        if phrase in combined:
            # Preserve individual rich-text runs where the old string lies within one run.
            replaced = False
            for node in texts:
                if node.text is not None and phrase in node.text:
                    node.text = node.text.replace(phrase, new_text, 1)
                    replaced = True
                    break
            if not replaced:
                texts[0].text = combined.replace(phrase, new_text, 1)
                for node in texts[1:]:
                    node.text = ""
            edited += 1
    if edited != 1:
        raise ValueError(f"Expected one string replacement, found {edited}: {phrase}")


def set_notes_body(root, notes):
    body = root.xpath("//p:sp[.//p:ph[@type='body']]/p:txBody", namespaces=NS)
    if len(body) != 1:
        raise ValueError("Missing notes body placeholder")
    body = body[0]
    for child in body.findall(f"{{{A}}}p"):
        body.remove(child)
    for line in notes:
        par = ET.SubElement(body, f"{{{A}}}p")
        run = ET.SubElement(par, f"{{{A}}}r")
        ET.SubElement(run, f"{{{A}}}rPr", lang="zh-CN")
        ET.SubElement(run, f"{{{A}}}t").text = line


def update_slide6(changes):
    old = part("ppt/slides/slide6.xml")
    update_any_text(old, "历史活动输入与次日预测目标按时间顺序对应", "历史微震输入和目标日评价的时间划分")
    update_any_text(old, "来源：论文第二版预测协议。", "目标日以 C+D 级目录记录为评价对象。")
    update_any_text(old, "102 < E < 10³ J", "E < 10³ J")
    image = old.xpath("//p:pic", namespaces=NS)[0]
    crop = image.xpath(".//a:srcRect", namespaces=NS)
    for element in crop:
        element.getparent().remove(element)
    coords = image.xpath("./p:spPr/a:xfrm", namespaces=NS)[0]
    off = coords.find(f"{{{A}}}off")
    ext = coords.find(f"{{{A}}}ext")
    # Fit the new compact timeline within the old picture area, approximately centred vertically.
    x0, y0, width, height = (int(off.get("x")), int(off.get("y")), int(ext.get("cx")), int(ext.get("cy")))
    new_height = round(width * 729 / 1784)
    assert new_height <= height
    off.set("y", str(y0 + (height-new_height)//2))
    ext.set("cy", str(new_height))
    changes["ppt/slides/slide6.xml"] = dump(old)
    rels = part("ppt/slides/_rels/slide6.xml.rels")
    rid = image.xpath(".//a:blip", namespaces=NS)[0].get(f"{{{R}}}embed")
    media = next(e for e in rels if e.get("Id") == rid)
    media.set("Target", "../media/eng_nine_daily_frames.png")
    changes["ppt/slides/_rels/slide6.xml.rels"] = dump(rels)
    changes["ppt/media/eng_nine_daily_frames.png"] = (BUILD / "nine_daily_frames.png").read_bytes()
    note = part("ppt/notesSlides/notesSlide6.xml")
    set_notes_body(note, ["历史微震目录取目标日前 9 个自然日，每天一帧，分别形成 XY、XZ、YZ 计数图。",
                         "目标日的 C+D 级目录记录用于标签和评价。工程验证采用 D−2 回采线回放口径。"])
    changes["ppt/notesSlides/notesSlide6.xml"] = dump(note)


def section_slides(changes, inserts, messages):
    types = part("[Content_Types].xml")
    presentations = part("ppt/presentation.xml")
    main_rels = part("ppt/_rels/presentation.xml.rels")
    slide_list = presentations.find(f"{{{P}}}sldIdLst")
    assert len(slide_list) == 21
    next_slideid = max(int(node.get("id")) for node in slide_list) + 1
    next_rid = max(int(node.get("Id")[3:]) for node in main_rels if re.fullmatch(r"rId\d+", node.get("Id"))) + 1
    for n, actual_slide in enumerate([20, 22, 23, 24], 1):
        authored = f"ppt/slides/slide{n}.xml"
        this = ET.fromstring(inserts.read(authored))
        this.attrib.pop("showMasterSp", None)
        extrels = ET.fromstring(inserts.read(f"ppt/slides/_rels/slide{n}.xml.rels"))
        rels = ET.Element(f"{{{PR}}}Relationships", nsmap={None: PR})
        slide_props = {x.get("Id") for x in extrels}
        empty_id = 1
        for ext in extrels:
            rid = ext.get("Id")
            kind = ext.get("Type").rsplit("/", 1)[-1]
            if kind == "slideLayout":
                append_relationship(rels, rid, kind, "../slideLayouts/slideLayout4.xml")
            elif kind == "image":
                src = posixpath.normpath(posixpath.join("ppt/slides", ext.get("Target"))).lstrip("/")
                media = f"engineering_{actual_slide}_{PurePosixPath(src).name}"
                changes[f"ppt/media/{media}"] = inserts.read(src)
                ext_name = PurePosixPath(src).suffix.lstrip(".").lower()
                if not any(e.get("Extension") == ext_name for e in types):
                    raise ValueError(f"Original deck has no content type for {ext_name}")
                append_relationship(rels, rid, kind, f"../media/{media}")
            elif kind != "notesSlide":
                raise ValueError(f"Unrecognized authoring relationship {kind}")
        while f"rId{empty_id}" in slide_props:
            empty_id += 1
        append_relationship(rels, f"rId{empty_id}", "notesSlide", f"../notesSlides/notesSlide{actual_slide}.xml")
        changes[f"ppt/slides/slide{actual_slide}.xml"] = dump(this)
        changes[f"ppt/slides/_rels/slide{actual_slide}.xml.rels"] = dump(rels)

        note = deepcopy(part("ppt/notesSlides/notesSlide20.xml"))
        set_notes_body(note, messages[n-1])
        changes[f"ppt/notesSlides/notesSlide{actual_slide}.xml"] = dump(note)
        note_rels = part("ppt/notesSlides/_rels/notesSlide20.xml.rels")
        for rn in note_rels:
            if rn.get("Type").endswith("/slide"):
                rn.set("Target", f"../slides/slide{actual_slide}.xml")
        changes[f"ppt/notesSlides/_rels/notesSlide{actual_slide}.xml.rels"] = dump(note_rels)

        if n == 1:
            continue
        for name, ntype in [(f"/ppt/slides/slide{actual_slide}.xml", "slide"),
                            (f"/ppt/notesSlides/notesSlide{actual_slide}.xml", "notesSlide")]:
            ET.SubElement(types, f"{{{CT}}}Override", PartName=name,
                          ContentType=f"application/vnd.openxmlformats-officedocument.presentationml.{ntype}+xml")
        link_id = f"rId{next_rid+n-2}"
        append_relationship(main_rels, link_id, "slide", f"slides/slide{actual_slide}.xml")
        add_sld = ET.Element(f"{{{P}}}sldId", id=str(next_slideid+n-2), attrib={f"{{{R}}}id": link_id})
        slide_list.insert(19+n-1, add_sld)
    assert len(slide_list) == 24
    changes["[Content_Types].xml"] = dump(types)
    changes["ppt/presentation.xml"] = dump(presentations)
    changes["ppt/_rels/presentation.xml.rels"] = dump(main_rels)
    app = part("docProps/app.xml")
    slide_counts = app.xpath("//*[local-name()='Slides']")
    if slide_counts:
        slide_counts[0].text = "24"
        changes["docProps/app.xml"] = dump(app)



def fix_legacy_chart_series_titles(changes):
    # The source WPS chart parts place title literals in c:f. Bind them to their
    # existing, identical title cells without changing the embedded workbooks.
    c = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"
    for i in range(1, 9):
        chart_path = f"ppt/charts/chart{i}.xml"
        chart = part(chart_path)
        workbook = load_workbook(BytesIO(original[f"ppt/embeddings/Workbook{i}.xlsx"]), read_only=True, data_only=True)
        changed = False
        for series in chart.iter(c + "ser"):
            title = series.find(f"{c}tx/{c}strRef")
            if title is None:
                continue
            formula = title.find(c + "f")
            cached_title = title.findtext(f"{c}strCache/{c}pt/{c}v")
            if "!" in formula.text:
                continue
            values = series.findtext(f"{c}val/{c}numRef/{c}f")
            sheet, cells = values.rsplit("!", 1)
            name = sheet.strip("'")
            column = re.fullmatch(r"\$([A-Z]+)\$2", cells.split(":")[0]).group(1)
            if workbook[name][column + "1"].value != cached_title:
                raise ValueError(f"Chart {i} series title and workbook header differ")
            formula.text = f"{sheet}!${column}$1"
            changed = True
        if changed:
            changes[chart_path] = dump(chart)
        workbook.close()


def main(original_path, authored_path, final_path):
    global original
    with ZipFile(original_path) as zf:
        original = {name: zf.read(name) for name in zf.namelist()}
    changes = {}
    update_slide6(changes)
    fix_legacy_chart_series_titles(changes)
    slide7 = part("ppt/slides/slide7.xml")
    update_any_text(slide7, "易发区", "条件位置概率")
    update_any_text(slide7, "预测折线", "期望次数曲线")
    changes["ppt/slides/slide7.xml"] = dump(slide7)
    slide9 = part("ppt/slides/slide9.xml")
    update_any_text(slide9, "次数分支 C", "早期次数分支 C")
    changes["ppt/slides/slide9.xml"] = dump(slide9)
    slide16 = part("ppt/slides/slide16.xml")
    update_any_text(slide16, "6 月 5 日：三个投影均圈中同一 D 级事件", "6 月 5 日回放中的 D 级目录事件")
    changes["ppt/slides/slide16.xml"] = dump(slide16)

    messages = json.loads((BUILD / "slide_content.json").read_text(encoding="utf-8-sig"))
    with ZipFile(authored_path) as ins:
        section_slides(changes, ins, [s["notes"] for s in messages])
    original.update(changes)
    with ZipFile(final_path, mode="w", compression=ZIP_DEFLATED) as out:
        for name, data in original.items():
            out.writestr(name, data)


if __name__ == "__main__":
    main(*sys.argv[1:])


