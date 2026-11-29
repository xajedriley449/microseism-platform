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



