from pathlib import Path
import re
from zipfile import ZipFile

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree


root = Path(__file__).resolve().parent
build = root / "full_main_build"
build.mkdir(exist_ok=True)
deck = build / "candidate.pptx"
stem = "原培轩_组会汇报_环境辨识与工程表达_主讲修订版"
slide_pattern = r"^## (\d\d) (.+)\n"
fields = re.split(slide_pattern, (root / "talk_main_text.txt").read_text(encoding="utf-8"), flags=re.M)
slides = [(int(i), label, body.strip().splitlines()) for i, label, body in zip(fields[1::3], fields[2::3], fields[3::3])]

# Read in the on-screen PPT order, independently of its physical slide filenames.
namespaces = {
    "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
}
with ZipFile(deck) as package:
    relationship_xml = etree.fromstring(package.read("ppt/_rels/presentation.xml.rels"))
    targets = {item.get("Id"): item.get("Target") for item in relationship_xml}
    presentation = etree.fromstring(package.read("ppt/presentation.xml"))
    slide_ids = presentation.xpath("./p:sldIdLst/p:sldId", namespaces=namespaces)
    assert [index for index, _, _ in slides] == list(range(1, len(slide_ids) + 1))
    for (index, label, _), slide_id in zip(slides, slide_ids):
        path = targets[slide_id.get(f"{{{namespaces['r']}}}id")]
        slide_xml = etree.fromstring(package.read(f"ppt/{path}"))
        original_runs = slide_xml.xpath("./p:cSld/p:spTree/p:sp[1]//a:t/text()", namespaces=namespaces)
        assert "".join(label.split()) == "".join("".join(original_runs).split()), (index, label, original_runs)


doc = Document()
doc.core_properties.title = "矿震孕育环境辨识组会汇报逐页演讲稿"
doc.core_properties.subject = "东滩煤矿6306工作面 22页主讲"
doc.core_properties.author = "原培轩"
doc.core_properties.language = "zh-CN"
section = doc.sections[0]
section.page_width, section.page_height = Cm(21), Cm(29.7)
section.top_margin, section.bottom_margin = Cm(1.85), Cm(1.7)
section.left_margin, section.right_margin = Cm(2.1), Cm(2.1)
section.header_distance, section.footer_distance = Cm(0.8), Cm(0.8)


def configure_style(style, size, bold, line, before=0, after=0, keep_next=False):
    style.font.name = "Calibri"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = False
    style.font.color.rgb = RGBColor.from_string("000000")
    fonts = style.element.get_or_add_rPr().rFonts
    for attribute in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn(f"w:{attribute}"), None)
    fonts.set(qn("w:eastAsia"), "微软雅黑")
    style.element.get_or_add_rPr().append(OxmlElement("w:lang"))
    style.element.get_or_add_rPr().find(qn("w:lang")).set(qn("w:eastAsia"), "zh-CN")
    p = style.paragraph_format
    p.line_spacing = Pt(line)
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    p.keep_with_next = keep_next
    p.widow_control = True


configure_style(doc.styles["Normal"], 12.5, False, 20, after=4)
configure_style(doc.styles["Title"], 22, True, 32, after=5, keep_next=True)
configure_style(doc.styles["Heading 1"], 15, True, 22, before=8, after=4, keep_next=True)
configure_style(doc.styles["Header"], 9, False, 13)
configure_style(doc.styles["Footer"], 9, False, 13)
intro = doc.styles.add_style("使用说明", WD_STYLE_TYPE.PARAGRAPH)
configure_style(intro, 11.5, False, 19, after=5)
for item in tuple(doc.styles["Title"].element.get_or_add_pPr()):
    if item.tag == qn("w:pBdr"):
        doc.styles["Title"].element.get_or_add_pPr().remove(item)

header = section.header.paragraphs[0]
header.text = "东滩煤矿 6306 工作面    组会汇报"
footer = section.footer.paragraphs[0]
footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
footer.add_run("讲稿  ")
page_field = OxmlElement("w:fldSimple")
page_field.set(qn("w:instr"), "PAGE")
footer._p.append(page_field)

doc.add_paragraph("矿震孕育环境辨识组会汇报逐页演讲稿", style="Title")
doc.add_paragraph("原培轩    对应环境辨识与工程表达主讲版", style=intro)

for index, label, paragraphs in slides:
    heading = doc.add_paragraph(f"第 {index:02d} 页  {label}", style="Heading 1")
    if index in (6, 11, 16):
        heading.paragraph_format.page_break_before = True
    for paragraph in paragraphs:
        doc.add_paragraph(paragraph)

path = build / f"{stem}_逐页演讲稿.docx"
doc.save(path)
main_chars = sum(len(part) for _, _, paragraphs in slides for part in paragraphs)
print(f"Slides checked: {len(slides)}. Main talk characters: {main_chars}.")
print(path)
