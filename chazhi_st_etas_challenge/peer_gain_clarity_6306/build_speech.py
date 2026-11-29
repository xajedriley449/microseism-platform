from pathlib import Path
import json

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

build = Path(__file__).resolve().parent
payload = json.loads((build / "script_content.json").read_text(encoding="utf-8-sig"))
doc = Document()
doc.core_properties.title = "矿震孕育环境辨识组会讲稿"
doc.core_properties.subject = "6306工作面 24页逐页口语讲稿与工程复核备答"

section = doc.sections[0]
section.page_width = Cm(21)
section.page_height = Cm(29.7)
section.top_margin = Cm(2)
section.bottom_margin = Cm(1.9)
section.left_margin = Cm(2.05)
section.right_margin = Cm(2.05)
section.footer_distance = Cm(0.9)

def choose_font(style, cjk, latin, size, color="000000", bold=False):
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    fonts = style.element.get_or_add_rPr().rFonts
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        fonts.attrib.pop(qn("w:" + key), None)
    fonts.set(qn("w:eastAsia"), cjk)
    fonts.set(qn("w:cs"), latin)

def spacing(style, before, after, line_pt, together=False, next_line=False):
    p = style.paragraph_format
    p.space_before = Pt(before)
    p.space_after = Pt(after)
    p.line_spacing = Pt(line_pt)
    p.keep_together = together
    p.keep_with_next = next_line

normal = doc.styles["Normal"]
choose_font(normal, "微软雅黑", "Calibri", 12.5)
spacing(normal, 0, 6, 20)
title = doc.styles["Title"]
choose_font(title, "微软雅黑", "Calibri", 21, bold=True)
spacing(title, 0, 10, 31, together=True, next_line=True)
for item in tuple(title.element.get_or_add_pPr()):
    if item.tag == qn("w:pBdr"):
        title.element.get_or_add_pPr().remove(item)

h1 = doc.styles["Heading 1"]
choose_font(h1, "微软雅黑", "Calibri", 15, bold=True)
spacing(h1, 11, 4, 23, together=True, next_line=True)

h2 = doc.styles["Heading 2"]
choose_font(h2, "微软雅黑", "Calibri", 12.5, bold=True)
spacing(h2, 10, 3, 19, together=True, next_line=True)

cue = doc.styles.add_style("Presenter cue", WD_STYLE_TYPE.PARAGRAPH)
choose_font(cue, "微软雅黑", "Calibri", 10.5, "424951")
spacing(cue, 0, 5, 16, together=True, next_line=True)

intro = doc.styles.add_style("Rehearsal opening", WD_STYLE_TYPE.PARAGRAPH)
choose_font(intro, "微软雅黑", "Calibri", 11.5, "262626")
spacing(intro, 0, 8, 18, together=True)

answer = doc.styles.add_style("Talk question answer", WD_STYLE_TYPE.PARAGRAPH)
choose_font(answer, "微软雅黑", "Calibri", 11.5)
spacing(answer, 0, 5, 18.2, together=True)

foot = doc.styles["Footer"]
choose_font(foot, "微软雅黑", "Calibri", 9.5, "505760")
spacing(foot, 0, 0, 14)
f = section.footer.paragraphs[0]
f.style = foot
f.alignment = WD_ALIGN_PARAGRAPH.CENTER
f.add_run("讲稿  ")
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
f._p.append(field)

def text_with_label(label, words, style):
    paragraph = doc.add_paragraph(style=style)
    paragraph.add_run(label + "  ").bold = True
    paragraph.add_run(words)
    return paragraph

doc.add_paragraph("矿震孕育环境辨识组会讲稿", style=title)
doc.add_paragraph("东滩煤矿 6306 工作面  ·  对应 24 页组会汇报  ·  口播约 18 分钟", style=intro)
text_with_label("先记住主线", "交代筛选标准，用历史落点联结采动和地层，讨论接下来值得复核的区域，再用留后目录核对。每页的「提词」供自己看，下面的正文可以直接念。", intro)

for slide in payload["slides"]:
    n = slide["n"]
    if n in (4, 7, 10, 13, 16, 19, 22):
        doc.add_page_break()
    doc.add_paragraph(f"PPT 第 {n:02d} 页  {slide['t']}", style=h1)
    text_with_label("提词", slide["cue"], cue)
    for words in slide["say"]:
        doc.add_paragraph(words)

doc.add_page_break()
doc.add_paragraph("备答与上台前自查", style=title)
for question, explanation in payload["faq"]:
    doc.add_paragraph(question, style=h2)
    doc.add_paragraph(explanation, style=answer)
doc.add_page_break()
doc.add_paragraph("工程结果备答", style=title)
for question, explanation in payload["engineeringFaq"]:
    doc.add_paragraph(question, style=h2)
    doc.add_paragraph(explanation, style=answer)
doc.add_paragraph("上台前对照第 6 页和第 9 页", style=h2)
doc.add_paragraph("第 6 页按目标日前九日逐日输入讲。第 9 页按次数误差、实际落点评分与关注区覆盖三项回验讲，工程复核中的共同日总次数来自论文锁定的次数参照。", style=answer)
doc.save(build / "engineering_speech_candidate.docx")


