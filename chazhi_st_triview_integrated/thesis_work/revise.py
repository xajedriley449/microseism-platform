from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
from pathlib import Path
import re

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt


ROOT = Path(__file__).resolve().parents[2]
THESIS = ROOT / "lunwen/6306论文修订"
PREFIX = "基于多视图融合的高能矿震时空分布预测研究"
SOURCE = THESIS / (PREFIX + "_模型原理与文献完善稿.docx")
OUTPUT = THESIS / (PREFIX + "_逐震参考场融合稿.docx")
PROJECT = ROOT / "chazhi_st_triview_integrated"


def replace_text(paragraph, value):
    """Replace prose while retaining paragraph styling, bookmarks, and first-run typography."""
    if paragraph._p.xpath('.//w:drawing | .//m:oMath'):
        raise ValueError(f"Attempted to replace illustrated or mathematical paragraph: {paragraph.text}")
    if not paragraph.runs:
        paragraph.add_run(value)
        return
    paragraph.runs[0].text = value
    for run in paragraph.runs[1:]:
        run.text = ""


def front_label(paragraph, text):
    """Change only the front matter title run, retaining the PAGEREF field."""
    first = paragraph._p.xpath("./w:r/w:t")[0]
    first.text = text


def bookmark(paragraph, name, ids):
    ids[0] += 1
    start, end = OxmlElement("w:bookmarkStart"), OxmlElement("w:bookmarkEnd")
    start.set(qn("w:name"), name)
    for node in (start, end):
        node.set(qn("w:id"), str(ids[0]))
    element = paragraph._p
    element.insert(1 if element.pPr is not None else 0, start)
    element.append(end)


def front_entry(anchor, template, label, target):
    p = anchor.insert_paragraph_before()
    if template._p.pPr is not None:
        p._p.insert(0, deepcopy(template._p.pPr))
    p.add_run(label)
    p.add_run().add_tab()
    for name, value in (("begin", None), ("instruction", f" PAGEREF {target} \\h "),
                        ("separate", None), ("cached", "1"), ("end", None)):
        r = p.add_run()
        if name == "cached":
            r.text = value
            continue
        node = OxmlElement("w:instrText" if name == "instruction" else "w:fldChar")
        if name == "instruction":
            node.set(qn("xml:space"), "preserve")
            node.text = value
        else:
            node.set(qn("w:fldCharType"), name)
        r._r.append(node)


def before(anchor, value, style="Normal"):
    return anchor.insert_paragraph_before(value, style)


def add_heading(anchor, text, nav_anchor, nav_template, name, ids):
    heading = before(anchor, text, "Heading 3")
    bookmark(heading, name, ids)
    front_entry(nav_anchor, nav_template, text, name)


def picture(anchor, path, caption, ids, nav_anchor, nav_template, name):
    p = before(anchor, "")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True
    drawing = p.add_run().add_picture(str(path), width=Cm(14.4))
    drawing._inline.docPr.set("descr", caption)
    cap = before(anchor, caption, "图表标题")
    bookmark(cap, name, ids)
    front_entry(nav_anchor, nav_template, caption, name)


def equation(anchor, template, fragment, number):
    p = anchor.insert_paragraph_before()
    p._p.insert(0, deepcopy(template._p.pPr))
    p.add_run().add_tab()
    math = OxmlElement("m:oMath")
    run = OxmlElement("m:r")
    txt = OxmlElement("m:t")
    txt.text = fragment
    run.append(txt)
    math.append(run)
    p._p.append(math)
    if number is None:
        p.paragraph_format.keep_with_next = True
    else:
        p.add_run(f"\t（4.{number}）")


def table(document, anchor, template, content, widths, title, ids, nav_anchor, nav_template, name):
    caption = before(anchor, title, "图表标题")
    caption.paragraph_format.keep_with_next = True
    bookmark(caption, name, ids)
    front_entry(nav_anchor, nav_template, title, name)
    tbl = document.add_table(rows=len(content), cols=len(widths))
    if template._tbl.tblPr is not None:
        tbl._tbl.replace(tbl._tbl.tblPr, deepcopy(template._tbl.tblPr))
    tbl.autofit = False
    for col, width in zip(tbl.columns, widths, strict=True):
        col.width = Cm(width)
    for i, (row, values) in enumerate(zip(tbl.rows, content, strict=True)):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        if i == 0:
            row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        for j, (cell, value) in enumerate(zip(row.cells, values, strict=True)):
            cell.width = Cm(widths[j])
            old = template.rows[min(i, 1)].cells[min(j, len(template.columns)-1)].paragraphs[0]
            p = cell.paragraphs[0]
            if old._p.pPr is not None:
                p._p.insert(0, deepcopy(old._p.pPr))
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j > 0 else WD_ALIGN_PARAGRAPH.LEFT
            run = p.add_run(value)
            if old.runs and old.runs[0]._r.rPr is not None:
                run._r.insert(0, deepcopy(old.runs[0]._r.rPr))
    anchor._p.addprevious(tbl._tbl)
    return tbl


PROSE = {
    50: "工作面推进时，需要估计次日高能矿震的次数与优先关注的位置。本文以东滩煤矿6306工作面为主，取能量不低于10⁴ J的目录事件作为预测目标。将逐震目录、采动记录和钻孔资料对齐到工作面坐标，在石拉乌素1208工作面复核另一场地的空间预测与软件回放。",
    51: "在单视图中分别检验采动与历史震源高程的定位作用。用起报前九日逐震时刻、完整三维坐标与能量建立历史参考场，再用平面及两个剖面的编码特征结合采动与参考层序，在统一体素域内修正位置概率。预计日次数独立估计，并按该概率分配，形成次日三维期望计数场。",
    52: "6306严格口径的137条留后事件中，三视图校正使历史参考场的每震格质量负对数似然由11.007降至10.874，1%体积命中由103条增至104条。固定次日期望次数后，联合评分由6.798降至6.726。1208对105条留后事件保留参考场的1%和2.5%关注区，命中分别为100和102条，整套校正使每震负对数似然由10.882降至10.718，单独移除三视图的差值区间跨零。软件通过历史六投影浏览和两工作面预测回放核查日次数、体素分配及逐震命中。",
    53: "关键词　高能矿震；逐震目录；多视图融合；空间概率校正；期望计数场",
    56: "Daily forecasting at an advancing coal face involves estimating the number of high-energy mine tremors and identifying where to focus monitoring. This study targets catalogued events with energy of at least 10⁴ J, with working face 6306 at Dongtan Coal Mine as the main site. The event catalogue, mining records and reference borehole log are aligned in a common coordinate system. Working face 1208 at Shilawusu Coal Mine provides a second historical replay.",
    57: "An initial three-dimensional reference field uses the time, complete source coordinates and energy of events from the nine days before issuance. Features from the horizontal and two vertical views, mining records and reference strata then adjust location probabilities on the common voxel grid. An independently estimated daily count is distributed over that grid to obtain the expected count field.",
    58: "On 137 held-out Dongtan events, the correction reduced the mean voxel-mass negative log likelihood (NLL) from 11.007 to 10.874 and increased coverage from 103 to 104 events at a 1% volume budget. With the count held fixed, the joint score fell from 6.798 to 6.726. On 105 Shilawusu events, the adjusted model retained the reference regions and their 100 and 102 hits at 1% and 2.5%, while NLL fell from 10.882 to 10.718. The interval for the incremental contribution of the three-view term at Shilawusu included zero. The software links six historical projections to three-dimensional forecast replay and event-level verification at both sites.",
    59: "Key Words　high-energy mine tremors, event catalogue, multi-view fusion, probability correction, expected count field",
    285: "研究先检验工作面推进与近期震源高程对单视图定位的作用，再在保留逐震XYZ对应关系的基础上评估三视图提供的附加证据。日次数与位置分别评价，并由同一体素计数场衔接。软件以历史六视图追溯输入，以三维体积选区和逐震落点追溯输出。",
    288: "随后用逐震时刻、完整XYZ坐标和能量建立三维历史参考场。将平面、两个剖面的特征对齐到同一体素，结合采动和参考层序修正空间概率，再用日预计次数生成期望计数场。验证时分别考察直接解码、参考场及校正场。",
    289: "最后将冻结模型输出接入微震平台，在东滩6306与石拉乌素1208复核日次数、三维选区及真实事件位置。既有矿震远程在线预警平台为此类工程应用提供了参考[70]。图1.3给出各研究环节的衔接。加入逐震参考场后的具体计算关系见图4.7。",
    293: "本文建立逐震历史参考场与多视图特征在共同体素域内的接合方式。参考场保留同一事件的三维坐标配对，三个工程视图在该场上提供条件校正。空间分布与预计日次数分别监督、分别评价，再形成一个可按位置或区域查询的计数场。开发两工作面的历史与预测回放，将体积选区、参考场版本和实际事件逐条关联。",
    294: "第二章建立时点、坐标、能级和逐震事件的核对关系。第三章分别检验平面采动条件和剖面高程参照。第四章构建逐震参考场和多视图空间校正，区分固定次数下的位置增益与次数模型本身的表现。第五章说明软件接入和两个工作面的案例核验。第六章总结适用范围及后续验证条件。",
    362: "同一历史目录窗口可沿不同坐标对投影。以2023年6月9日为目标日，图2.6展示其前九个自然日（5月31日至6月8日）的267条域内记录，其中6条属于C+D组。XY、XZ、YZ分别保留两个空间坐标，TX、TY、TZ分别保留发生时刻及一个空间坐标。第五章以六投影回查同一事件。第四章从原始目录中的完整XYZ、时刻和能量生成三维历史参考场，从XY、XZ、YZ的逐日计数图提取校正特征。",
    483: "由二维图读到的共同高程或共同工作面位置，需要结合完整事件坐标才能确定体素位置。上述例子的三个二维边缘相同，三维位置却不同，说明逐震记录中的坐标配对是有用的约束。下一章保留这个配对建立三维参考场，并在每个体素处利用三路视图特征调整概率。",
    486: "二维剖面拼接的留后比较未提高平面命中。下一章以同一事件的完整XYZ构建空间参考，再将各视图取回共同体素，比较直接解码与参考场校正的定位表现。",
    487: "第四章　逐震历史参考场引导的多视图融合预测",
    488: "第三章分别检验了平面与剖面的定位作用。本章先在完整XYZ坐标中建立逐震历史参考场，再将三视图及工程条件对齐到共同体素，学习或限制各格的概率修正幅度。直接解码模型用于检验视图、层序和采动的作用，参考场与校正场的比较用于检验在相同逐震信息下多视图能增加多少定位证据。概率场与独立预测的日次数相乘得到次日三维期望计数场。",
    507: "三平面时序编码器与共享体素解码器有两种用法。直接解码组以解码器评分构造位置分布，用于检验各视图对三维定位的作用。第4.2.6节的融合组在逐震参考场上使用校正分数。编码器保留各位置及邻域前九天的活动特征，体素解码器在共同工程坐标处汇集三路信息。日次数分支按第4.4节预测全域次日总量。",
    695: "本章以同一体素域组织预计次数与位置概率。直接解码组的视图比较说明横向剖面可提供高程位置配对证据。逐震参考场进一步保留完整坐标、时刻与能量。东滩6306学习校正在137条严格留后事件上把每震格质量NLL由11.007降至10.874；固定相同预计次数时，联合NLL由6.798降至6.726。1208固定两个预算下的参考关注区后，整套空间概率校正把NLL由10.882降至10.718，三视图单项消融的差值区间跨零。",
    696: "独立的日次数分支以近九日均值为参照。在目标日实绩代理的历史情景下，验证期比例校准将HM在评价期的平均绝对误差由0.447降至0.374次/日。软件按工作面、日期分别标记预计总次数的来源和空间场版本，并用同一体素域核对区域与整域预计量。",
    698: "本章从总体设计、数据接口和可视化三个层面说明高能矿震预测软件的实现。历史页链接同一逐震目录窗口的六个投影。次日回放按工作面和目标日载入原三视图与逐震参考场融合两类归档结果，检验三个空间投影的预计次数守恒、固定体积选区及逐震命中。",
    701: "软件服务于历史活动检查和次日结果复核。历史浏览按工作面、日期和能级查看目录记录，并通过共同工程坐标在平面、剖面与时间投影间核对同一震源。预测回放按工作面、目标日期和空间模型读取冻结结果，展示全域预计次数、三维关注区和事后目录实测，保留原始事件标识以查询落点。",
    719: "表5.1的目录、帧与工程图服务位于/api/v1。帧清单含文件名、日期、帧类型、位置索引和图像地址。次日参考场融合通过离线推理与导出完成，浏览器切换案例、空间模型和体积预算时从已打包结果中读取数值。",
    724: "算法侧读取冻结权重与按起报时点构建的逐震参考场，在统一体素域生成位置概率和期望计数。导出程序保存空间模型版本、预计次数来源、网格边界、三幅投影、兴趣区掩膜及逐震命中，供浏览器离线回放。平台原有部署配置使用Docker Compose组织前端、FastAPI、PostgreSQL、Redis与算法服务，Redis与Celery对应原异步任务设计。本章用冻结结果核验两工作面的代码和界面衔接。",
    752: "次日回放从同一三维期望计数场生成XY、XZ、YZ三幅图，色标表示投影格内的期望次数。所选体积先在原三维网格按位置概率与实际格体积评定，再映射至三个平面显示。选择预算后读取区内预计次数和逐事件命中。二维叠图用作查看范围，事件是否入区由完整三维坐标及体素掩膜判定。",
    755: "案例记录包含工作面、目标日、空间模型、次数来源与各轴网格边界。导出脚本核查数值为有限非负、全域计数等于独立次数分支的输出，并把真实事件的XYZ定位到Z、Y、X数组下标。东滩6306按实际体积累计至首次达到阈值，石拉乌素1208按固定等体积整格预算选区。1208的参考场保护仅针对1%与2.5%。各场的已选体素数和实际体积分数随案例一起保存。",
    757: "原三视图案例核验既有冻结的计数场和实际目录。参考场融合案例重新读取逐震统计参考场、三视图输入与已选权重，核查数据来源及模型存档的SHA-256（Secure Hash Algorithm 256-bit，256位安全散列算法）[91]。各案例按日期显示独立的日次数模型；因此同日的原模型与校正模型可以共有事件清单，也可以采用不同的冻结次数来源。",
    761: "先用与原论文模型相同的两个存档结果检查日总量、同源三投影及三维命中。表5.2列出原三视图固定日期的核验。新增的逐震参考场融合算例见第5.5.4节，按各自的冻结次数来源和预算单独核算。",
    793: "1208原回放采用本矿验证期选中的历史次数头H0。留后日均泊松NLL为1.2485，九日均值为1.2886，月块配对区间跨零。图5.11沿用H0与直接解码三视图的既有冻结案例，第5.5.4节展示H0与逐震参考场校正的工程接入。",
    802: "软件以逐震目录作为历史六投影的同源记录，按工作面、目标日、版本及体积预算回放同一三维计数场。原三视图和逐震参考场融合案例均可核对三投影总量与逐事件命中。6306展示可重排的三视图学习校正，1208展示在1%和2.5%关注区保持原边界的概率校正。",
    808: "（3）对6306相同137条严格留后事件，D−2三视图直接解码、逐震参考场和三视图校正的每震格质量NLL依次为11.465、11.007和10.874。校正相对参考场的自然月配对区间为[−0.241，−0.048]，1%体积命中由103条增至104条。日报辅助139条事件的评分改善方向一致。",
    809: "（4）同一次数分支固定时，6306联合NLL由6.798降至6.726，变化来自空间校正。另在目标日实绩代理计划的情景下，比例校准使原HM的日次数平均绝对误差由0.447降至0.374次/日。两项比较的采动可用信息和评分口径分别报告。",
    810: "（5）在1208的105条留后记录上，约束校正保持1%及2.5%关注区与参考场相同，分别命中100条和102条。整套概率校正使格质量NLL由10.882降至10.718，三视图单独增量的配对区间跨零。两工作面在软件中可按版本核对三投影预计总量和实际事件命中。",
    812: "一是以保留逐震完整XYZ的历史参考场为定位起点，并将三视图及工程条件按体素对齐。东滩6306检验三视图的学习校正，石拉乌素1208检验关注区约束下的概率重分配，两处分别报告整套改动和可分离增量的证据。",
    813: "二是以独立的日预计次数赋予空间场计数量纲。在逐震或固定日期口径下，分别考察位置评分、固定体积命中和联合评分。三是将历史六投影浏览与次日三维计数回放接入双工作面流程，从版本、日期和预算追溯预计次数、关注区与目录落点。",
}


def main():
    parser = ArgumentParser()
    parser.add_argument("--with-replay", action="store_true")
    args = parser.parse_args()
    doc = Document(SOURCE)
    original = list(doc.paragraphs)
    tables = list(doc.tables)
    ids = [max(int(el.get(qn("w:id"))) for el in doc._element.xpath(".//w:bookmarkStart"))]
    if len(original) != 919 or len(tables) != 28 or original[487].text != "第四章　多视图融合的高能矿震三维计数场预测":
        raise ValueError("Source thesis changed since the anchors were derived")

    for paragraph in original:
        for text in paragraph._p.xpath("./w:r/w:t"):
            if text.text:
                text.text = re.sub(r"图4\.(7|8|9|10|11|12|13|14)(?!\d)", lambda m: f"图4.{int(m[1])+1}", text.text)
                text.text = re.sub(r"（4\.([567])）", lambda m: f"（4.{int(m[1])+3}）", text.text)
    for index, value in PROSE.items():
        replace_text(original[index], value)
    front_label(original[106], PROSE[487])
    for index in (118, 615):
        if index == 118:
            front_label(original[index], "4.3.4　采动、层序与剖面输入的直接解码对照")
        else:
            replace_text(original[index], "4.3.4　采动、层序与剖面输入的直接解码对照")
    # Label the intact earlier report explicitly so its cohort and model are distinct.
    before(original[584], "本节沿用直接解码模型及其原评价事件，用于考察视图选择和入模条件。逐震参考场及其校正的同日同震比较见4.7.4节，原图表的覆盖分母与统计口径分别列出。")

    anchor = original[583]
    add_heading(anchor, "4.2.6　逐震三维参考场与多视图概率校正", original[114], original[113], "fusion_ch4_method", ids)
    before(anchor, "逐震参考场和三视图编码读取同一份起报前目录。前者使用每条事件的完整坐标配对，提供可复算的三维定位起点；后者把过去九天的观测组织为三个平面序列，用已有编码器提取工作面推进、横向范围及高程上的局部变化。采动日报提供工作面与进尺条件。钻孔资料提供参考层段。三类信息在统一体素坐标下关联，计算关系见图4.7。")
    picture(anchor, PROJECT / "figures/history_view_fusion.png", "图4.7　逐震参考场、工程条件与三视图校正的计算关系", ids,
            original[187], original[186], "fusion_fig_4_7")
    before(anchor, "记起报时刻为d。参考场只读取[d−9日，d)内的逐震记录，各记录由发生时刻tᵢ、完整位置(xᵢ, yᵢ, zᵢ)和能量Eᵢ表示。时间衰减和能量项共同决定每条历史记录的权重。Kᵢ(v)表示以该震源为中心、对体素实际边界积分并在研究域内归一的三维核质量。长期历史的空间质量以s(v)表示，混合后得全能级活动场q(v)。")
    equation(anchor, original[495], "wᵢ=exp[−(d−tᵢ)/τ]·[1+ln(1+Eᵢ/10⁴)]", None)
    equation(anchor, original[495], "q(v)=ηs(v)+(1−η)ΣᵢwᵢKᵢ(v)/Σᵢwᵢ", 5)
    before(anchor, "式（4.5）中Eᵢ以焦耳计，τ为时间衰减尺度，η为长期质量的混合系数。两工作面的参考场水平尺度为40 m，原垂向尺度为5 m，长期混合系数为0.05。东滩6306的τ为7日，石拉乌素1208为2日。积分按实际格边计算，东滩顶部短格沿用原厚度。近期目录为空时使用长期质量。")
    before(anchor, "在全能级活动场的基础上，以高能与其余能级作为二元标签，用带L2正则的逻辑回归估计条件高能权重g(v)。其中a(v)是体素沿推进方向距目标日前第2日工作面的绝对距离，经截断、对数变换及标准化。b(v)是标准化的体素中心高程。c(d)表示近九日高能比例相对训练期比例的对数胜算差，先以训练期比例平滑，再限制到[−2，2]。标准化参数由训练记录确定。")
    equation(anchor, original[495], "g(v)=σ[β₀+β₁a(v)+β₂b(v)+β₃c(d)]", None)
    equation(anchor, original[495], "pᵣ(v)=q(v)g(v)/Σᵤq(u)g(u)", 6)
    before(anchor, "式（4.6）中的σ为逻辑函数。高度输入由体素中心坐标给出。钻孔层段映射为另一路体素层序特征，供三视图校正使用。东滩6306在逐震参考概率上学习对数校正rθ(v)。编码层沿用原权重并冻结，拟合三视图投影层和共享体素解码器，以双曲正切函数将校正量限制在[−2，2]，再在整域归一。")
    equation(anchor, original[495], "p(v)=pᵣ(v)exp[rθ(v)]/Σᵤpᵣ(u)exp[rθ(u)]", 7)
    before(anchor, "校正量从零初始化。训练用118个有目标事件的日期及405震，训练日的长期参考和高能权重按八个历史前推前缀拟合。每个有目标事件的日期从当日参考分布抽取8 192个体素，以抽样校正指数的均值近似归一项，以真实事件落点计算空间损失，并加入权重为0.10的校正量平方惩罚。采用AdamW，每八日的训练样本更新一次。33条验证事件用于选择训练轮次和校正幅度。首次选择落在第5轮训练上限，在读取其留后评分前追加候选，最终选用第20轮和幅度1.0。验证和留后评价均使用整域精确归一。")
    before(anchor, "石拉乌素1208采用同样的逐震起点和条件三视图校正思路。以56条验证事件选定3.5 m垂向尺度，再选定冻结三视图的对数概率权重0.10，与收窄的参考概率对数按0.90加权后归一。随后以原参考场在1%及2.5%预算下的体素排名将研究域分为三档，按档界约束校正分数并重新归一。该步骤保留两档预算的关注体素集合，范围内部及外围概率仍可根据校正改变。保护选区的做法是在观察到早期校正的命中变化后加入，在同一组历史留后事件中进行复核。")

    anchor = original[694]
    add_heading(anchor, "4.7.4　逐震参考场校正的同日同震检验", original[130], original[129], "fusion_ch4_eval", ids)
    before(anchor, "本节按相同起报日、实际网格及事件唯一标识比较位置预测。格概率质量NLL越低，表示给实际事件所在体素的概率越高。体积密度用于排序，以相同实际体积核查命中，并按14日和自然月区块配对重抽，给出95%区间。格质量与体积密度的NLL相差实际格体积的对数项，比较同一批同体素事件时，该项抵消。因而本节的格质量绝对值与第4.3节的密度绝对值分开报告。")
    table(doc, anchor, tables[20], [
        ["工作面与配置", "事件数", "格质量NLL/震", "1%命中", "2.5%命中"],
        ["6306 原三视图（D−2）", "137", "11.465", "92", "109"],
        ["6306 逐震参考场", "137", "11.007", "103", "116"],
        ["6306 参考场与三视图学习校正", "137", "10.874", "104", "120"],
        ["1208 原三视图（XYZ）", "105", "13.067", "93", "95"],
        ["1208 逐震参考场", "105", "10.882", "100", "102"],
        ["1208 收窄及选区约束", "105", "10.752", "100", "102"],
        ["1208 三视图与选区约束校正", "105", "10.718", "100", "102"],
    ], (6.0, 1.5, 2.8, 2.25, 2.25), "表4.10　两个工作面逐震参考场及校正场的同事件比较", ids,
          original[230], original[229], "fusion_tab_4_10")
    before(anchor, "在东滩6306严格队列中，校正相对同一逐震参考场的NLL差为−0.133/震，14日和自然月区块区间分别为[−0.216，−0.059]和[−0.241，−0.048]。日报辅助队列包含139震，校正NLL为10.864，对照为10.990。两队列共用大部分目标事件，后者用来检验目录覆盖条件。紧预算多命中1震和4震，命中差值的区间均跨零。")
    before(anchor, "在石拉乌素1208上，校正模型与原逐震参考场在65个有震日的两档关注体素集合一致，逐震命中也一致。整套校正使NLL减少0.164/震，14日区块区间为[−0.215，−0.076]，自然月区块区间为[−0.198，−0.056]。同样保留收窄的垂向尺度与选区约束时，仅移除三视图项后NLL为10.752，多视图项的差为−0.034/震，自然月区块区间为[−0.079，+0.043]。1208的结果支持整体概率校正，三视图单项的增量尚有不确定性。")
    before(anchor, "图4.16把平均评分拆回每条实际事件和各自然月。负差表示校正场给实际体素分配了更高的概率。可见同一个月内既有正差也有负差。石拉乌素1208在评价期个别月份的平均差转正，说明平均改善随评价时段有所变化。")
    picture(anchor, PROJECT / "figures/paired_score_trajectory.png", "图4.16　两个工作面校正场与逐震参考场的每震格质量评分差", ids,
            original[195], original[194], "fusion_fig_4_16")
    table(doc, anchor, tables[20], [
        ["6306严格254日组合", "日次数NLL", "联合NLL/日", "相对参考场组合的自然月区间"],
        ["原滞后HM与原三视图", "1.066", "7.154", "—"],
        ["逐震参考场与固定比较次数", "0.956", "6.798", "参照"],
        ["三视图校正与相同固定次数", "0.956", "6.726", "[−0.123，−0.025]"],
        ["三视图校正与原滞后HM次数", "1.066", "6.836", "[−0.023，+0.095]"],
    ], (5.5, 2.0, 2.8, 4.5), "表4.11　固定预计次数下的东滩6306三维联合评分", ids,
          original[230], original[229], "fusion_tab_4_11")
    before(anchor, "表4.11固定预计次数的两行共用验证期锁定的统计次数分支。它将近九日高能活动按4日半衰期加权，并与采动背景合成，再用验证日的实际总量作比例校准。因此联合评分改善可归于空间概率校正。若校正场使用原滞后HM，比较区间跨零。软件回放分别登记次数来源和空间模型版本。以上评价均来自既有目录的历史回放，现场连续起报仍需核查首入库和日报实际到达时间。")

    if args.with_replay:
        anchor = original[801]
        folder = PROJECT / "replay"
        add_heading(anchor, "5.5.4　逐震参考场校正的双工作面回放", original[153], original[152], "fusion_ch5_replay", ids)
        before(anchor, "在回放页按目标日期选择原三视图或参考场融合版本，再切换体积预算，核对三投影的预计次数是否与全域值一致。图中叠加事后目录事件，用于检查实际落点和选区。以下两个案例分别调用东滩学习校正和石拉乌素关注区约束校正的冻结输出。")
        picture(anchor, folder / "6306-2023-06-09.png", "图5.12　6306逐震参考场融合的次日预测回放", ids,
                original[206], original[205], "fusion_fig_5_12")
        before(anchor, "6306选取2023年6月9日，以滞后采动HM集合给出约0.279次的日预计次数。该日目录记录3震，参考场融合结果在1%和2.5%预算下均命中3震，2.5%区内预计0.253次。日总量的偏差和选区命中是两项独立读数，可根据事件标识回查实际体素。")
        picture(anchor, folder / "1208-2023-04-01.png", "图5.13　1208固定关注区校正的次日预测回放", ids,
                original[206], original[205], "fusion_fig_5_13")
        before(anchor, "1208选取2023年4月1日，以本地历史计数头H0集合给出约0.819次的日预计次数。该日实际记录3震，1%和2.5%预算均命中3震，2.5%区内预计0.805次。两个预算的三维掩膜与参考场相同，界面中的体素概率与区域预计量按校正场读取。")

    # Confirm output preserves the full pre-existing bibliography and expands the evidence section.
    refs = [p.text for p in doc.paragraphs if re.match(r"^\[\d+\]", p.text)]
    if len(refs) != 91:
        raise ValueError(f"Reference entries changed: {len(refs)}")
    names = [el.get(qn("w:name")) for el in doc._element.xpath(".//w:bookmarkStart")]
    if any(n != 1 for n in Counter(names).values()):
        raise ValueError("Ambiguous bookmark names in revision")
    out = OUTPUT if args.with_replay else Path(__file__).resolve().parent / "fusion_content.docx"
    doc.save(out)
    print(out)


if __name__ == "__main__":
    main()
