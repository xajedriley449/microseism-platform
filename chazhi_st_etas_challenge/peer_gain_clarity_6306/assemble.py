from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
from lxml import etree as ET
from package_helpers import replace_slide, notes, read, P, R

HERE=Path(__file__).resolve().parent
OLD=HERE.parent / "peer_feedback_6306"
source=json.loads((OLD/"script_content.json").read_text(encoding="utf-8-sig"))
updates=json.loads((HERE/"speech_edits.json").read_text(encoding="utf-8-sig"))
for key,item in updates.items():
    source["slides"][int(key)-1]=item
f=source["engineeringFaq"]
f.insert(0,["问 三种工程复核口径与三套巷道排序有什么区别","工程复核的三种口径对应四区次数、参考层段、顺槽区段。只有顺槽比较三套排序规则，分别按离回采线的距离、逐震参考场概率和校正场概率排序。"])
f.insert(1,["问 怎样对待校正中的负增益","先说比较对象和指标。四区面前有记录日的误差确实上升，整体的固定比例基线更强。层段校正仅有略差的点估计，区间跨零。顺槽主预算覆盖持平。可分别采用或对照当前证据更强的简单基线，后续用独立时段检验改法。"])
source["engineeringFaq"]=f
(HERE/"script_content.json").write_text(json.dumps(source,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
with ZipFile(HERE/"source.pptx") as z:
    parts={key:z.read(key) for key in z.namelist()}
doc=read(parts,"ppt/presentation.xml")
rels={e.get("Id"):e.get("Target") for e in read(parts,"ppt/_rels/presentation.xml.rels")}
slides=["ppt/"+rels[e.get(f"{{{R}}}id")] for e in doc.find(f"{{{P}}}sldIdLst")]
assert len(slides)==24
with ZipFile(HERE/"authored.pptx") as z:
    for i,page in enumerate((20,21,22,23),1):
        replace_slide(parts,slides[page-1],z,i)
for docpage in range(19,24):
    notes(parts,slides[docpage-1],source["slides"][docpage-1])
with ZipFile(HERE/"candidate.pptx","w",ZIP_DEFLATED) as z:
    for key,data in parts.items():
        z.writestr(key,data)

