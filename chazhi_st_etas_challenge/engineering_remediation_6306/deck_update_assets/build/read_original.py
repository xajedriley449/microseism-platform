from pathlib import Path
import json, re
from zipfile import ZipFile
from lxml import etree as E
p = Path("E:/bye/实验记录/23/原培轩_组会汇报_环境辨识版_增益说明.pptx")
ns={"a":"http://schemas.openxmlformats.org/drawingml/2006/main","p":"http://schemas.openxmlformats.org/presentationml/2006/main","r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
with ZipFile(p) as doc:
    print("SIZE", E.fromstring(doc.read("ppt/presentation.xml")).find("p:sldSz",ns).attrib)
    for file in sorted((f for f in doc.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", f)),key=lambda f:int(re.search(r"slide(\d+)",f)[1])):
        slide = E.fromstring(doc.read(file))
        print("\n", file, "pictures",len(slide.xpath("//p:pic",namespaces=ns)))
        for sp in slide.xpath("/p:sld/p:cSld/p:spTree/p:sp",namespaces=ns):
            name=sp.find("p:nvSpPr/p:cNvPr",ns).get("name")
            par=["".join(x.xpath(".//a:t/text()",namespaces=ns)) for x in sp.xpath("p:txBody/a:p",namespaces=ns)]
            if any(par): print(name, " / ".join(par))
