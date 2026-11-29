"""正式论文图的可复现尺寸、白底、PDF字体结构与缩尺联系表验收。"""
from pathlib import Path
import json,re
from PIL import Image,ImageOps,ImageDraw

P=Path(__file__).resolve().parents[1]/"results/rect5m_xyz_main/paper_figures"

def main():
    pngs=sorted(p for p in P.glob("*.png") if not p.name.startswith("formal_contact_sheet_"))
    pdfs=sorted(P.glob("*.pdf"));checks=[];thumbs=[]
    for f in pngs:
        im=Image.open(f).convert("RGBA");rgb=im.convert("RGB")
        checks.append({"file":f.name,"pixels":im.size,"effective_dpi":im.size[0]/(15.8/2.54),
            "opaque":im.getchannel("A").getextrema()==(255,255),"white_corner":rgb.getpixel((0,0))==(255,255,255)})
        t=rgb.copy();t.thumbnail((800,400));thumbs.append((f.name,t))
    sheet=Image.new("RGB",(900,sum(t.height+45 for _,t in thumbs)),"white");draw=ImageDraw.Draw(sheet);y=0
    for name,t in thumbs:
        draw.text((5,y+4),name,fill="black");sheet.paste(t,((900-t.width)//2,y+25));y+=t.height+45
    sheet.save(P/"formal_contact_sheet_color.png",dpi=(300,300));ImageOps.grayscale(sheet).save(P/"formal_contact_sheet_grayscale.png",dpi=(300,300))
    pc=[]
    for f in pdfs:
        b=f.read_bytes();m=re.search(rb"/MediaBox\s*\[\s*0\s+0\s+([0-9.]+)\s+([0-9.]+)",b)
        pc.append({"file":f.name,"width_cm":float(m.group(1))/72*2.54 if m else None,
            "fontfile2_streams":b.count(b"/FontFile2"),"to_unicode_maps":b.count(b"/ToUnicode")})
    out={"png_checks":checks,"pdf_checks":pc,
        "all_png_600dpi_opaque_white":all(abs(q["effective_dpi"]-600)<1 and q["opaque"] and q["white_corner"] for q in checks),
        "all_pdf_15p8cm_fonts_embedded":all(abs(q["width_cm"]-15.8)<.02 and q["fontfile2_streams"]>0 and q["to_unicode_maps"]>0 for q in pc),
        "formal_png_count":len(pngs),"formal_pdf_count":len(pdfs)}
    (P/"formal_visual_acceptance.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print(json.dumps({k:v for k,v in out.items() if not isinstance(v,list)},ensure_ascii=False))

if __name__=="__main__":main()