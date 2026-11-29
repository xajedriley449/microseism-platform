"""独立只读审计：170孔KDE诊断交付。"""
from pathlib import Path
import csv,json,hashlib
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/"results/kde_borehole170_diagnostic"

def rows(name):
    with (R/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def main():
    lines=(R/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines();bad=[]
    for line in lines:
        h,n=line.split("  ",1);p=R/n
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=h:bad.append(n)
    layers,events,drows,transfer,daily=map(rows,["layers_170.csv","event_layer_assignments.csv","D_events.csv","layer_transfer.csv","layer_daily_metrics.csv"])
    png=list((R/"paper_figures").glob("*.png"));pdf=list((R/"paper_figures").glob("*.pdf"));png_ok=[]
    for p in png:
        im=Image.open(p);alpha=im.getextrema()[-1] if im.mode=="RGBA" else None
        png_ok.append(im.info.get("dpi",(0,0))[0]>=599 and (alpha is None or alpha[0]==255))
    pdf_ok=[b"/Font" in p.read_bytes() and (b"/FontFile2" in p.read_bytes() or b"/FontFile3" in p.read_bytes()) for p in pdf]
    audit=json.loads((R/"numeric_audit.json").read_text(encoding="utf8"))
    assert not bad and len(layers)==15 and len({x["lithology"] for x in layers})==8
    assert len(events)==13332 and len({x["source_row"] for x in events})==13332 and len(drows)==10
    assert len(png)==len(pdf)==9 and all(png_ok) and all(pdf_ok) and not list(R.rglob("*.html"))
    assert audit["protected_unchanged"] and audit["formal_dense_max_abs_error"]==0
    out={"sha256_entries_checked":len(lines),"sha256_mismatches":bad,"layers":len(layers),"lithologies":len({x["lithology"] for x in layers}),"events":len(events),"daily_rows":len(daily),"transfer_rows":len(transfer),"D_events":len(drows),"png_600dpi_opaque":len(png),"pdf_font_objects_and_embedded_streams":len(pdf),"html":0,"formal_dense_max_abs_error":audit["formal_dense_max_abs_error"],"source_conservation_max_abs_error":audit["source_conservation_max_abs_error"],"protected_files":audit["protected_files"],"protected_unchanged":audit["protected_unchanged"]}
    (R/"independent_audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8");print(json.dumps(out,ensure_ascii=False))

if __name__=="__main__":main()