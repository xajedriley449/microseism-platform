"""采动融合交付独立只读审计。"""
from pathlib import Path
import csv,hashlib,json
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];R=ROOT/"results/rect5m_mining_fusion";F=R/"paper_figures"
lines=(R/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()
for line in lines:
    h,name=line.split("  ",1);assert hashlib.sha256((R/name).read_bytes()).hexdigest()==h,name
png=sorted(F.glob("*.png"));pdf=sorted(F.glob("*.pdf"));assert len(png)==len(pdf)==6;assert not list(R.rglob("*.html"))
for p in png:
    im=Image.open(p);rgba=im.convert("RGBA");assert abs((im.info.get("dpi") or (0,))[0]-600)<1,p;assert rgba.getchannel("A").getextrema()==(255,255),p;assert rgba.convert("RGB").getpixel((0,0))==(255,255,255),p
for p in pdf:
    b=p.read_bytes();assert b.count(b"/FontFile2")>0 and b.count(b"/ToUnicode")>0,p
rows=list(csv.DictReader((R/"metrics_by_level.csv").open(encoding="utf-8-sig")))
err=max(abs(float(x["xyz_position_nll_per_event"])-float(x["xy_position_nll_per_event"])-float(x["conditional_height_nll_per_event"])) for x in rows)
assert err<1e-9,err
protected=json.loads((ROOT/"results/mining_fusion_protected_sha256.json").read_text())
for name,h in protected.items():
    p=Path(name);assert p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==h,name
for day in ("2023-04-18","2023-06-09","2023-06-12"):assert (F/f"case_{day}.png").exists()
q={"manifest_entries":len(lines),"png_600dpi_opaque":len(png),"pdf_embedded_fonts":len(pdf),"nll_identity_max_abs":err,"old_protected":len(protected),"html":0}
(R/"independent_audit.json").write_text(json.dumps(q,ensure_ascii=False,indent=2),encoding="utf8");print(json.dumps(q,ensure_ascii=False))