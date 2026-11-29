import csv,hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
def read(n):return list(csv.DictReader((p/n).open(encoding="utf-8-sig")))
s=read("candidate_scenarios.csv");d=read("daily_reconstruction_metrics.csv")
candidate_range=[(r["method"],float(r["sigma_xy_m"]),float(r["sigma_z_m"])) for r in s if r["stage_B_range"]=="True"]
manifest=[r.split("  ",1) for r in (p/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines()]
bad=[n for h,n in manifest if hashlib.sha256((p/n).read_bytes()).hexdigest()!=h]
result={"candidate_range":candidate_range,"levels":sorted({r["level"] for r in d}),"daily_rows":len(d),"png":len(list((p/"figures").glob("*.png"))),"pdf":len(list((p/"figures").glob("*.pdf"))),"html":len(list(p.rglob("*.html"))),"weights":len(list(p.rglob("*.pt"))),"sha_bad":bad,"stage_B_status":json.loads((p/"STAGE_B_CONTROLLED_PLAN.json").read_text(encoding="utf8"))["status"]}
assert result["levels"]==["C","C+D","D"]
assert result["png"]==result["pdf"]==3 and result["html"]==result["weights"]==0
assert not bad and result["stage_B_status"]=="planned_not_started"
(p/"final_verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
print(json.dumps(result,ensure_ascii=False))