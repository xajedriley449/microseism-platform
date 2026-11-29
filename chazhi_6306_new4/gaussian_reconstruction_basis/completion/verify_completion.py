import csv,hashlib,json
from collections import Counter
from pathlib import Path
P=Path(__file__).resolve().parent;TOP=P.parent
def read(n):return list(csv.DictReader((P/n).open(encoding="utf-8-sig")))
layer=read("formal5_layer_reconstruction.csv");pert=read("single_event_perturbation.csv");daily=read("actual_peak_metrics_daily.csv");cases=read("case_selection.csv")
old_manifest={n:h for h,n in (x.split("  ",1) for x in (TOP/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines())}
old_csv=[n for n in old_manifest if n.endswith(".csv") and "/" not in n]
old_bad=[n for n in old_csv if not (TOP/n).is_file() or hashlib.sha256((TOP/n).read_bytes()).hexdigest()!=old_manifest[n]]
mass=max(abs(float(r["total5"])-sum(float(x["actual"]) for x in layer if x["date"]==r["date"] and x["split"]==r["split"] and x["level"]==r["level"] and x["method"]==r["method"])) for r in layer)
t=[r for r in layer if r["method"].startswith("T_")]
strict=max(abs(float(r["strict_cut_mass"])-float(r["actual"])) for r in t)
formal=max(abs(float(r["formal_minus_actual"])) for r in t)
inside=[r for r in pert if r["inside_domain"]=="True"]
case_dates={r["date"] for r in cases};case_metrics=[r for r in daily if r["date"] in case_dates and r["level"]=="C+D" and r["threshold_fraction"]=="0.01" and r["tolerance_m"]=="10.0"]
with (P/"case_figure_metrics.csv").open("w",encoding="utf-8-sig",newline="") as f:
 w=csv.DictWriter(f,fieldnames=list(case_metrics[0]));w.writeheader();w.writerows(case_metrics)
manifest=[x.split("  ",1) for x in (P/"SHA256SUMS.txt").read_text(encoding="utf8").splitlines() if "__pycache__" not in x and not x.endswith(".log")]
sha_bad=[n for h,n in manifest if not (P/n).is_file() or hashlib.sha256((P/n).read_bytes()).hexdigest()!=h]
result={"status":"stage_a_actual_labels_ready_for_review","old_32group_top_level_csv_checked":len(old_csv),"old_32group_top_level_csv_bad":old_bad,"daily_peak_rows":len(daily),"peak_rows":len(read("actual_peaks.csv")),"layer_rows":len(layer),"perturbation_rows":len(pert),"perturbation_inside_rows":len(inside),"perturbation_strata":Counter(r["stratum"] for r in pert),"max_formal5_total_error":mass,"max_T_strict_cut_layer_error":strict,"max_T_formal5_uniform_layer_error":formal,"case_dates":sorted(case_dates),"case_png":len(list((P/"figures").glob("*.png"))),"case_pdf":len(list((P/"figures").glob("*.pdf"))),"html":len(list(P.rglob("*.html"))),"weights":len(list(P.rglob("*.pt"))),"completion_sha_bad_before_verification_outputs":sha_bad,"stage_B":json.loads((P/"STAGE_B_REVIEW_PLAN.json").read_text(encoding="utf8"))["status"]}
assert not old_bad and mass<1e-12 and strict<1e-12
assert result["perturbation_rows"]==552*3*6*5 and result["case_png"]==result["case_pdf"]==4
assert result["html"]==result["weights"]==0 and result["stage_B"]=="planned_not_started"
(P/"final_verification.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,default=dict),encoding="utf8")
files=sorted(p for p in P.rglob("*") if p.is_file() and p.name!="SHA256SUMS.txt" and p.suffix!=".log" and "__pycache__" not in p.parts);(P/"SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(P).as_posix()}\n" for p in files),encoding="utf8")
print(json.dumps(result,ensure_ascii=False,default=dict))