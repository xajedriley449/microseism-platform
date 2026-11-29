"""从正式CSV自动提取主结论方向，避免手工选择或抄数。"""
from pathlib import Path
import csv,json,numpy as np

R=Path(__file__).resolve().parents[1]/"results/rect5m_xyz_main"
def rows(name):return list(csv.DictReader((R/name).open(encoding="utf-8-sig")))

def main():
    summary=rows("seed_summary.csv");pair=rows("paired_differences.csv");perf=rows("performance_benchmark.csv")
    lk={(r["split"],r["model"],r["level"]):r for r in summary};focus=[r for r in pair if r["level"] in ("C","C+D")]
    def negatives(field):return sum(float(r[field])<0 for r in focus)
    out={
      "paired_focus_rows":len(focus),
      "encoder3d_minus_direct_xyz_nll_mean":float(np.mean([float(r["encoder3d_minus_direct_xyz_position_nll_per_event"]) for r in focus])),
      "encoder3d_better_counts_of_12":{"daily_mae":negatives("encoder3d_minus_direct_daily_mae"),"xyz_nll":negatives("encoder3d_minus_direct_xyz_position_nll_per_event"),"xy_nll":negatives("encoder3d_minus_direct_xy_position_nll_per_event"),"height_nll":negatives("encoder3d_minus_direct_conditional_height_nll_per_event")},
      "evaluation_CplusD":{m:{k:float(lk[("evaluation",m,"C+D")][k+"_mean"]) for k in ("daily_mae","poisson_nll_per_day","xyz_position_nll_per_event","xy_position_nll_per_event","conditional_height_nll_per_event","volume_coverage_10pct")} for m in ("gaussian_kde_3d","direct_xyz","encoder3d_xyz")},
      "batch4":{r["model"]:{k:float(r[k]) for k in ("forward_gpu_ms","end_to_end_ms","peak_allocated_MiB")} for r in perf if r["batch"]=="4"}}
    (R/"formal_conclusion_audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print("formal_conclusion_audit_written")
if __name__=="__main__":main()