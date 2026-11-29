"""正式主线最终只读交付审计。"""
from pathlib import Path
import hashlib,json,os

ROOT=Path(__file__).resolve().parents[1];R=ROOT/"results/rect5m_xyz_main";P=R/"paper_figures"
def main():
    cfg=json.loads((ROOT/"config/methods.json").read_text(encoding="utf8"))
    num=json.loads((R/"final_numeric_audit.json").read_text(encoding="utf8"))
    vis=json.loads((P/"formal_visual_acceptance.json").read_text(encoding="utf8"))
    base=json.loads((R/"pre_resume_protected_sha256.json").read_text(encoding="utf8"))
    protected=all((ROOT/k).exists() and hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v for k,v in base.items())
    processes=[]
    try:
        import psutil
        for q in psutil.process_iter(("pid","name","cmdline")):
            cmd=" ".join(q.info.get("cmdline") or [])
            if q.info["pid"]!=os.getpid() and "run_rect5m_xyz_main.py" in cmd:processes.append({"pid":q.info["pid"],"name":q.info["name"],"cmdline":cmd})
    except Exception as exc:processes=[{"process_check_error":str(exc)}]
    out={"status":cfg["status"],"evaluation_status":cfg["evaluation_status"],
        "checkpoint_count":len(list(R.glob("*_seed*.pt"))),"active_mainline_processes":processes,
        "protected_33_unchanged":protected,"metrics_rows":num["rows"]["metrics"],
        "unique_D_source_rows":num["unique_D_source_rows"],"nll_decomposition_max_abs":num["nll_decomposition_max_abs"],
        "formal_png_count":vis["formal_png_count"],"formal_pdf_count":vis["formal_pdf_count"],
        "png_acceptance":vis["all_png_600dpi_opaque_white"],"pdf_acceptance":vis["all_pdf_15p8cm_fonts_embedded"],
        "html_count":len(list(R.rglob("*.html"))),"stop_condition_satisfied":cfg["status"]=="completed_and_stopped" and not processes}
    (R/"final_delivery_audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print("final_delivery_audit_written")
if __name__=="__main__":main()