"""Exclusive, single-attempt launcher for the four-group comparison."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b/mid_bandwidth_comparison_v1";ATTEMPT=OUT/"attempt.json"
def main():
 OUT.mkdir(parents=True,exist_ok=True);record={"task_id":"decoder_mid_bandwidth_comparison_v1","status":"starting","returncode":None,"timeout_seconds":900,"formal_B1_started":False}
 try:
  with ATTEMPT.open("x",encoding="utf8") as f:json.dump(record,f,indent=2)
 except FileExistsError:print("Attempt exists; not restarting.");print(ATTEMPT.read_text(encoding="utf8"));return 0
 start=time.perf_counter();env=os.environ.copy();env.update(PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1",RUN_BUDGET_SECONDS="880");so=OUT/"run_stdout.log";se=OUT/"run_stderr.log"
 try:
  with so.open("w",encoding="utf8") as a,se.open("w",encoding="utf8") as b:p=subprocess.run([sys.executable,"-u",str(ROOT/"scripts/run_label_bandwidth_mid_comparison_child.py")],cwd=ROOT,env=env,shell=False,stdout=a,stderr=b,timeout=900,check=False)
  record.update(returncode=p.returncode,status="completed" if p.returncode==0 else "child_failed",stdout=str(so),stderr=str(se))
 except subprocess.TimeoutExpired as e:record.update(status="timeout",error=str(e))
 except Exception:record.update(status="launcher_failed",traceback=traceback.format_exc())
 for p in (OUT/"summary.json",OUT/"failure.json"):
  if p.exists():record["result"]=json.loads(p.read_text(encoding="utf8"));break
 record["elapsed_seconds"]=time.perf_counter()-start;q=ATTEMPT.with_suffix(".tmp");q.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf8");q.replace(ATTEMPT);print(json.dumps(record,ensure_ascii=False,indent=2));return 0 if record["status"]=="completed" else 1
if __name__=="__main__":raise SystemExit(main())