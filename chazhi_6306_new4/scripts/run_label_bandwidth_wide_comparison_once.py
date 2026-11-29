"""Exclusive 900-second launcher for decoder_wide_bandwidth_comparison_v1."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b/wide_bandwidth_comparison_v1";ATTEMPT=OUT/"attempt.json"
def atomic(p,x):q=p.with_suffix(".tmp");q.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf8");q.replace(p)
def main():
 OUT.mkdir(parents=True,exist_ok=True);record={"task_id":"decoder_wide_bandwidth_comparison_v1","status":"starting","timeout_seconds":900,"formal_B1_started":False}
 try:
  with ATTEMPT.open("x",encoding="utf8") as f:json.dump(record,f,indent=2)
 except FileExistsError:print("Attempt exists; not restarting.");print(ATTEMPT.read_text(encoding="utf8"));return 0
 start=time.perf_counter();env=os.environ.copy();env.update(PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1",RUN_BUDGET_SECONDS="880");so=OUT/"run_stdout.log";se=OUT/"run_stderr.log"
 code="import sys;from pathlib import Path;sys.path.insert(0,str(Path.cwd()/'src'));from label_bandwidth_wide_comparison import run;raise SystemExit(run())"
 try:
  with so.open("w",encoding="utf8") as a,se.open("w",encoding="utf8") as b:p=subprocess.run([sys.executable,"-u","-c",code],cwd=ROOT,env=env,shell=False,stdout=a,stderr=b,timeout=900,check=False)
  record.update(returncode=p.returncode,status="completed" if p.returncode==0 else "child_failed",stdout=str(so),stderr=str(se))
 except subprocess.TimeoutExpired as e:record.update(status="timeout",error=str(e))
 except Exception:record.update(status="launcher_failed",traceback=traceback.format_exc())
 s=OUT/"summary.json"
 if s.exists():record["result"]=json.loads(s.read_text(encoding="utf8"))
 record["elapsed_seconds"]=time.perf_counter()-start;atomic(ATTEMPT,record);print(json.dumps(record,ensure_ascii=False,indent=2));return 0 if record["status"]=="completed" else 1
if __name__=="__main__":raise SystemExit(main())