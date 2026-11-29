"""Run the one authorized decoder fit attempt with one test gate and 900 s total cap."""
from pathlib import Path
import json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/"results/label_bandwidth_stage_b/decoder_nine_day_fit_once/hash_fixed_attempt";RESULT=OUT/"attempt.json"
def main():
 OUT.mkdir(parents=True,exist_ok=True);record={"task_id":"decoder_nine_day_fit_hashfix_once","status":"starting","returncode":None,"successful_updates":0,"timeout_seconds":900,"python":sys.executable,"formal_B1_started":False}
 try:
  with RESULT.open("x",encoding="utf8") as f:json.dump(record,f,indent=2)
 except FileExistsError:print("Attempt already exists; not launching again.");print(RESULT.read_text(encoding="utf8"));return 0
 start=time.perf_counter();env=os.environ.copy();env.update(PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1")
 try:
  remain=max(1,900-(time.perf_counter()-start));env["RUN_BUDGET_SECONDS"]=str(max(1,remain-10));so=OUT/"run_stdout.log";se=OUT/"run_stderr.log"
  with so.open("w",encoding="utf8") as a,se.open("w",encoding="utf8") as b:p=subprocess.run([sys.executable,"-u",str(ROOT/"scripts/run_label_bandwidth_decoder_fit_child.py")],cwd=ROOT,env=env,shell=False,stdout=a,stderr=b,timeout=remain,check=False)
  record.update(returncode=p.returncode,status="completed" if p.returncode==0 else "child_failed",stdout=str(so),stderr=str(se))
 except subprocess.TimeoutExpired as e:record.update(status="timeout",error=str(e))
 except Exception:record.update(status="launcher_failed",traceback=traceback.format_exc())
 progress=OUT/"progress.json"
 if progress.exists():
  try:record["successful_updates"]=json.loads(progress.read_text(encoding="utf8")).get("successful_updates",0)
  except Exception:pass
 record["elapsed_seconds"]=time.perf_counter()-start;tmp=RESULT.with_suffix(".tmp");tmp.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf8");tmp.replace(RESULT);print(json.dumps(record,ensure_ascii=False,indent=2));return 0 if record["status"]=="completed" else 1
if __name__=="__main__":raise SystemExit(main())