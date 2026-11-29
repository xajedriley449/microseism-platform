"""Exclusive 180-second launcher for one fixed-checkpoint diagnostic."""
from pathlib import Path
import json, os, subprocess, sys, time, traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results/label_bandwidth_stage_b/decoder_5m_error_attribution_v1"
ATTEMPT=OUT/"attempt.json"

def atomic(path, value):
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(path)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    record={"task_id":"decoder_5m_error_attribution_once","status":"starting",
            "timeout_seconds":180,"optimizer_steps":0,"formal_B1_started":False}
    try:
        with ATTEMPT.open("x",encoding="utf8") as f:
            json.dump(record,f,ensure_ascii=False,indent=2)
    except FileExistsError:
        print("Attempt already exists; refusing to restart.")
        print(ATTEMPT.read_text(encoding="utf8"))
        return 0

    started=time.perf_counter()
    env=os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8",PYTHONUNBUFFERED="1",RUN_BUDGET_SECONDS="160")
    stdout=OUT/"run_stdout.log";stderr=OUT/"run_stderr.log"
    code=("import sys; from pathlib import Path; "
          "sys.path.insert(0,str(Path.cwd()/'src')); "
          "from decoder_5m_error_attribution import run; run()")
    try:
        with stdout.open("w",encoding="utf8") as out, stderr.open("w",encoding="utf8") as err:
            proc=subprocess.run([sys.executable,"-u","-c",code],cwd=ROOT,env=env,
                                shell=False,stdout=out,stderr=err,timeout=180,check=False)
        record.update(status="completed" if proc.returncode==0 else "child_failed",
                      returncode=proc.returncode)
    except subprocess.TimeoutExpired as exc:
        record.update(status="timeout",error=str(exc))
    except Exception:
        record.update(status="launcher_failed",traceback=traceback.format_exc())
    record.update(stdout=str(stdout),stderr=str(stderr),elapsed_seconds=time.perf_counter()-started)
    summary=OUT/"summary.json"
    if summary.exists():
        record["result"]=json.loads(summary.read_text(encoding="utf8"))
    atomic(ATTEMPT,record)
    print(json.dumps(record,ensure_ascii=False,indent=2))
    return 0 if record["status"]=="completed" else 1

if __name__=="__main__":
    raise SystemExit(main())