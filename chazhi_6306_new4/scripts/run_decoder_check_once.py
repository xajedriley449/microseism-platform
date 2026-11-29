"""Launch the decoder smoke check once; no training or shell code."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "label_bandwidth_stage_b" / "decoder_fix_v1"
CHILD = ROOT / "scripts" / "check_label_bandwidth_decoder_v2.py"
RESULT = OUT / "launcher_once_result.json"

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "starting",
        "returncode": None,
        "optimizer_steps_requested": 0,
        "python": sys.executable,
        "pid": os.getpid(),
        "timeout_seconds": 180,
    }
    try:
        with RESULT.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
    except FileExistsError:
        print("Launcher already attempted; not launching again.", flush=True)
        print(RESULT.read_text(encoding="utf-8"), flush=True)
        return 0

    started = time.perf_counter()
    stdout_path = OUT / "launcher_stdout.log"
    stderr_path = OUT / "launcher_stderr.log"
    record.update(stdout=str(stdout_path), stderr=str(stderr_path))
    try:
        record["child_sha256"] = hashlib.sha256(CHILD.read_bytes()).hexdigest()
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        print("Starting one smoke check; timeout is 180 seconds.", flush=True)
        with stdout_path.open("w", encoding="utf-8") as stdout_file, stderr_path.open("w", encoding="utf-8") as stderr_file:
            completed = subprocess.run(
                [sys.executable, "-u", str(CHILD)],
                cwd=str(ROOT), env=env, shell=False,
                stdout=stdout_file, stderr=stderr_file,
                timeout=180, check=False,
            )
        record["returncode"] = completed.returncode
        record["status"] = "completed" if completed.returncode == 0 else "child_failed"
    except subprocess.TimeoutExpired:
        record["status"] = "timeout"
        record["error"] = "The single child check exceeded 180 seconds."
    except KeyboardInterrupt:
        record["status"] = "interrupted"
    except Exception:
        record["status"] = "launcher_failed"
        record["traceback"] = traceback.format_exc()
    finally:
        record["elapsed_seconds"] = time.perf_counter() - started
        temp = RESULT.with_suffix(".tmp")
        temp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(RESULT)
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
    for path in (stdout_path, stderr_path):
        if path.exists():
            print(path.name + " (last 20 lines):", flush=True)
            print("\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]), flush=True)
    return 0 if record["status"] == "completed" else 1

if __name__ == "__main__":
    raise SystemExit(main())