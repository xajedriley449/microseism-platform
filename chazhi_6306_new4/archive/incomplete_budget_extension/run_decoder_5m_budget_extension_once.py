"""Exclusive 900-second launcher for decoder_5m_budget_extension_once."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/label_bandwidth_stage_b/decoder_5m_budget_extension_v1"
ATTEMPT = OUT / "attempt.json"
TASK = "decoder_5m_budget_extension_once"


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    record = {
        "task_id": TASK,
        "status": "starting",
        "timeout_seconds": 900,
        "child_soft_timeout_seconds": 880,
        "formal_B1_started": False,
    }
    try:
        with ATTEMPT.open("x", encoding="utf8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
    except FileExistsError:
        print("Attempt already exists; refusing to restart.")
        print(ATTEMPT.read_text(encoding="utf8"))
        return 0

    started = time.perf_counter()
    environment = os.environ.copy()
    environment.update(
        PYTHONIOENCODING="utf-8",
        PYTHONUNBUFFERED="1",
        RUN_BUDGET_SECONDS="880",
        PYTHONPATH=str(ROOT / "src") + os.pathsep + environment.get("PYTHONPATH", ""),
    )
    stdout = OUT / "run_stdout.log"
    stderr = OUT / "run_stderr.log"
    child = ROOT / "scripts/run_decoder_5m_budget_extension_child.py"
    try:
        with stdout.open("w", encoding="utf8") as out, stderr.open("w", encoding="utf8") as err:
            process = subprocess.run(
                [sys.executable, "-u", str(child)],
                cwd=ROOT,
                env=environment,
                shell=False,
                stdout=out,
                stderr=err,
                timeout=900,
                check=False,
            )
        record.update(
            status="completed" if process.returncode == 0 else "child_failed",
            returncode=process.returncode,
        )
    except subprocess.TimeoutExpired as exc:
        record.update(status="timeout", returncode=124, error=str(exc))
    except Exception:
        record.update(status="launcher_failed", returncode=1, traceback=traceback.format_exc())
    record.update(
        stdout=str(stdout),
        stderr=str(stderr),
        elapsed_seconds=time.perf_counter() - started,
    )
    summary_path = OUT / "summary.json"
    if summary_path.exists():
        record["result"] = json.loads(summary_path.read_text(encoding="utf8"))
    atomic(ATTEMPT, record)
    print(json.dumps(record, ensure_ascii=False, indent=2))
    return 0 if record["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())