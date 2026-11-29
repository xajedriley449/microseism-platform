import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import label_bandwidth_stage_b as b
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("--preflight",action="store_true");p.add_argument("--fit-check",action="store_true");p.add_argument("--repair-v2-preflight",action="store_true");p.add_argument("--repair-v2",action="store_true");p.add_argument("--repair-v2-finalize",action="store_true");p.add_argument("--resume",action="store_true");p.add_argument("--finalize-only",action="store_true");a=p.parse_args()
 if a.preflight:print(b.preflight())
 elif a.fit_check:print(b.fit_check()[0])
 elif a.repair_v2_preflight:print(b.repair_preflight())
 elif a.repair_v2:print(b.repair_run()[0])
 elif a.repair_v2_finalize:print(b.repair_finalize())
 elif a.resume:raise SystemExit("B1 runner is gated until fit_check_passed is observed")
 elif a.finalize_only:raise SystemExit("No completed B1 outputs to finalize")
 else:raise SystemExit("choose --preflight, --fit-check, --resume, or --finalize-only")