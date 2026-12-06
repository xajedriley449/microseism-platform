"""Run the Dongtan 6306 engineering and monitoring replay."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from archived_reference import compare_archived_reference, score_paper_prior_mix
from data import historical_cases, historical_summary, load_data
from geology import run_geology
from joint import score_joint
from phase import score_early_advance
from report import write_report
from sector_prior import run_sector_prior
from spatial import run_spatial
from temporal import run_temporal


def write_json(path: Path, result: dict) -> None:
    def encode(value):
        if isinstance(value, (Path, pd.Timestamp)):
            return str(value)
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=encode, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def code_fingerprints() -> dict:
    directory = Path(__file__).resolve().parent
    return {
        source.name: hashlib.sha256(source.read_bytes()).hexdigest()
        for source in sorted(directory.iterdir())
        if source.suffix in {".py", ".md"}
    }


def main() -> None:
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=project / "results" / "dongtan_engineering_prior_v3")
    parser.add_argument("--quick", action="store_true",
                        help="Run the component smoke configurations, to a separate output path.")
    args = parser.parse_args()
    destination = args.out.resolve()
    if args.quick and destination == (project / "results" / "dongtan_engineering_prior_v3"):
        parser.error("Use a separate --out path for the smoke run.")
    if destination.exists():
        parser.error(f"Choose a new output path. Already exists: {destination}")
    destination.mkdir(parents=True)
    receipt = {
        "status": "running",
        "quick": args.quick,
        "python": sys.version,
        "system": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "threads": {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "code_sha256": code_fingerprints(),
    }
    write_json(destination / "run_receipt.json", receipt)
    try:
        data = load_data()
        receipt["input_audit"] = data.audit
        write_json(destination / "input_audit.json", data.audit)
        cases = historical_cases(data).astype(object)
        cases.where(cases.notna(), "").to_csv(
            destination / "historical_report_cases.csv", index=False, encoding="utf-8-sig")
        write_json(destination / "historical_evidence_summary.json", historical_summary(data))
        expected_counts = {
            ("train", 10000): 516, ("val", 10000): 36, ("eval", 10000): 139,
            ("train", 100000): 38, ("val", 100000): 6, ("eval", 100000): 10,
        }
        events = data.events
        period_masks = {
            "train": events["day"] < pd.Timestamp("2022-01-01"),
            "val": events["day"].between(pd.Timestamp("2022-01-01"), pd.Timestamp("2022-12-31")),
            "eval": events["day"] >= pd.Timestamp("2023-01-01"),
        }
        for (period, threshold), expected in expected_counts.items():
            found = int((period_masks[period] & (events["energy_j"] >= threshold)).sum())
            if found != expected:
                raise ValueError(f"Cohort mismatch for {period}, {threshold} J: {found} != {expected}")

        print("Running temporal replay", flush=True)
        started = perf_counter()
        temporal = run_temporal(data, destination, quick=args.quick)
        receipt["temporal_seconds"] = round(perf_counter() - started, 3)
        print("Running spatial replay", flush=True)
        started = perf_counter()
        spatial = run_spatial(data, destination, quick=args.quick)
        receipt["spatial_seconds"] = round(perf_counter() - started, 3)
        print("Checking paired joint scores and writing results", flush=True)
        joint = score_joint(data, destination, temporal)
        write_json(destination / "joint_summary.json", joint)
        archived = compare_archived_reference(data, destination)
        write_json(destination / "archived_reference.json", archived)
        paper_mix = score_paper_prior_mix(data, destination)
        write_json(destination / "paper_prior_summary.json", paper_mix)
        phase = score_early_advance(data, destination)
        write_json(destination / "early_advance_summary.json", phase)
        print("Running coal-roof and historical-boundary checks", flush=True)
        run_geology(data, destination, quick=args.quick)
        sector = run_sector_prior(data, destination, quick=args.quick)
        write_report(data, destination, temporal, spatial, joint, archived, paper_mix, phase,
                     sector, quick=args.quick)
        if code_fingerprints() != receipt["code_sha256"]:
            raise RuntimeError("Experiment source files changed during the run. Re-run in a clean output path.")
    except BaseException as error:
        receipt["status"] = "failed"
        receipt["error"] = f"{type(error).__name__}: {error}"
        write_json(destination / "run_receipt.json", receipt)
        raise
    receipt["status"] = "complete"
    receipt["result_files"] = {
        str(path.relative_to(destination)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(destination.rglob("*"))
        if path.is_file() and path.name != "run_receipt.json"
    }
    write_json(destination / "run_receipt.json", receipt)
    print(f"Experiment completed in {destination}", flush=True)


if __name__ == "__main__":
    main()
