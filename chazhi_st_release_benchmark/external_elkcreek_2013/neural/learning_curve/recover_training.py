"""Resume the frozen learning curve using independent Windows CPU processes."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from learning_curve import BUDGETS, DEVICE, EPISODES, OUT, base, read_json

import numpy as np
import torch


def verify_sources(protocol, episode):
    for file, expected in protocol["episodes"][episode]["sources"].items():
        if base.sha(Path(file)) != expected:
            raise ValueError(f"Source differs from the locked protocol: {file}")
    for file, expected in protocol["source_sha256"].items():
        path = (OUT if file == "learning_curve.py" else OUT.parent) / file
        if base.sha(path) != expected:
            raise ValueError(f"Training code differs from the locked protocol: {file}")
    if protocol["settings"] != base.SETTINGS:
        raise ValueError("Changed model settings")


def train_worker(episode, budget, seed, backend, protocol):
    verify_sources(protocol, episode)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = backend == "mkldnn"
    torch.use_deterministic_algorithms(True)
    data = base.load_data(EPISODES[episode] / "development.npz", development=True)
    record = protocol["episodes"][episode]["budgets"][budget]
    keep = (data.split == "train") & np.isin(data.date, record["label_dates"])
    if int(keep.sum()) != record["positive_days"] or int(data.counts[keep].sum()) != record["events"]:
        raise ValueError("Loaded split does not match the locked supervision days")
    mask = data.split.copy()
    mask[(mask == "train") & ~keep] = "masked"
    directory = OUT / episode / budget
    run, curve = base.fit_seed(base.Cohort(data.date, mask, data.views, data.counts), DEVICE, seed, directory)
    run["optimizer_steps"] = curve[-1]["epoch"] * ((record["positive_days"] + base.SETTINGS["batch"] - 1)
                                                   // base.SETTINGS["batch"])
    run["backend"] = backend
    base.json_file(directory / f"isolated_{seed}.json", {"run": run, "curve": curve})


def resume(protocol):
    protocol_hash = base.sha(OUT / "protocol.json")
    audit = OUT / "execution_recovery.json"
    if not audit.exists():
        base.json_file(audit, {"reason": "Windows CPU worker access violation before score.",
                               "preserved_plan_sha256": protocol_hash,
                               "launcher_sha256": base.sha(Path(__file__)),
                               "fallback": "Retry a failed isolated seed with MKLDNN disabled, retaining CPU precision and locked model/data choices.",
                               "jobs": []})
    records = read_json(audit)
    if records["preserved_plan_sha256"] != protocol_hash or records["launcher_sha256"] != base.sha(Path(__file__)):
        raise ValueError("Resume launcher or locked protocol differs from recorded state")
    for episode in EPISODES:
        verify_sources(protocol, episode)
        for budget in BUDGETS:
            directory = OUT / episode / budget
            frozen = directory / "frozen.json"
            if budget == "p1000" or frozen.exists():
                continue
            directory.mkdir(parents=True, exist_ok=True)
            runs, curves = [], []
            for seed in base.SETTINGS["seeds"]:
                record_path = directory / f"isolated_{seed}.json"
                if not record_path.exists():
                    for backend in ("mkldnn", "native"):
                        proc = subprocess.run([sys.executable, "-X", "faulthandler", "-B", str(Path(__file__).resolve()),
                                              "--worker", episode, budget, str(seed), backend],
                                              env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
                        records["jobs"].append({"episode": episode, "budget": budget, "seed": seed,
                                                "backend": backend, "exit_code": proc.returncode})
                        base.json_file(audit, records)
                        if proc.returncode == 0 and record_path.exists():
                            break
                    else:
                        raise RuntimeError(f"Both CPU backends failed at {episode} {budget} seed {seed}")
                result = read_json(record_path)
                run = result["run"]
                if run["seed"] != seed or base.sha(directory / run["checkpoint"]) != run["sha256"]:
                    raise ValueError(f"Invalid isolated fit artifact for {episode} {budget} seed {seed}")
                runs.append(run)
                curves.extend(result["curve"])
            base.write_rows(directory / "fit_curve.csv", curves)
            base.json_file(frozen, {"runs": runs, "budget": protocol["episodes"][episode]["budgets"][budget],
                                    "protocol_sha256": protocol_hash})
            print(f"CPU-isolated fit sealed for {episode} {budget}", flush=True)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--worker", nargs=4)
    selection = args.parse_args()
    protocol = read_json(OUT / "protocol.json")
    if selection.worker:
        episode, budget, seed, backend = selection.worker
        train_worker(episode, budget, int(seed), backend, protocol)
    else:
        resume(protocol)


if __name__ == "__main__":
    main()
