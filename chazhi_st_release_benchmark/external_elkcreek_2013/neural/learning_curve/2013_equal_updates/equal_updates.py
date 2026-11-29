"""Give the fixed January 2013 low-label arm the same maximum update count as the full-label arm."""

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


OUT = Path(__file__).resolve().parent
CURVE = OUT.parent
sys.path.insert(0, str(CURVE))

from learning_curve import DEVICE, EPISODES, base, old_fit, paired_intervals, read_json, select_fields, torch


SITE = "2013"
ROOT = EPISODES[SITE]


def make_protocol():
    plan = read_json(CURVE / "protocol.json")
    budgets = plan["episodes"][SITE]["budgets"]
    steps = math.ceil(budgets["p1000"]["positive_days"] / base.SETTINGS["batch"])
    paths = (Path(__file__), CURVE / "protocol.json", CURVE / "learning_curve.py",
             CURVE.parent / "triview.py", ROOT / "development.npz",
             CURVE / SITE / "p125/frozen.json", old_fit(SITE) / "frozen.json")
    return {"status": "Post-primary replay diagnosis. Target dates had already been scored.",
            "design": "Use the exact p125 33-day label mask, same architecture, optimizer, seeds, history, validation labels and stopping rules measured in p100-sized optimizer-update intervals.",
            "comparison": ["original_p125", "original_p100", "grid_band"], "low_label_mask": budgets["p125"],
            "max_updates": steps * base.SETTINGS["epochs"], "validation_cadence_updates": steps,
            "min_delta": base.SETTINGS["min_delta"], "patience_updates": steps * base.SETTINGS["patience"],
            "seeds": base.SETTINGS["seeds"], "backend": "CPU native convolution, four intra-op threads, one worker per seed",
            "source_sha256": {str(path.resolve()): base.sha(path) for path in paths}}


def check_protocol():
    locked = OUT / "protocol.json"
    expected = make_protocol()
    if not locked.exists() or read_json(locked) != expected:
        raise ValueError("Missing or changed frozen equal-update protocol")
    return expected


def fit_seed(seed, plan):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = base.load_data(ROOT / "development.npz", development=True)
    views, targets = base.tensor_data(data, DEVICE)
    mask = plan["low_label_mask"]
    train = np.flatnonzero((data.split == "train") & np.isin(data.date, mask["label_dates"]))
    if len(train) != mask["positive_days"] or int(data.counts[train].sum()) != mask["events"]:
        raise ValueError("Selected training data differ from the locked p125 fit")
    positives = data.counts.reshape(len(data.date), -1).sum(1) > 0
    validation = np.flatnonzero((data.split == "validation") & positives)
    val_tensor = torch.as_tensor(validation)
    weight = float(data.counts[train].sum() / len(train))
    model = base.TriView().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=base.SETTINGS["learning_rate"],
                                  weight_decay=base.SETTINGS["weight_decay"])
    best = base.loss_np(base.prediction(model, views, val_tensor), data.counts[validation])
    best_update, begin = 0, perf_counter()
    curve = [{"seed": seed, "updates": 0, "validation_mass_nll": best}]
    checkpoint = OUT / f"seed_{seed}.pt"
    torch.save(model.state_dict(), checkpoint)
    cadence = plan["validation_cadence_updates"]
    batches = iter(())
    for update in range(1, plan["max_updates"] + 1):
        batch = next(batches, None)
        if batch is None:
            batches = iter(torch.as_tensor(rng.permutation(train)).split(base.SETTINGS["batch"]))
            batch = next(batches)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        p = model(tuple(view[batch] for view in views))
        loss = -(torch.log(p) * targets[batch]).sum() / (weight * len(batch))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), base.SETTINGS["grad_clip"])
        optimizer.step()
        if update % cadence:
            continue
        nll = base.loss_np(base.prediction(model, views, val_tensor), data.counts[validation])
        curve.append({"seed": seed, "updates": update, "validation_mass_nll": nll})
        if nll < best - plan["min_delta"]:
            best, best_update = nll, update
            torch.save(model.state_dict(), checkpoint)
        if update % (5 * cadence) == 0:
            print(f"seed {seed}, {update} updates, best at {best_update}: {best:.6f}", flush=True)
        if update - best_update >= plan["patience_updates"]:
            break
    run = {"seed": seed, "checkpoint": checkpoint.name, "sha256": base.sha(checkpoint),
           "best_update": best_update, "actual_updates": update, "validation_mass_nll": best,
           "elapsed_seconds": perf_counter() - begin}
    base.json_file(OUT / f"done_{seed}.json", run)
    base.write_rows(OUT / f"curve_{seed}.csv", curve)
    print(f"sealed seed {seed} at update {best_update}; total updates {update}", flush=True)


def fit():
    path = OUT / "protocol.json"
    if not path.exists():
        base.json_file(path, make_protocol())
    plan = check_protocol()
    for seed in plan["seeds"]:
        if not (OUT / f"done_{seed}.json").exists():
            subprocess.run([sys.executable, "-X", "faulthandler", "-B", str(Path(__file__)), "seed", str(seed)], check=True)
    runs = [read_json(OUT / f"done_{seed}.json") for seed in plan["seeds"]]
    if any(base.sha(OUT / run["checkpoint"]) != run["sha256"] for run in runs):
        raise ValueError("Changed fit checkpoint")
    base.json_file(OUT / "frozen.json", {"protocol_sha256": base.sha(path), "runs": runs})


def score():
    frozen = read_json(OUT / "frozen.json")
    if frozen["protocol_sha256"] != base.sha(OUT / "protocol.json"):
        raise ValueError("Changed frozen inference protocol")
    check_protocol()
    for run in frozen["runs"]:
        if base.sha(OUT / run["checkpoint"]) != run["sha256"]:
            raise ValueError("Changed validation-selected weights")
    test = base.load_data(ROOT / "test.npz", development=False)
    n = len(test.date)
    avg = base.frozen_ensemble(test, np.arange(n), DEVICE, OUT, frozen["runs"])
    candidate = base.day_scores(test.date, "test", test.counts, avg)
    base.write_rows(OUT / "daily.csv", candidate)
    with (CURVE / SITE / "test_daily.csv").open(encoding="utf-8-sig", newline="") as file:
        earlier = [row for row in csv.DictReader(file) if row["seed"] == "ensemble"]
    aliases = {"original_p125": "p125", "original_p100": "p1000"}
    references = {label: [row for row in earlier if row["budget"] == budget] for label, budget in aliases.items()}
    for rows in references.values():
        old = [(row["date"], int(row["n_events"])) for row in rows]
        if old != [(row["date"], row["n_events"]) for row in candidate]:
            raise ValueError("Original score dates or targets differ")
    references["grid_band"] = base.day_scores(test.date, "test", test.counts,
              select_fields(ROOT / "grid_fields.npz", "grid_band", test.date))
    base.write_rows(OUT / "paired_intervals.csv", paired_intervals(test, {"equal_updates_p125": candidate}, references))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "seed", "score"))
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    if args.stage == "fit":
        fit()
    elif args.stage == "score":
        score()
    else:
        plan = check_protocol()
        if args.seed not in plan["seeds"]:
            raise ValueError("Unknown planned seed")
        fit_seed(args.seed, plan)


if __name__ == "__main__":
    main()
