"""Bounded input ablation: reuse all-channel fits, add count/energy fits only.
Run from the project root: python risk_6306_levels/finish_6306.py run
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROJECT, digest, load_data, fit_scales, save_json, truth
from prepare_6306_levels import render
from run_6306_levels import (select_period, identity, code_identity,
                             validate_arrays, LEVELS)

HERE = Path(__file__).resolve().parent
SETTINGS = dict(epochs=15, batch_size=16, hidden=16, lr=0.001,
                weight_decay=0.0001, threads=4)
MODES = ("all", "count", "energy")
ADDON_FILES = ("finish_6306.py", "finish_6306_report.py", "test_finish_6306.py",
               "run_finish_6306.ps1", "FINISH_6306.md")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run_name(period, mode, seed):
    return f"train_{period}_high_{mode}_seed{seed}"


def immutable_files(folder):
    names = ("run_config.json", "training_summary.json", "completed.json",
             "loss_log.csv", "last_model.pth", "evaluation/predictions.npz",
             "evaluation/summary.json", "evaluation/daily_metrics.csv")
    return {name: digest(folder/name) for name in names}


def verify_run(folder, period, mode, seed, ctx):
    """No pickle loading. Check provenance, chronology, scales, labels and predictions."""
    folder = Path(folder)
    for name in ("completed.json", "training_summary.json", "evaluation/predictions.npz"):
        require((folder/name).is_file(), f"Incomplete run: {folder}/{name}; retain it, use a NEW session directory.")
    cfg = read_json(folder/"run_config.json")
    training = read_json(folder/"training_summary.json")
    completed = read_json(folder/"completed.json")
    expected = dict(SETTINGS, action="train", task="high", input_mode=mode,
                    period=period, seed=seed)
    for key, value in expected.items():
        require(cfg.get(key) == value, f"Run setting mismatch {folder}: {key}")
    require(cfg.get("checkpoint") is None, f"Unexpected checkpoint initialization: {folder}")
    require(completed.get("action") == "train" and completed.get("period") == period,
            f"Invalid completion record: {folder}")
    for obj in (cfg, training):
        require(obj.get("identity") == ctx["identity"], f"Dataset mismatch: {folder}")
        require(obj.get("code_identity") == ctx["code_identity"], f"Core code changed: {folder}")
    for key in ("task", "input_mode", "period", "seed", "epochs", "hidden"):
        require(training.get(key) == expected[key], f"Training summary mismatch: {folder}/{key}")
    ti, ei = select_period(ctx["samples"], period)
    np.testing.assert_array_equal(training["train_ids"], ti)
    np.testing.assert_array_equal(training["eval_ids"], ei)
    arr, length = ctx["arr"], ctx["cfg"]["seq_len"]
    np.testing.assert_allclose(training["scales"], fit_scales(arr["inputs"], ti, length), rtol=1e-6)
    for key, value in dict(train_target_start=str(arr["dates"][ti[0]]),
                           train_target_end=str(arr["dates"][ti[-1]]),
                           evaluation_start=str(arr["dates"][ei[0]]),
                           evaluation_end=str(arr["dates"][ei[-1]])).items():
        require(cfg.get(key) == value, f"Date boundary mismatch: {folder}/{key}")
    log = pd.read_csv(folder/"loss_log.csv")
    np.testing.assert_array_equal(log.epoch, np.arange(1, SETTINGS["epochs"]+1))
    require(np.isfinite(log.train_bce).all(), f"Nonfinite loss: {folder}")
    with np.load(folder/"evaluation/predictions.npz", allow_pickle=False) as z:
        p = {k: z[k].copy() for k in z.files}
    np.testing.assert_array_equal(p["level_names"], ["ge1e5"])
    for key in ("dates", "x_edges", "y_edges"):
        expected_value = arr[key][ei] if key == "dates" else arr[key]
        np.testing.assert_array_equal(p[key], expected_value)
    np.testing.assert_array_equal(p["targets"], arr["target"][ei, 1:2])
    np.testing.assert_array_equal(p["event_counts"], arr["event_counts"][ei, 1:2])
    require(p["scores"].shape == p["targets"].shape, f"Prediction shape mismatch: {folder}")
    require(np.isfinite(p["scores"]).all() and ((p["scores"] >= 0) & (p["scores"] <= 1)).all(),
            f"Invalid model probabilities: {folder}")
    return p["scores"][:, 0], immutable_files(folder)


def audit_data(data, source):
    cfg, arr, samples, _ = load_data(data)
    validate_arrays(arr)
    require(cfg.get("thresholds_J") == [10000., 100000.] and cfg.get("seq_len") == 10,
            "This supplement requires the existing two thresholds and 10-day history.")
    require(cfg.get("channels") == ["all_event_count_per_ha", "low_energy_J_per_ha", "high_energy_J_per_ha"],
            "Unexpected input channels.")
    require(cfg.get("coverage") in ("exploratory", "strict"), "Unknown coverage policy")
    source = Path(source)
    source_hashes = {name: digest(source/name) for name in cfg["source_hashes"]}
    require(source_hashes == cfg["source_hashes"], "Clean source changed; do not mix old fits with new data.")
    dates = arr["dates"].astype(str)
    require(len(dates) > 10 and list(dates) == pd.date_range(str(dates[0]), str(dates[-1])).strftime("%Y-%m-%d").tolist(),
            "Dataset must have one frame per calendar day.")
    require(len(samples) == len(dates), "Sample calendar length mismatch")
    np.testing.assert_array_equal(samples.target_index, np.arange(len(dates)))
    np.testing.assert_array_equal(samples.target_date.astype(str), dates)
    xe, ye = arr["x_edges"], arr["y_edges"]
    require(np.isfinite(xe).all() and np.isfinite(ye).all() and (np.diff(xe) > 0).all()
            and (np.diff(ye) > 0).all(), "Invalid spatial grid")
    expected_shape = (len(dates), 3, len(ye)-1, len(xe)-1)
    require(arr["inputs"].shape == expected_shape, "Input/grid shape mismatch")
    daily = pd.read_csv(Path(data)/"daily_audit.csv", keep_default_na=False)
    np.testing.assert_array_equal(daily.date.astype(str), dates)
    require(daily.monitoring_status.isin(["normal", "missing", "unknown"]).all(), "Invalid monitoring status")
    length = cfg["seq_len"]
    for row in samples[samples.usable].itertuples(index=False):
        i = int(row.target_index)
        require(i >= length and row.input_start == dates[i-length] and row.input_end == dates[i-1],
                f"Noncausal or incorrect history: {row.target_date}")
        block = daily.iloc[i-length:i+1]
        bad = block.monitoring_status.eq("missing") | block.n_outside_grid.gt(0)
        bad |= block.catalog_edge_day.map(truth) & block.monitoring_status.ne("normal")
        if cfg["coverage"] == "strict":
            bad |= block.monitoring_status.ne("normal")
        require(not bad.any(), f"Usable sample violates monitoring policy: {row.target_date}")
    events = pd.read_csv(source/"events_selected.csv")
    require(set(["event_id", "date", "x", "y", "energy_J"]).issubset(events), "Missing event fields")
    require(events.event_id.notna().all() and not events.event_id.duplicated().any(), "Missing/duplicate event IDs")
    require(np.isfinite(events[["x", "y", "energy_J"]].to_numpy(float)).all()
            and (events.energy_J >= 0).all(), "Invalid event coordinates/energy")
    require(events.date.isin(dates).all(), "Event outside prepared calendar")
    inside = events.x.between(xe[0], xe[-1]) & events.y.between(ye[0], ye[-1])
    groups = dict(tuple(events.groupby("date", sort=False)))
    area = np.outer(np.diff(ye), np.diff(xe))
    for i, date in enumerate(dates):
        group = groups.get(date, events.iloc[:0])
        good = group[group.x.between(xe[0], xe[-1]) & group.y.between(ye[0], ye[-1])]
        require(int(daily.iloc[i].n_events) == len(group)
                and int(daily.iloc[i].n_outside_grid) == len(group)-len(good), f"Daily count mismatch: {date}")
        require(int(daily.iloc[i].n_high) == int((group.energy_J >= 1e5).sum()), f"Daily high count mismatch: {date}")
        # Independent hard-label reconstruction; no temporal decay or kernel in targets.
        n = np.zeros_like(arr["event_counts"][i])
        ix = np.minimum(np.searchsorted(xe, good.x, side="right")-1, len(xe)-2)
        iy = np.minimum(np.searchsorted(ye, good.y, side="right")-1, len(ye)-2)
        for level, cutoff in enumerate((1e4, 1e5)):
            take = good.energy_J.to_numpy() >= cutoff
            np.add.at(n[level], (iy[take], ix[take]), 1)
        np.testing.assert_array_equal(n, arr["event_counts"][i], err_msg=f"Target is not future-day-only: {date}")
        # Rebuild daily input from that day's unique events, preventing carry-over and duplicate accumulation.
        expected_input, _ = render(good, xe, ye, cfg["sigma_m"], cfg["threshold_J"])
        np.testing.assert_allclose(arr["inputs"][i], expected_input*10000/area,
                                   rtol=2e-5, atol=2e-6, err_msg=f"Historical input reconstruction: {date}")
    ctx = dict(cfg=cfg, arr=arr, samples=samples, events=events[inside].copy(),
               identity=identity(data), code_identity=code_identity(), source_hashes=source_hashes)
    summary = dict(calendar_days=len(dates), source_events=len(events), in_grid_events=int(inside.sum()),
                   monitoring_days=daily.monitoring_status.value_counts().to_dict(), periods={})
    for period in ("A", "B"):
        ti, ei = select_period(samples, period)
        summary["periods"][period] = dict(train_days=len(ti), evaluation_days=len(ei),
            high_events=int(arr["event_counts"][ei, 1].sum()),
            high_event_days=int(arr["target"][ei, 1].any((1, 2)).sum()),
            train_end=str(dates[ti[-1]]), evaluation_start=str(dates[ei[0]]), evaluation_end=str(dates[ei[-1]]))
    return ctx, summary


def lock_session(session, ctx):
    session = Path(session)
    frozen = dict(version=1, identity=ctx["identity"], code_identity=ctx["code_identity"],
                  source_hashes=ctx["source_hashes"], settings=SETTINGS,
                  addon_hashes={n: digest(HERE/n) for n in ADDON_FILES},
                  helper_hashes={n: digest(HERE/n) for n in ("prepare_6306_levels.py", "review_6306_thesis.py")},
                  allowed_seeds=[42, 43, 44], allowed_new_modes=["count", "energy"],
                  max_new_fits=12, main_area_budget=0.10,
                  target="Next calendar day, E>=1e5 J; spatial prioritization, uncalibrated")
    if (session/"protocol.json").exists():
        require(read_json(session/"protocol.json") == frozen, "Frozen protocol changed; use a NEW --session, retain previous outputs.")
    else:
        require(not session.exists() or not any(session.iterdir()), "Nonempty session without protocol; choose a new directory.")
        session.mkdir(parents=True, exist_ok=True)
        save_json(session/"protocol.json", frozen)


def validate_references(args, ctx, seeds):
    rows = []
    for period in ("A", "B"):
        for seed in seeds:
            folder = args.runs/run_name(period, "all", seed)
            _, hashes = verify_run(folder, period, "all", seed, ctx)
            rows.append(dict(period=period, seed=seed, folder=str(folder.resolve()), hashes=hashes))
    return rows


def train_missing(args, ctx, seeds):
    # Validate ALL pending jobs before starting any expensive work.
    pending = []
    for period in ("A", "B"):
        for seed in seeds:
            for mode in ("count", "energy"):
                dest = args.session/run_name(period, mode, seed)
                if dest.exists() and any(dest.iterdir()):
                    verify_run(dest, period, mode, seed, ctx)
                    print(f"Verified existing fit, reuse: {dest.name}", flush=True)
                else:
                    pending.append((period, seed, mode, dest))
    print(f"New fits: {len(pending)}; original all-channel fits reused.", flush=True)
    for period, seed, mode, dest in pending:
        command = [sys.executable, str(HERE/"run_6306_levels.py"), "train", "--data", str(args.data),
                   "--period", period, "--task", "high", "--input-mode", mode, "--seed", str(seed),
                   "--output", str(dest), "--device", args.device]
        for key, value in SETTINGS.items():
            command.extend(["--"+key.replace("_", "-"), str(value)])
        print("Running: " + subprocess.list2cmdline(command), flush=True)
        # shell=False preserves quoted paths, and the existing training program prints all epochs.
        subprocess.run(command, check=True, cwd=PROJECT)
        verify_run(dest, period, mode, seed, ctx)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "run", "report"))
    parser.add_argument("--data", type=Path, default=PROJECT/"input_6306_levels")
    parser.add_argument("--source", type=Path, default=PROJECT/"input_6306_daily_xy")
    parser.add_argument("--runs", type=Path, default=PROJECT/"output_6306_levels")
    parser.add_argument("--session", type=Path, default=PROJECT/"output_6306_levels/finish_input_ablation_v1")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--three-seeds", action="store_true", help="Explicitly extend to seeds42/43/44; at most12 new fits total")
    args = parser.parse_args()
    for name in ("data", "source", "runs", "session"):
        setattr(args, name, getattr(args, name).resolve())
    seeds = (42, 43, 44) if args.three_seeds else (42,)
    print("Auditing sources, daily inputs, future-only labels, dates and existing checkpoints...", flush=True)
    ctx, summary = audit_data(args.data, args.source)
    references = validate_references(args, ctx, seeds)
    lock_session(args.session, ctx)
    ref_file = args.session/("references_"+"_".join(map(str, seeds))+".json")
    if ref_file.exists():
        require(read_json(ref_file) == references, "An existing all-channel run changed since the audit.")
    else:
        save_json(ref_file, references)
    save_json(args.session/"audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if args.action == "audit":
        print("AUDIT PASSED. No training was started.", flush=True)
        return
    if args.action == "run":
        train_missing(args, ctx, seeds)
    from finish_6306_report import build_report
    out = args.session/("report_seed"+"_".join(map(str, seeds))+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    build_report(args.runs, args.session, out, ctx, seeds)
    print(f"FINISHED. Read: {out/'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
