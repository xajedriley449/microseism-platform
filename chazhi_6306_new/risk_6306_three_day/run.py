"""Run the fixed three-day 6306 experiment from the original project root."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
import torch
from filelock import FileLock

from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy import common
from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy._vendor.data import sha, read_json
from . import data, network, evaluate

SEEDS = (42, 43, 44)
SETTINGS = dict(epochs=15, hidden=16, batch_size=16, lr=.001, weight_decay=.0001, threads=4)
ROOT = Path(__file__).resolve().parents[1]
OUT = "output_6306_three_day_v1"


def csv(frame, path):
    temp = path.with_suffix(".pending")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def compare_day1(project, period, folds, dates, high, records):
    """Date-matched day occurrence, each model on its native calendar/grid."""
    old = project/"output_6306_multiscale_v1"/"session_main"
    if not (old/"completed.json").is_file():
        print("Previous next-day caches not found; paired day-1 table omitted.", flush=True)
        return pd.DataFrame(), pd.DataFrame()
    hashes = {k.replace(chr(92), "/"): v for k, v in read_json(old/"completed.json")["hashes"].items()}
    raw = []
    for seed in SEEDS:
        stem = f"field_cache/{period}_seed{seed}_fine"
        meta_path, arr_path = old/(stem+".json"), old/(stem+".npy")
        meta = read_json(meta_path)
        if sha(meta_path) != hashes[stem+".json"] or sha(arr_path) != meta["field_sha256"]:
            raise ValueError(f"Historical forecast identity mismatch: {stem}")
        ids = np.array(meta["identity"]["ids"], dtype=int)
        arr = np.load(arr_path, mmap_mode="r")
        if len(ids) != len(arr) or np.unique(ids).size != len(ids):
            raise ValueError("Bad archive issue indexes")
        common_ids, here, there = np.intersect1d(folds.daily, ids, return_indices=True)
        if not len(common_ids):
            raise ValueError("No day-1 overlap with old experiment")
        for i, j, k in zip(common_ids, here, there):
            raw.append(dict(seed=seed, issue=str(dates[i]), events=int(high[i]),
                            three_day_lead1=evaluate.probability(records[seed][j, 0]),
                            old_fine_nextday=evaluate.probability(arr[k].sum(dtype=np.float64))))
    joined = pd.DataFrame(raw)
    rows = []
    for seed, part in joined.groupby("seed"):
        y = part.events.to_numpy() > 0
        for m in ("three_day_lead1", "old_fine_nextday"):
            p = part[m].to_numpy()
            rows.append(dict(seed=seed, method=m, matched_days=len(y), positive_days=int(y.sum()),
                             ap=evaluate.ap(y, p), brier=np.mean((p-y)**2)))
    return joined, pd.DataFrame(rows)


def run_period(project, out, period, ctx, aux, audit, fold, device, settings, seeds, compare=True):
    folder = out/period
    folder.mkdir(exist_ok=True)
    dates = np.array(ctx["arr"]["dates"], dtype=str)
    views, high, all_counts, volume, catalog, geometry = data.prepare(ctx, aux, fold)
    common.dump(folder/"geometry.json", geometry)
    day_high = high.sum((1, 2, 3))
    np.testing.assert_array_equal(day_high, audit.n_high)
    probs = data.activity_probabilities(audit.n_events.to_numpy(), day_high, fold)
    all_t, all_events, all_spatial, field_paths, records = [], [], [], [], {}
    def evaluate_one(label, field):
        rates = field.sum((2, 3, 4), dtype=np.float64)
        windows = evaluate.temporal_rows(fold, dates, day_high, rates, probs)
        # Identical temporal baselines are evaluated once in the ensemble tables.
        if label != "ensemble":
            windows = windows[windows.method == "network"].copy()
        windows["model_seed"] = str(label)
        all_t.append(windows)
        cases = evaluate.spatial_events(fold, dates, field, high, all_counts, volume, catalog)
        all_spatial.append(evaluate.summaries(cases).assign(model_seed=str(label)))
        all_events.append(cases.assign(model_seed=str(label)))
        return rates
    for seed in seeds:
        task = folder/f"seed{seed}"
        spec = {"root_protocol": sha(out/"protocol.json"), "period": period, "seed": seed}
        common.setup(task, spec)
        path = task/"fields.npy"
        if not common.completed(task):
            field, loss = network.fit_predict(task, views, high, ctx["arr"]["cell_area_m2"], fold, seed, settings, device)
            np.save(path, field)
            common.dump(task/"loss.json", loss)
            common.finish(task)
            del field
        arr = np.load(path, mmap_mode="r")
        records[seed] = evaluate_one(seed, arr)
        field_paths.append(path)
        del arr
    total = np.zeros_like(np.load(field_paths[0], mmap_mode="r"), dtype=np.float64)
    for p in field_paths:
        total += np.load(p, mmap_mode="r")
    ensemble = (total/len(seeds)).astype(np.float32)
    del total
    np.save(folder/"fields_ensemble.npy", ensemble)
    evaluate_one("ensemble", ensemble)
    evaluate.save_maps(folder, dates, fold.daily, ensemble, high, geometry)
    windows = pd.concat(all_t, ignore_index=True)
    metrics = pd.concat([evaluate.score_temporal(part).assign(model_seed=seed)
                         for seed, part in windows.groupby("model_seed")], ignore_index=True)
    csv(windows, folder/"windows.csv")
    csv(metrics, folder/"temporal_metrics.csv")
    csv(pd.concat(all_events, ignore_index=True), folder/"primary_events.csv")
    csv(pd.concat(all_spatial, ignore_index=True), folder/"spatial_and_day_metrics.csv")
    if compare:
        paired, scores = compare_day1(project, period, fold, dates, day_high, records)
        if len(scores):
            csv(paired, folder/"matched_day1.csv")
            csv(scores, folder/"matched_day1_metrics.csv")


def manifest(dates, counts, fold):
    rows = []
    for kind, ids in [("training", fold.train), ("evaluation", fold.daily)]:
        for i in ids:
            rows.append(dict(partition=kind, issue=dates[i], input_start=dates[i-10], input_end=dates[i-1],
                             report_cutoff=dates[i-2], target_end=dates[i+2],
                             primary=int(kind == "evaluation" and i in fold.primary),
                             events=int(counts[i:i+3].sum())))
    return pd.DataFrame(rows)


def archive(out):
    archive_path = out/"three_day_results.zip"
    transient = archive_path.with_suffix(".pending")
    with ZipFile(transient, "w", ZIP_DEFLATED) as z:
        for path in sorted(out.rglob("*")):
            if path.is_file() and path.suffix in (".json", ".csv", ".png", ".npz", ".md"):
                z.write(path, path.relative_to(out))
    transient.replace(archive_path)
    return archive_path


def source_hashes(project):
    roots = [Path(__file__).parent, project/"risk_6306_multiscale"/"_engine"/"_compat"]
    return {p.relative_to(project).as_posix(): sha(p) for root in roots for p in sorted(root.rglob("*.py"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=["check", "audit", "run"], default="run")
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.action == "check":
        import unittest
        from . import test_three_day
        suite = unittest.defaultTestLoader.loadTestsFromModule(test_three_day)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
        return
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Activate env2 or specify --device cpu.")
    project, out = ROOT, ROOT/OUT
    with FileLock(str(out)+".lock", timeout=0):
        ctx, aux, audit = data.load(project)
        dates = np.asarray(ctx["arr"]["dates"], dtype=str)
        folds = {key: data.split(dates, *span) for key, span in data.PERIODS.items()}
        counts = audit.n_high.to_numpy()
        spec = dict(task="direct three-day daily count field", threshold_J=1e5, settings=SETTINGS, seeds=list(SEEDS),
                    folds=data.PERIODS, history_days=10, horizon_days=3, training_stride=3,
                    daily_issue_stride=1, primary_stride=3, code=source_hashes(project),
                    inputs={str(Path(k).relative_to(project).as_posix()): v for k, v in ctx["fingerprints"].items()},
                    device=common.environment(device), grading="retrospective exploratory; catalogue status unknown")
        # JSON roundtrip preserves the representation used by the repository protocol guard.
        import json
        common.setup(out, json.loads(json.dumps(spec, ensure_ascii=False)))
        report = []
        for key, fold in folds.items():
            actual = (len(fold.train), len(fold.primary), int(data.target(counts, fold.primary).sum()))
            expected = {"A": (347, 60, 4), "B": (407, 67, 6)}[key]
            if actual != expected:
                raise ValueError(f"{key} window/event mismatch: {actual} vs {expected}")
            report.append(dict(period=key, training_windows=actual[0], daily_eval_origins=len(fold.daily),
                               primary_windows=actual[1], primary_events=actual[2]))
            directory = out/key
            directory.mkdir(exist_ok=True)
            csv(manifest(dates, counts, fold), directory/"calendar.csv")
        print(pd.DataFrame(report).to_string(index=False), flush=True)
        common.dump(out/"calendar_audit.json", report)
        if args.action == "audit":
            return
        for key, fold in folds.items():
            run_period(project, out, key, ctx, aux, audit, fold, device, SETTINGS, SEEDS)
        note = Path(__file__).with_name("README.md")
        (out/"README.md").write_bytes(note.read_bytes())
        print(f"Completed: {archive(out)}", flush=True)


if __name__ == "__main__":
    main()
