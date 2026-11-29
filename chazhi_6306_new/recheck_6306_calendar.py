"""6306 calendar sensitivity. Run in the original project using env2."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import json
import shutil

import numpy as np
import pandas as pd

ARMS = ("fine", "multiscale")
SEEDS = (42, 43, 44)
COHORTS = ("original", "history_screen", "full_calendar")
KEY = ["period", "seed", "model", "method", "scale"]
FOCUS = ["predicted_events", "day_ap", "day_brier", "poisson_nll_per_day",
         "joint_conditional_nll", "xyz_conditional_nll", "time_given_xyz_conditional_nll",
         "joint_information_gain_bits", "time_top1_recall", "xyz_coverage_0.05", "txyz_coverage_0.05"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def save_csv(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def calendar(samples, outside):
    cols = ["target_index", "target_date", "input_start", "input_end", "usable", "reason", "n_high"]
    cal = samples.loc[samples.target_date.between("2023-01-01", "2024-01-17"), cols].copy()
    dates = pd.to_datetime(cal.target_date)
    np.testing.assert_array_equal(dates.to_numpy(), pd.date_range("2023-01-01", "2024-01-17").to_numpy())
    np.testing.assert_array_equal(pd.to_datetime(cal.input_start), dates - pd.Timedelta(days=10))
    np.testing.assert_array_equal(pd.to_datetime(cal.input_end), dates - pd.Timedelta(days=1))
    check(cal.target_index.is_unique and cal.usable.dtype == bool, "Unexpected source calendar")
    flagged = pd.to_datetime(outside.date).drop_duplicates()
    cal["oob_today"] = dates.isin(flagged)
    cal["oob_in_history"] = np.logical_or.reduce([dates.isin(flagged + pd.Timedelta(days=k)) for k in range(1, 11)])
    cal["period"] = np.where(cal.target_date < "2023-07-01", "A", "B")
    cal["original"] = cal.usable
    cal["history_screen"] = ~cal.oob_in_history
    cal["full_calendar"] = True
    np.testing.assert_array_equal(cal.original, ~(cal.oob_today | cal.oob_in_history))
    expected = {"A": [(159, 4), (161, 4), (181, 4)], "B": [(190, 5), (191, 5), (201, 6)]}
    for period, sub in cal.groupby("period"):
        check([(int(sub[c].sum()), int(sub.loc[sub[c], "n_high"].sum())) for c in COHORTS] == expected[period],
              "Unexpected day/event counts in period " + period)
    check(cal.loc[~cal.original & (cal.n_high > 0), "target_date"].tolist() == ["2023-09-10"],
          "Unexpected added event dates")
    return cal


def summarize_cohorts(daily, cal, summarize):
    merged = daily.merge(cal[["period", "target_index", "target_date", "n_high", *COHORTS]],
                         on=["period", "target_index"], validate="many_to_one", how="left")
    check(merged.target_date.eq(merged.date).all() and merged.n_high.eq(merged.events).all(),
          "Scored dates/counts differ from the calendar")
    check(not merged.duplicated(KEY + ["target_index"]).any(), "Duplicate scores")
    for period, part in merged.groupby("period"):
        sizes = part.groupby(KEY).size()
        check(len(sizes) == 3 * 8 * 9 and sizes.eq(int((cal.period == period).sum())).all(),
              "Incomplete method/seed/scale/day coverage: " + period)
    result = []
    for name in COHORTS:
        chosen = merged[merged[name]].sort_values("target_index", kind="stable")
        combined = chosen.assign(period="AB")
        block = summarize(pd.concat([chosen, combined], ignore_index=True))
        result.append(block.assign(cohort=name))
    return pd.concat(result, ignore_index=True)


def main(project, device_option):
    import torch
    from risk_6306_multiscale.run import package_check
    from risk_6306_multiscale.evaluation import evaluate_task, summarize
    from risk_6306_multiscale._engine.training import predict
    from risk_6306_multiscale._engine.features import prepare_intraday, attach as attach_clock
    from risk_6306_multiscale._engine._compat.adapter import read, sha, resolve
    from risk_6306_multiscale._engine._compat._frozen.joint import make_joint_counts
    from risk_6306_multiscale._engine._compat._frozen._snapshot.features import load_reports, build_aux, attach
    from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy._vendor.data import load_source, prepare_stage, select_period

    run = project / "output_6306_multiscale_v1" / "session_main"
    paths = resolve(project, {})
    end = read(run / "completed.json")
    check(end["status"] == "complete" and end["new_training_runs"] == 12, "Original run incomplete")
    hashes = {k.replace(chr(92), "/"): v for k, v in end["hashes"].items()}

    def verified(relative):
        p = run / relative
        check(relative in hashes and p.is_file() and sha(p) == hashes[relative], "Original file mismatch: " + relative)
        return p

    protocol = read(verified("protocol.json"))
    check(protocol["implementation"] == package_check(), "Original code version differs")
    settings = protocol["settings"]
    device = device_option or protocol["environment"]["device"]
    check(device != "cuda" or torch.cuda.is_available(), "Original CUDA environment unavailable; activate env2")
    torch.set_num_threads(settings["threads"])
    print("Loading verified 6306 inputs and frozen preprocessing...", flush=True)
    ctx = load_source(project, paths["source"])
    clean, _, report_hashes, _ = load_reports(paths["reports"])
    sources = {k.replace(chr(92), "/"): v for k, v in protocol["sources"].items()}
    for path, digest in {**ctx["fingerprints"], **report_hashes}.items():
        suffix = "/" + Path(path).relative_to(project).as_posix()
        check({v for k, v in sources.items() if k.endswith(suffix)} == {digest}, "Source differs: " + suffix)
    outside_path = project / "input_6306_levels" / "out_of_bounds.csv"
    outside = pd.read_csv(outside_path)
    cal = calendar(ctx["samples"], outside)
    aux, _ = build_aux(clean, ctx["arr"])
    out = project / "output_6306_calendar_sensitivity_v1"
    out.mkdir(exist_ok=True)
    daily, case_scores, case_times, original_metrics, replay = [], [], [], [], []

    with TemporaryDirectory(dir=out, prefix="calendar_") as temp_root:
        root = Path(temp_root)
        result = root / "results"
        result.mkdir()
        save_csv(cal, result / "date_manifest.csv")
        save_csv(outside[["datetime", "energy_J", "date", "event_id"]], result / "outside_events.csv")
        for period in ("A", "B"):
            train, old = select_period(ctx["samples"], period)
            period_cal = cal[cal.period == period]
            np.testing.assert_array_equal(old, period_cal.loc[period_cal.original, "target_index"])
            extra = period_cal.loc[~period_cal.original, "target_index"].to_numpy(int)
            stage = attach(prepare_stage(ctx, train, bins=4, z_bins=16), aux, train)
            clock, audit = prepare_intraday(ctx, stage, train)
            audit_file = "input_audit_" + period + ".json"
            check(audit == read(verified(audit_file)), "Original preprocessing differs for " + period)
            views = attach_clock(stage, clock["intraday"])
            del clock
            joint = make_joint_counts(ctx, stage)
            check(joint.digest == protocol["source_labels"][period], "Original labels differ for " + period)
            k = min(len(old), settings["batch_size"])
            for seed in SEEDS:
                name = f"{period}_seed{seed}"
                print(f"{name}: {k} replay days, {len(extra)} additional days; frozen inference", flush=True)
                task = dict(period=period, seed=seed, stage=stage, joint=joint, train=train, ev=extra)
                replay_task = dict(task, ev=np.concatenate([old[:k], extra]))
                with TemporaryDirectory(dir=root, prefix=name) as work:
                    work = Path(work)
                    fields = {}
                    for arm in ARMS:
                        label = f"{name}_{arm}"
                        model_name = f"models/{label}/"
                        config = read(verified(model_name + "run_config.json"))
                        checkpoint = verified(model_name + "last_model.pth")
                        np.testing.assert_array_equal(train, config["train_ids"])
                        np.testing.assert_array_equal(old, config["eval_ids"])
                        check((period, seed, arm, settings) == (config["period"], config["seed"], config["arm"], config["settings"])
                              and config["identity"]["protocol_sha256"] == hashes["protocol.json"]
                              and config["identity"]["inputs_sha256"] == hashes[audit_file], "Wrong model: " + label)
                        cache_name = "field_cache/" + label
                        cache_info = read(verified(cache_name + ".json"))
                        np.testing.assert_array_equal(old, cache_info["identity"]["ids"])
                        check(cache_info["identity"]["checkpoint_sha256"] == hashes[model_name + "last_model.pth"]
                              and cache_info["field_sha256"] == hashes[cache_name + ".npy"], "Wrong archived field: " + label)
                        stored = np.load(verified(cache_name + ".npy"), mmap_mode="r")
                        new = predict(checkpoint, replay_task, views, settings, device, work / (arm + ".npy"))
                        np.testing.assert_allclose(new[:k], stored[:k], rtol=2e-5, atol=1e-7, err_msg=label)
                        replay.append(dict(task=label, replay_days=k, additional_days=len(extra),
                                           max_abs_error=float(np.max(np.abs(new[:k] - stored[:k]))),
                                           checkpoint_sha256=hashes[model_name + "last_model.pth"]))
                        fields[arm] = new[k:].copy()
                        del stored, new  # Close Windows memory maps before removing temporary files.
                    evaluate_task(ctx, task, fields, work)
                    archived = f"training/tasks/{name}/"
                    daily.extend([pd.read_csv(verified(archived + "daily.csv"), float_precision="round_trip"),
                                  pd.read_csv(work / "daily.csv", float_precision="round_trip")])
                    original_metrics.append(pd.read_csv(verified(archived + "metrics.csv"), float_precision="round_trip"))
                    if period == "B":
                        detail = pd.read_csv(work / "event_details.csv")
                        one = detail[(detail.scale == "t06_s0") & (detail.method == "learned")].copy()
                        check(len(one) == 2 and one.date.eq("2023-09-10").all(), "Wrong added event")
                        times = pd.read_csv(work / "time_probabilities.csv", float_precision="round_trip")
                        times = times[(times.date == "2023-09-10") & (times.hours == 6)].copy()
                        times["probability_rank"] = times.groupby("model").probability.rank(method="min", ascending=False)
                        truth = times[times.events > 0].rename(columns={"time_bin": "t_bin", "probability_rank": "actual_bin_rank"})
                        one = one.merge(truth[["model", "t_bin", "actual_bin_rank"]], on=["model", "t_bin"], validate="one_to_one")
                        catalog = pd.read_csv(work / "catalogue_events.csv")
                        one = one.merge(catalog[["event_id", "datetime", "x", "y", "z"]], on="event_id", validate="many_to_one")
                        check(len(one) == 2, "Missing event detail")
                        case_scores.append(one)
                        case_times.append(times)
                        if seed == 42:
                            shutil.copyfile(work / "cases" / "2023-09-10.png", result / "2023-09-10_seed42.png")
            del views, stage, joint

        scores = pd.concat(daily, ignore_index=True)
        metrics = summarize_cohorts(scores, cal, summarize)
        reference = pd.concat(original_metrics, ignore_index=True).set_index(KEY).sort_index()
        old_scores = metrics[(metrics.cohort == "original") & (metrics.period != "AB")].set_index(KEY).sort_index()
        pd.testing.assert_index_equal(reference.index, old_scores.index)
        for column in ["days", "events", *FOCUS]:
            np.testing.assert_allclose(old_scores[column], reference[column], rtol=1e-7, atol=1e-10, equal_nan=True, err_msg=column)
        learned = metrics[(metrics.method == "learned") & (metrics.scale == "t06_s0")]
        summary = learned.groupby(["cohort", "period", "model"], as_index=False)[["days", "events", *FOCUS]].mean()
        save_csv(summary, result / "summary.csv")
        save_csv(metrics, result / "metrics_by_seed.csv")
        save_csv(pd.concat(case_scores), result / "sept10_event.csv")
        save_csv(pd.concat(case_times), result / "sept10_time_bins.csv")
        save_csv(pd.DataFrame(replay), result / "replay_audit.csv")
        save_csv(scores[scores.scale == "t06_s0"], result / "daily_finest.csv")
        meta = dict(protocol_sha256=hashes["protocol.json"], new_training_runs=0, source_model_count=12,
                    task="6306 calendar sensitivity; high energy >= 100000 J; in-domain catalogue only",
                    original="Original eligible dates", history_screen="Reject only if preceding 10 days include an outside event",
                    full_calendar="All evaluation dates; exclude outside events from fields/targets",
                    summary="Seed means; AB recomputed from pooled out-of-period predictions per seed; finest 6h scale",
                    environment=dict(device=device, torch_version=str(torch.__version__)), outside_sha256=sha(outside_path))
        (result / "protocol.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        archive = root / "results.zip"
        with ZipFile(archive, "w", ZIP_DEFLATED) as z:
            for p in sorted(result.iterdir()):
                z.write(p, p.name)
        with ZipFile(archive) as z:
            check(z.testzip() is None, "Result archive failed integrity check")
        archive.replace(out / "results.zip")
    print("COMPLETE:", out / "results.zip", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], help="Defaults to the device from the archived experiment")
    args = parser.parse_args()
    root_dir = Path(__file__).resolve().parent
    if not (root_dir / "risk_6306_multiscale" / "run.py").is_file():
        parser.error("Put recheck_6306_calendar.py in the project root next to the risk_6306_multiscale folder.")
    main(root_dir, args.device)
