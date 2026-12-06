"""Replay the frozen 6306 T ensemble with D−2 reports and masked unknown operations."""

from __future__ import annotations

import argparse
from datetime import date, timedelta

import run_new6_kde_matched_ablation as kde
import run_new6_face_relative_kde as compare
from plot_aligned_budget_coverage import score_field

import migrated_runtime as runtime
from xy_clean_legacy_protocol import OLD_PROTOCOL

import numpy as np
import torch


TASK = "new6_t_lagged_mining_replay_v1"
OUT = kde.ROOT / "results" / TASK
REFERENCE = kde.ROOT / "data/reference"
LAGGED = "T_Dminus2_all"
MASKED = "T_Dminus2_geometry"
ARMS = (LAGGED, MASKED)
PROBE_DAYS = ("2022-09-25", "2023-04-17", "2023-06-09")
CONTRASTS = tuple((method, reference) for method in ARMS for reference in ("T", compare.FIXED)) + ((MASKED, LAGGED),)
LABELS = {
    "T": "T 原实绩",
    compare.FIXED: "固定坐标 KDE",
    LAGGED: "T 前两日报替代",
    MASKED: "T 前两日位置＋当天作业掩蔽",
}


def lagged_batches(ctx, i, device):
    batches = {method: {} for method in ARMS}
    index = i - compare.REPORT_LAG
    assert date.fromisoformat(str(ctx["xy"].days[index])) == date.fromisoformat(str(ctx["xy"].days[i])) - timedelta(days=2)
    for view, conditions, frames in (
        ("xy", ctx["mine"], ctx["xf"]),
        ("xz", ctx["pm"]["xz"], ctx["vf"]["xz"]),
        ("yz", ctx["pm"]["yz"], ctx["vf"]["yz"]),
    ):
        history = torch.as_tensor(frames[i-9:i][None], device=device)
        mining = np.concatenate((conditions[index, :10], conditions[i, 10:]), axis=0)
        masked = mining.copy()
        masked[5:10] = 0
        assert np.array_equal(mining[10:], conditions[i, 10:])
        assert np.array_equal(masked[:5], mining[:5]) and np.count_nonzero(masked[5:10]) == 0
        for method, field in ((LAGGED, mining), (MASKED, masked)):
            batches[method][view] = (history, torch.as_tensor(field[None], device=device))
    return batches


@torch.inference_mode()
def predict(model, batch, static):
    with torch.autocast("cuda", dtype=torch.float16):
        p = model(batch, static)[0].exp().cpu().numpy()
    total = p.sum(dtype=np.float64)
    assert np.isfinite(p).all() and p.min() >= 0 and abs(total - 1) < 2e-5
    return p


def xyz_scores(field, targets, method, axes, measures_by_view):
    return [row for row in score_field(field, targets, method, axes, measures_by_view)
            if row["view"] == "XYZ" and row["budget"] in compare.BUDGETS]


def verify_original(models, ctx, dates, static, manif, targets, measurements, axes, stored):
    checks = []
    for day in PROBE_DAYS:
        i = dates[day]
        split = "validation" if day < "2023-01-01" else "evaluation"
        shape = measurements["XYZ"].shape
        total = np.zeros(shape, dtype=np.float64)
        for row in manif[split, day]:
            model = models[int(row["seed"])]
            batch = runtime.one_batch(ctx, i, model.decoder.active, static[0].device)
            p = predict(model, batch, static)
            path = kde.NEW4 / row["path"]
            assert kde.sha256(path) == row["sha256"]
            with np.load(path) as archive:
                expected = archive["probability"]
            diff = float(np.max(np.abs(p - expected)))
            assert diff <= 2e-5, (day, row["seed"], diff)
            checks.append({"date": day, "seed": row["seed"], "max_abs_mass_error": diff})
            total += p
        total /= len(models)
        total /= total.sum()
        for score in xyz_scores(total, targets[split][day], "T", axes, measurements):
            ref = stored[("T", *(score[col] for col in compare.KEY))]
            assert score["hit"] == ref["hit"], (day, score)
            for metric in ("density_nll", "distance_m"):
                assert abs(score[metric] - ref[metric]) <= 1e-5, (day, metric, score, ref)
    return checks


def input_trace(targets):
    reports = {r["source_day"]: r for r in kde.read_csv(REFERENCE / "production_daily.csv")}
    geometry = {r["source_day"]: r for r in kde.read_csv(REFERENCE / "mining_positions_calibrated.csv")}
    rows = []
    for split, days in targets.items():
        for day, events in sorted(days.items()):
            target = date.fromisoformat(day)
            recent = [(target - timedelta(days=lag)).isoformat() for lag in range(8, 1, -1)]
            report_day = recent[-1]
            prev, actual = reports.get(report_day, {}), reports.get(day, {})
            pos, pos_actual = geometry.get(report_day, {}), geometry.get(day, {})
            rows.append({
                "split": split, "date": day, "target_events": len(events),
                "event_history_start": str(target - timedelta(days=9)),
                "event_history_end": str(target - timedelta(days=1)),
                "lagged_source_day": report_day, "lagged_source_rows": prev.get("source_rows", ""),
                "lagged_position_status": pos.get("chainage_status", ""),
                "lagged_position_m": pos.get("face_u_m", "") if pos.get("chainage_status") == "reported_valid" else "",
                "lagged_advance_m": prev.get("advance_m", "") if prev.get("advance_valid") == "1" else "",
                "lagged_opinion": prev.get("production_opinion", "") if prev.get("opinion_valid") == "1" else "",
                "lagged_report_days": "|".join(recent),
                "target_day_source_rows_reference_only": actual.get("source_rows", ""),
                "target_day_advance_reference_only": actual.get("advance_m", "") if actual.get("advance_valid") == "1" else "",
                "target_day_opinion_reference_only": actual.get("production_opinion", "") if actual.get("opinion_valid") == "1" else "",
                "target_day_position_reference_only": pos_actual.get("face_u_m", "") if pos_actual.get("chainage_status") == "reported_valid" else "",
                "historical_release_time_verified": False,
            })
    assert len(rows) == sum(cohort[0] for cohort in kde.EXPECTED.values())
    return rows


def write_report(summary, intervals):
    lookup = {(r["split"], r["method"], r["budget"]): r for r in summary if r["subset"] == "CD"}
    lines = [
        "# 东滩 6306 冻结 T 的前两日采动回放", "",
        "各组共用原 T 的三个冻结检查点、前九日事件、原有 D−8 至 D−2 采动统计、地层代理和 XYZ 网格。"
        "前两日报替代组使用 D−2 的位置、进尺和生产状态。当天作业掩蔽组使用同一 D−2 位置，将当天进尺、"
        "生产状态及相应可用标记置零。两组代表冻结模型对两种输入口径的敏感性。", "",
        "阶段性日报摘要无历史到达时间。D−2 按既有约定假设可用，位置使用回顾性 CAD 对齐代理。"
        "模型权重来自使用目标日实绩的训练。沿用已反复查看的留后日期，比较限于历史回放。", "",
    ]
    for split, text in (("validation", "验证期"), ("evaluation", "评价期")):
        lines.extend([
            f"## {text}", "",
            "| 方法 | XYZ 密度 NLL ↓ | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method, label in LABELS.items():
            values = [lookup[split, method, frac] for frac in compare.BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in values)
            lines.append(f"| {label} | {values[0]['density_nll']:.4f} | {hits} | {values[2]['mean_distance_m']:.2f} m |")
        lines.append("")
        for arm in ARMS:
            d = next(r for r in intervals if (r["split"], r["method"], r["reference"], r["budget"], r["metric"]) == (
                split, arm, "T", 0.05, "density_nll",
            ))
            lines.append(f"{LABELS[arm]}相对原实绩组的 NLL 差为 {d['mean_difference']:+.4f}，"
                         f"月块 95% 区间为 [{d['q025']:+.4f}, {d['q975']:+.4f}]。")
        lines.append("")
    lines.append("原实绩的固定日期逐种子复现、逐事件分数、成对区间和日报日期均随结果保存。")
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="run frozen CUDA replay")
    if not parser.parse_args().run:
        parser.print_help()
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required to replay the original AMP-FP16 model")
    device = torch.device("cuda:0")
    OUT.mkdir(parents=True, exist_ok=True)
    seeds = sorted(kde.SEEDS)
    inputs = [kde.DOMAIN, kde.EVENTS, kde.CANONICAL, kde.FROZEN_MANIFEST, compare.SAVED_SCORES, OLD_PROTOCOL,
              compare.AVAILABILITY, kde.ROOT / "stratified_count_reconstruction/profile_excerpt.csv"]
    inputs.extend(REFERENCE / name for name in ("production_daily.csv", "production_reports_raw.csv",
                                               "mining_positions_calibrated.csv", "mining_calibration.json"))
    for seed in seeds:
        inputs.extend((*runtime.source_paths(seed), runtime.JOINT / f"T_seed{seed}_best.pt"))
    hashes = {str(path.relative_to(kde.ROOT)): kde.sha256(path) for path in inputs}
    kde.write_json(OUT / "protocol.json", {
        "task": TASK, "gpu": torch.cuda.get_device_name(device), "precision": "CUDA AMP FP16, model batch size 1",
        "event_history": "D−9…D−1", "unchanged_mining_history": "D−8…D−2",
        "T_Dminus2_all": "channels 0:10 copied at D−2; channels 10:20 keep D's lagged summaries",
        "T_Dminus2_geometry": "D−2 position in channels 0:5; zero channels 5:10; preserve 10:20",
        "report_delay_verified": False, "cad_calibration": "retrospective and survey unverified",
        "volume_fractions": compare.BUDGETS, "seeds": seeds, "selection": "predefined arms, no reselection",
        "source_sha256": hashes, "training_runs": 0,
    })
    axes = kde.domain_axes(kde.DOMAIN)
    measurements = kde.measures(*axes)
    targets = {split: kde.target_events(split, axes[::-1]) for split in kde.EXPECTED}
    stored = compare.saved_scores()
    manifests = kde.load_t_manifests()
    print("Preparing frozen model inputs", flush=True)
    ctx = runtime.context()
    geo = ctx["geo"]
    for got, expected in zip((geo.x_edges, geo.y_edges, geo.z_edges), axes, strict=True):
        np.testing.assert_array_equal(got, expected)
    dates = {str(day): i for i, day in enumerate(ctx["xy"].days)}
    static = runtime.static(ctx, device)
    models = {seed: runtime.MigratedTriViewModel("T", seed, device) for seed in seeds}
    probes = verify_original(models, ctx, dates, static, manifests, targets, measurements, axes, stored)
    kde.write_csv(OUT / "original_replay_checks.csv", probes)
    kde.write_csv(OUT / "input_trace.csv", input_trace(targets))
    rows = []
    for split, event_days in targets.items():
        for number, (day, events) in enumerate(sorted(event_days.items()), start=1):
            batches = lagged_batches(ctx, dates[day], device)
            by_arm = {}
            for arm in ARMS:
                total = np.zeros(geo.shape, dtype=np.float64)
                for ref in manifests[split, day]:
                    total += predict(models[int(ref["seed"])], batches[arm], static)
                total /= len(models)
                total /= total.sum()
                by_arm[arm] = xyz_scores(total, events, arm, axes, measurements)
            for lagged, masked in zip(*by_arm.values(), strict=True):
                key = tuple(lagged[col] for col in compare.KEY)
                assert key == tuple(masked[col] for col in compare.KEY)
                rows.extend((stored.pop(("T", *key)), stored.pop((compare.FIXED, *key)), lagged, masked))
            if number == 1 or number % 10 == 0 or number == len(event_days):
                print(f"{split}: {number}/{len(event_days)} event days", flush=True)
    assert not stored
    assert hashes == {str(path.relative_to(kde.ROOT)): kde.sha256(path) for path in inputs}
    summary = kde.summarize(rows)
    intervals = compare.paired_intervals(rows, CONTRASTS)
    kde.write_csv(OUT / "event_metrics.csv", rows)
    kde.write_csv(OUT / "summary_metrics.csv", summary)
    kde.write_csv(OUT / "monthly_bootstrap.csv", intervals)
    write_report(summary, intervals)
    kde.write_json(OUT / "completion.json", {
        "status": "completed_and_verified", "training_runs": 0, "optimizer_steps": 0,
        "lagged_forward_passes": sum(len(days) for days in targets.values()) * len(models) * len(ARMS),
        "reference_forward_checks": len(probes), "paired_score_rows": len(rows),
        "reference_max_abs_mass_error": max(row["max_abs_mass_error"] for row in probes),
        "source_files_unchanged": True,
    })
    print(OUT)


if __name__ == "__main__":
    main()
