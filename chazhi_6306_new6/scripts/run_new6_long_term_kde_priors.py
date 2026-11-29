"""Compare matched training-period KDE priors in mine and workface coordinates."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta

import run_new6_kde_matched_ablation as kde
import run_new6_face_relative_kde as common
from plot_aligned_budget_coverage import score_field

import numpy as np


TASK = "new6_long_term_kde_priors_v1"
OUT = kde.ROOT / "results" / TASK
STORED = kde.ROOT / "results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
ABSOLUTE = "KDE_CD_train_fixed"
RELATIVE = "KDE_CD_train_face_Dminus2"
RECENT = common.FIXED
LAGGED_T = "T_Dminus2_all"
LABELS = {
    ABSOLUTE: "训练期固定坐标 KDE",
    RELATIVE: "训练期工作面相对 KDE",
    RECENT: "前九日固定坐标 KDE",
    LAGGED_T: "前两日报版 T",
}
CONTRASTS = ((RELATIVE, ABSOLUTE), (RELATIVE, RECENT), (LAGGED_T, RELATIVE))


def report_for(day, reports):
    source_day = day - timedelta(days=common.REPORT_LAG)
    return source_day, reports.get(source_day)


def training_pool(axes, reports, first, last):
    points, positions, trace = [], [], []
    keys = set()
    for row in kde.read_csv(kde.EVENTS):
        day = date.fromisoformat(row["timestamp"][:10])
        if not first <= day <= last or int(row["energy_band"]) < 2:
            continue
        point = tuple(float(row[col]) for col in ("z_m", "local_y_m", "local_x_m"))
        if kde.cell_indices(point, axes[::-1]) is None:
            continue
        key = (row["source_row"], row["event_id"])
        assert key not in keys
        keys.add(key)
        source_day, report = report_for(day, reports)
        chainage = float(report["cumulative_m"]) if report else None
        trace.append({
            "date": str(day), "source_row": key[0], "event_id": key[1], "energy_band": row["energy_band"],
            "x_m": point[2], "y_m": point[1], "z_m": point[0],
            "report_day": str(source_day), "report_source_rows": report["source_rows"] if report else "",
            "reported_chainage_m": chainage, "used_in_both_priors": report is not None,
            "relative_x_m": point[2] - chainage if report else None,
        })
        if report:
            points.append(point)
            positions.append(chainage)
    assert len(keys) == 516 and points
    return np.asarray(points), np.asarray(positions), trace


def existing_rows():
    stored = {}
    for row in kde.read_csv(STORED):
        if row["method"] not in (RECENT, LAGGED_T):
            continue
        for col in ("budget", "realized_budget", "density_nll", "distance_m"):
            row[col] = float(row[col])
        for col in ("energy_band", "hit"):
            row[col] = int(row[col])
        key = (row["method"], *(row[col] for col in common.KEY))
        assert key not in stored
        stored[key] = row
    return stored


class KernelGrid:
    def __init__(self, points, axes, volume, candidate):
        self.axes = axes
        self.volume = volume
        self.candidate = candidate
        self.points = points
        self.background = kde.BACKGROUND * volume / volume.sum()
        z, y, _ = kde.kernel_axes(points, axes, candidate)
        self.zy = np.ascontiguousarray((z[:, :, None] * y[:, None, :]).reshape(len(points), -1).T)

    def field(self, points, indices):
        assert np.array_equal(points[:, :2], self.points[:, :2])
        masses = kde.kernel_axes(points, self.axes, self.candidate)
        q = (self.zy @ masses[2]).reshape(self.volume.shape)
        q *= (1 - kde.BACKGROUND) / kde.kernel_total(masses)
        q += self.background
        assert np.isfinite(q).all() and q.min() >= 0 and abs(float(q.sum()) - 1.0) < 1e-10
        expected = kde.cell_mass_at_events(masses, indices, self.volume)
        assert np.max(np.abs(q[tuple(indices.T)] - expected)) < 1e-12
        return q


def xyz_scores(field, rows, method, axes, measurements):
    return [row for row in score_field(field, rows, method, axes, measurements)
            if row["view"] == "XYZ" and row["budget"] in common.BUDGETS]


def write_report(summary, interval, cohort):
    lookup = {(r["split"], r["method"], r["budget"]): r for r in summary if r["subset"] == "CD"}
    kept = sum(r["used_in_both_priors"] for r in cohort)
    lines = [
        "# 东滩 6306 训练期长期震源 KDE 对照", "",
        f"两种长期 KDE 共用目录训练期内有有效前两日报锚点的 {kept}/{len(cohort)} 个域内 C+D 事件。"
        "固定组保留原矿山坐标。相对组用每个历史事件的 X 减去该事件日前第二天的累计进尺，"
        "再加上各目标日前第二天的累计进尺。Y、Z、水平 40 m 和垂向 80 m 带宽、体素积分和体积背景完全相同。"
        "窗口使用整个目录训练期，含可构造长期先验所需的早期事件。", "",
        "带宽复用既有九日 KDE 的验证选择，两种长期 KDE 共用同一组固定带宽。"
        "前两日报发布时间仍待核实。T 使用既有冻结权重，对照分数来自同一事件和体积预算。", "",
    ]
    for split, label in (("validation", "验证期"), ("evaluation", "评价期")):
        lines.extend([
            f"## {label}", "",
            "| 方法 | XYZ 密度 NLL ↓ | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for method, method_label in LABELS.items():
            values = [lookup[split, method, frac] for frac in common.BUDGETS]
            hits = " | ".join(f"{r['hits']}/{r['events']}" for r in values)
            lines.append(f"| {method_label} | {values[0]['density_nll']:.4f} | {hits} | {values[2]['mean_distance_m']:.2f} m |")
        lines.append("")
        for left, right in CONTRASTS:
            d = next(r for r in interval if (r["split"], r["method"], r["reference"], r["budget"], r["metric"]) == (
                split, left, right, 0.05, "density_nll",
            ))
            lines.append(f"{LABELS[left]}相对{LABELS[right]}的 NLL 差为 {d['mean_difference']:+.4f}，"
                         f"月块 95% 区间为 [{d['q025']:+.4f}, {d['q975']:+.4f}]。")
        lines.append("")
    lines.append("逐事件结果、训练先验事件键和各目标日的进尺来源随结果保存。")
    (OUT / "阶段小结.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="compute the fixed-bandwidth priors")
    if not parser.parse_args().run:
        parser.print_help()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    inputs = (kde.DOMAIN, kde.EVENTS, kde.CANONICAL, common.PRODUCTION, common.SELECTION, common.AVAILABILITY, STORED)
    hashes = {str(path.relative_to(kde.ROOT)): kde.sha256(path) for path in inputs}
    config = json.loads(kde.DOMAIN.read_text(encoding="utf-8"))
    first, last = map(date.fromisoformat, (config["calendar"][0], config["splits"]["train_end"]))
    saved = json.loads(common.SELECTION.read_text(encoding="utf-8"))
    assert saved["selection_split"] == "validation" and saved["evaluation_scores_used_for_selection"] is False
    frozen = kde.Candidate(**saved["selected_global"])
    candidate = kde.Candidate("CD", frozen.sigma_xy_m, frozen.sigma_z_m)
    assert (candidate.sigma_xy_m, candidate.sigma_z_m) == (40, 80)
    kde.write_json(OUT / "protocol.json", {
        "task": TASK, "prior_event_window": [str(first), str(last)], "prior_energy_threshold_J": 10000,
        "prior_support": "training-period in-domain CD with valid D−2 reported cumulative chainages, matched across priors",
        "relative_coordinates": "x - chainage(event_day−2) + chainage(target_day−2); y and z unchanged",
        "candidate": {"sigma_xy_m": candidate.sigma_xy_m, "sigma_z_m": candidate.sigma_z_m},
        "bandwidth_selection": "shared existing nine-day AB validation choice, frozen before this comparison",
        "boundary": "centers unrestricted; true voxel CDF integration; joint domain normalization and existing uniform volume background",
        "missing_target_report": "use matched absolute prior and log fallback",
        "volume_fractions": common.BUDGETS, "report_delay_verified": False,
        "source_sha256": hashes, "training_runs": 0, "neural_forward_passes": 0,
    })
    axes = kde.domain_axes(kde.DOMAIN)
    measurements = kde.measures(*axes)
    reports = common.valid_reports()
    points, positions, cohort = training_pool(axes, reports, first, last)
    grid = KernelGrid(points, axes[::-1], measurements["XYZ"], candidate)
    targets = {split: kde.target_events(split, axes[::-1]) for split in kde.EXPECTED}
    all_indices = np.array([kde.event_index(row, "XYZ") for dates in targets.values() for rows in dates.values() for row in rows])
    absolute = grid.field(points, all_indices)
    slow_reference = kde.dense_mass(kde.kernel_axes(points, axes[::-1], candidate), measurements["XYZ"])
    np.testing.assert_allclose(absolute, slow_reference, rtol=1e-12, atol=1e-15)
    del slow_reference
    relative_points = points.copy()
    base_x = points[:, 2] - positions
    stored = existing_rows()
    rows, trace = [], []
    last_position, relative = None, None
    for split, days in targets.items():
        for number, (day, events) in enumerate(sorted(days.items()), start=1):
            as_of, report = report_for(date.fromisoformat(day), reports)
            assert as_of < date.fromisoformat(day) and date.fromisoformat(day) > last
            chainage = float(report["cumulative_m"]) if report else None
            indices = np.array([kde.event_index(row, "XYZ") for row in events])
            if chainage is None:
                field = absolute
            else:
                if chainage != last_position:
                    relative_points[:, 2] = base_x + chainage
                    relative = grid.field(relative_points, indices)
                    last_position = chainage
                field = relative
            trace.append({
                "split": split, "date": day, "target_events": len(events), "target_report_day": str(as_of),
                "target_report_source_rows": report["source_rows"] if report else "",
                "target_cumulative_m": chainage, "absolute_fallback": report is None,
            })
            a = xyz_scores(absolute, events, ABSOLUTE, axes, measurements)
            b = xyz_scores(field, events, RELATIVE, axes, measurements)
            assert len(a) == len(events) * len(common.BUDGETS)
            for row_a, row_b in zip(a, b, strict=True):
                key = tuple(row_a[col] for col in common.KEY)
                assert key == tuple(row_b[col] for col in common.KEY)
                rows.extend((row_a, row_b, stored.pop((RECENT, *key)), stored.pop((LAGGED_T, *key))))
            if number == 1 or number % 20 == 0 or number == len(days):
                print(f"{split}: {number}/{len(days)} event days", flush=True)

    assert not stored
    assert hashes == {str(path.relative_to(kde.ROOT)): kde.sha256(path) for path in inputs}
    summary = kde.summarize(rows)
    intervals = common.paired_intervals(rows, CONTRASTS)
    kde.write_csv(OUT / "training_event_support.csv", cohort)
    kde.write_csv(OUT / "target_report_trace.csv", trace)
    kde.write_csv(OUT / "event_metrics.csv", rows)
    kde.write_csv(OUT / "summary_metrics.csv", summary)
    kde.write_csv(OUT / "monthly_bootstrap.csv", intervals)
    write_report(summary, intervals, cohort)
    kde.write_json(OUT / "completion.json", {
        "status": "completed_and_verified", "training_runs": 0, "neural_forward_passes": 0,
        "prior_catalog_events": len(cohort), "prior_events_in_both_coordinate_systems": len(points),
        "target_event_days": len(trace), "target_event_days_with_missing_reports": sum(row["absolute_fallback"] for row in trace),
        "paired_score_rows": len(rows), "source_files_unchanged": True,
    })
    print(OUT)


if __name__ == "__main__":
    main()
