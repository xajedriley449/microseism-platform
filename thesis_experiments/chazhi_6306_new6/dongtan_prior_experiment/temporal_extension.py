"""Evaluate the frozen 6306 elapsed-day counts on the 93-day catalogue extension."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data import REPO, _hash, _load_events, _read_json, domain_edges
from temporal import _circular_block_samples, _counts_by_date, _forecast_scores, _recent_rate


BASE = REPO / "results/dongtan_end_to_end_replay_v1"
EXTENSION_START = pd.Timestamp("2024-01-19")
LAST_ADVANCE = pd.Timestamp("2024-02-25")
EXTENSION_END = pd.Timestamp("2024-04-20")
CD = 10_000
D = 100_000
KEY = ["timestamp", "world_x_m", "world_y_m", "z_m", "energy_j"]
MODELS = {
    "cd_recent_rate": CD,
    "cd_training_constant": CD,
    "d_fixed_mark": D,
    "d_direct_recent_rate": D,
    "d_training_constant": D,
}


def project_xy(frame, transform):
    angle = np.deg2rad(transform["clockwise_degrees"])
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    return (frame[["world_x_m", "world_y_m"]].to_numpy()
            - transform["origin_world_xy_m"]) @ rotation


def read_new_catalogue(path, domain, transform):
    with path.open("rb") as stream:
        source = pd.read_excel(stream, engine="openpyxl", sheet_name=0)
    columns = {"X": "world_x_m", "Y": "world_y_m", "Z": "z_m", "ENERGIA": "energy_j"}
    if set(source.columns) != {"Data", "CZAS", *columns} or source.isna().any().any():
        raise ValueError("Unexpected fields or missing data in the incoming catalogue.")
    stamp = pd.to_datetime(source["Data"]) + pd.to_timedelta(source["CZAS"].astype(str))
    frame = source[list(columns)].rename(columns=columns)
    frame["timestamp"] = stamp.dt.tz_localize(domain["timezone"])
    frame["day"] = stamp.dt.normalize()
    frame["source_row"] = frame.index + 2
    if frame.duplicated(KEY).any() or not np.isfinite(frame[list(columns.values())]).all().all():
        raise ValueError("The incoming catalogue has duplicated event keys or nonfinite data.")
    frame[["local_x_m", "local_y_m"]] = project_xy(frame, transform)
    xyz = ["local_x_m", "local_y_m", "z_m"]
    edges = domain_edges(domain)
    frame["in_study_domain"] = np.logical_and.reduce([
        frame[col].between(axis[0], axis[-1]).to_numpy()
        for col, axis in zip(xyz, edges, strict=True)
    ])
    inside = frame.loc[frame["in_study_domain"]]
    frame["energy_band"] = np.searchsorted(domain["energy_edges_j"], frame.energy_j, side="right")
    for coordinate, axis, index in zip(xyz, edges, ("ix", "iy", "iz"), strict=True):
        assigned = np.searchsorted(axis, inside[coordinate], side="right") - 1
        frame[index] = pd.Series(np.minimum(assigned, len(axis) - 2), index=inside.index, dtype="Int64")
    nx, ny, _ = domain["shape_xyz"]
    frame["voxel_id"] = frame["ix"] + nx * (frame["iy"] + ny * frame["iz"])
    catalogue_sha = _hash(path)
    frame["event_id"] = [
        sha256(f"{catalogue_sha}#Sheet1!{i}".encode()).hexdigest()[:24] for i in frame["source_row"]
    ]
    frame["source_sha256"] = catalogue_sha
    return frame


def overlap_audit(old, new, old_end):
    comparison = old.loc[old["timestamp"].between(
        new["timestamp"].min(), old["timestamp"].max())]
    incoming = new.loc[new["day"].le(old_end)]
    sides = comparison.merge(incoming[KEY], on=KEY, how="outer", indicator=True,
                             validate="one_to_one")
    left = sides.loc[sides["_merge"].eq("left_only")]
    if sides["_merge"].eq("right_only").any():
        raise ValueError("The new workbook introduces events before the fixed extension start.")
    return {
        "old_rows_inside_overlap": len(comparison),
        "overlap_identical_timestamp_xyz_energy": int(sides["_merge"].eq("both").sum()),
        "old_rows_missing_from_new_export": len(left),
        "missing_energy_at_least_100_j": int(left["energy_j"].ge(100).sum()),
        "missing_c_plus_d": int(left["energy_j"].ge(CD).sum()),
        "missing_d": int(left["energy_j"].ge(D).sum()),
        "missing_d_j": left.loc[left["energy_j"].ge(D), "energy_j"].tolist(),
        "new_catalogue_first_time": str(new["timestamp"].min()),
        "new_catalogue_last_time": str(new["timestamp"].max()),
        "new_minimum_energy_j": float(new["energy_j"].min()),
    }


def archived_parameters(paths):
    mark = _read_json(paths["mark_protocol"])
    for name in ("domain", "events", "archive_forecasts", "archive_summary"):
        if _hash(paths[name]) != mark["sha256"][str(paths[name])]:
            raise ValueError(f"Frozen receipt changed: {name}")
    if mark["selection"]["selected_mark_model"] != "fixed_train_share" or mark["lag_days"] != 2:
        raise ValueError("The expected D mark and observation lag are not frozen.")
    protocol = _read_json(paths["archive_summary"])["protocol"]
    if not protocol["latest_feature_day"].startswith("D-2"):
        raise ValueError("The expected temporal protocol uses D-2.")
    cfg = {}
    for threshold in (CD, D):
        values = protocol["selected"][str(threshold)]
        if values["recent_rate"]["prior_exposure_days"] != 7:
            raise ValueError("Recent-rate formula does not match the archive.")
        cfg[threshold] = {
            "window": values["recent_rate"]["window_days"],
            "constant": values["constant_rate"]["train_daily_rate"],
        }
    return cfg, mark["forecast"]["train_mark_share"]


def forecasts(counts, cfg, d_share):
    cd = _recent_rate(counts[CD], cfg[CD]["window"], cfg[CD]["constant"])
    d = _recent_rate(counts[D], cfg[D]["window"], cfg[D]["constant"])
    return {
        "cd_recent_rate": cd,
        "cd_training_constant": pd.Series(cfg[CD]["constant"], index=counts.index),
        "d_fixed_mark": cd * d_share,
        "d_direct_recent_rate": d,
        "d_training_constant": pd.Series(cfg[D]["constant"], index=counts.index),
    }


def check_forecast_continuity(paths, counts, predictions, cfg, d_share):
    historical = pd.read_csv(paths["archive_forecasts"], parse_dates=["day", "asof_day"])
    checked = {}
    for name, threshold in MODELS.items():
        if name == "d_fixed_mark":
            ref = pd.read_csv(paths["mark_forecasts"], parse_dates=["date", "asof_date"])
            ref = ref.loc[ref["model"].eq("selected_mark")].set_index("date")
            np.testing.assert_allclose(ref["q_d"], d_share, rtol=0, atol=1e-14)
            np.testing.assert_array_equal(ref["asof_date"], ref.index - pd.Timedelta(days=2))
            np.testing.assert_array_equal(ref["observed_D"], counts.loc[ref.index, threshold])
        else:
            model = "recent_rate" if "recent" in name else "constant_rate"
            ref = historical.loc[historical["threshold_j"].eq(threshold)
                                 & historical["model"].eq(model)].set_index("day")
            np.testing.assert_array_equal(ref["asof_day"], ref.index - pd.Timedelta(days=2))
            np.testing.assert_array_equal(ref["n_obs"], counts.loc[ref.index, threshold])
        np.testing.assert_allclose(predictions[name].loc[ref.index], ref["mu"], rtol=0, atol=1e-14)
        checked[name] = len(ref)

    for day in pd.date_range(EXTENSION_START, EXTENSION_END):
        mutated = counts.copy()
        mutated.loc[day - pd.Timedelta(days=1):, [CD, D]] += 100
        candidate = forecasts(mutated, cfg, d_share)
        for name in MODELS:
            np.testing.assert_equal(candidate[name].at[day], predictions[name].at[day])
    return checked


def paired_intervals(daily):
    metrics = ("poisson_nll", "brier", "occurrence_log_loss")
    comparisons = (
        ("cd_recent_rate", "cd_training_constant"),
        ("d_fixed_mark", "d_direct_recent_rate"),
        ("d_fixed_mark", "d_training_constant"),
    )
    rows = []
    indexed = daily.set_index(["model", "day"])
    for candidate, reference in comparisons:
        difference = indexed.loc[candidate, list(metrics)] - indexed.loc[reference, list(metrics)]
        for block in (14, 28):
            idx = _circular_block_samples(len(difference), block, 4000, seed=6306 + block)
            low, high = np.quantile(difference.to_numpy()[idx].mean(axis=1), (0.025, 0.975), axis=0)
            for i, metric in enumerate(metrics):
                rows.append({"model": candidate, "reference": reference, "metric": metric,
                             "block_days": block, "delta": difference[metric].mean(),
                             "lo_95": low[i], "hi_95": high[i]})
    return pd.DataFrame(rows)


def score_predictions(predictions, diagnostics):
    daily = []
    for name, threshold in MODELS.items():
        observed = diagnostics["observed_cd" if threshold == CD else "observed_d"]
        mean = predictions[name].loc[diagnostics.index]
        probability, losses = _forecast_scores(observed, mean)
        daily.append(pd.DataFrame(
            {"model": name, "threshold_j": threshold, "asof_day": mean.index - pd.Timedelta(days=2),
             "observed": observed, "mu": mean, "p_any": probability, **losses}
        ).join(diagnostics[["positive_advance", "report_status"]]))
    daily = pd.concat(daily).reset_index()
    summary = []
    for name, values in daily.groupby("model", sort=False):
        cohorts = {
            "all_93": values,
            "through_last_advance_38": values.loc[values["day"].le(LAST_ADVANCE)],
            "after_last_advance_55": values.loc[values["day"].gt(LAST_ADVANCE)],
            "positive_advance": values.loc[values["positive_advance"]],
            "no_advance": values.loc[~values["positive_advance"]],
        }
        for cohort, sample in cohorts.items():
            summary.append(
                {"model": name, "threshold_j": MODELS[name], "cohort": cohort, "days": len(sample),
                 "observed_events": int(sample["observed"].sum()),
                 "positive_days": int(sample["observed"].gt(0).sum()),
                 "expected_events": sample["mu"].sum(), "expected_positive_days": sample["p_any"].sum(),
                 "poisson_nll": sample["poisson_nll"].mean(), "brier": sample["brier"].mean(),
                 "occurrence_log_loss": sample["occurrence_log_loss"].mean(),
                 "count_mae": sample["count_mae"].mean()}
            )
    return daily, pd.DataFrame(summary)


def summarize(report, diagnostics, scores, raw_extension, audit, cfg, d_share):
    n_total = len(diagnostics)
    n_agree = int(diagnostics["cd_label_agree"].sum())
    count_agree = int(diagnostics["raw_count_difference"].eq(0).sum())
    rows = scores.loc[scores["cohort"].eq("all_93")]
    labels = {
        "cd_recent_rate": "C+D 近期率",
        "cd_training_constant": "C+D 训练期恒定率",
        "d_fixed_mark": "D 固定能级标记",
        "d_direct_recent_rate": "D 直接近期率",
        "d_training_constant": "D 训练期恒定率",
    }
    lines = [
        "# 6306 逐震目录顺延压力测试",
        "",
        f"2024-01-19 至 2024-04-20 共 {n_total} 日。新表取旧目录之后的 {len(raw_extension)} 条，"
        f"固定三维域内有 {int(raw_extension.in_study_domain.sum())} 条。"
        f"日报 C+D 阳性日与域内目录逐日一致 {n_agree}/{n_total}，"
        f"日报全能级次数与原始目录逐日一致 {count_agree}/{n_total}。"
        "日报状态支持评价窗口，台站层面的探测完整性仍未核实。",
        "",
        f"沿用 D−2 截点。C+D 近期率用 {cfg[CD]['window']} 日历史，D 直接近期率用 {cfg[D]['window']} 日，"
        f"两者均沿用七日训练期等效暴露。固定 D 标记率为 {d_share:.4%}，乘以同日 C+D 预计次数。",
        "",
        "| 模型 | 实录次数 | 预计次数 | 日次数 NLL | 有震 Brier |",
        "|---|---:|---:|---:|---:|",
        *[f"| {labels[r.model]} | {r.observed_events} | {r.expected_events:.3f} | "
          f"{r.poisson_nll:.6f} | {r.brier:.6f} |" for r in rows.itertuples()],
        "",
        "该时段的日报能量阈值标签此前已有历史评价。本次增量是冻结研究域后的逐震计数和 XYZ。"
        "分期结果、逐日差异与 14 日和 28 日配对区间分别见随附 CSV。",
        "",
        f"新旧重叠时段有 {audit['overlap_identical_timestamp_xyz_energy']} 条一致事件，"
        f"新表少于旧表 {audit['old_rows_missing_from_new_export']} 条。"
        "旧时段保留冻结目录，新表只用于其后的日期。4 月 20 日后另存有相应位置记录的 D 级清单，"
        "用于落点复核，日计数及推进状态评价截止 4 月 20 日。",
        "",
    ]
    report.write_text("\n".join(lines), encoding="utf-8")


def run(output, catalogue):
    paths = {
        "catalogue": catalogue,
        "domain": REPO / "config/domain.json",
        "events": REPO / "data/source/events_local.csv",
        "transform": REPO / "data/source/project.json",
        "reports": REPO.parent / "chazhi_st_mining_pressure/daily_reports.csv",
        "archive_forecasts": BASE / "6306_main/temporal_forecasts.csv",
        "archive_summary": BASE / "6306_main/temporal_summary.json",
        "mark_forecasts": BASE / "d_temporal/daily_forecasts.csv",
        "mark_protocol": BASE / "d_temporal/experiment.json",
        "temporal_code": Path(__file__).with_name("temporal.py"),
        "script": Path(__file__),
    }
    cfg, d_share = archived_parameters(paths)
    domain = _read_json(paths["domain"])
    begin, old_end = map(pd.Timestamp, domain["calendar"])
    if old_end + pd.Timedelta(days=1) != EXTENSION_START:
        raise ValueError("The archived catalogue endpoint no longer matches the extension.")
    old = pd.read_csv(paths["events"])
    old["timestamp"] = pd.to_datetime(old["timestamp"], utc=True).dt.tz_convert(domain["timezone"])
    transform = _read_json(paths["transform"])["transform"]
    np.testing.assert_allclose(project_xy(old, transform), old[["local_x_m", "local_y_m"]],
                               rtol=0, atol=1e-7)
    new = read_new_catalogue(paths["catalogue"], domain, transform)
    audit = overlap_audit(old, new, old_end)
    raw_extension = new.loc[new["day"].between(EXTENSION_START, EXTENSION_END)].copy()
    if old["event_id"].isin(raw_extension["event_id"]).any():
        raise ValueError("The archived and extension event IDs overlap.")
    old_in_domain, _ = _load_events(paths["events"], domain)
    days = pd.date_range(begin, EXTENSION_END, name="day")
    in_domain = raw_extension.loc[raw_extension["in_study_domain"]]
    counts = _counts_by_date(pd.concat([old_in_domain, in_domain]), days)
    prediction = forecasts(counts, cfg, d_share)
    archived_checks = check_forecast_continuity(paths, counts, prediction, cfg, d_share)

    cols = ["date", "report_advance_m", "production_opinion_raw", "monitor_status_raw",
            "report_max_energy_j", "report_total_count"]
    diagnostics = (pd.read_csv(paths["reports"], usecols=cols, parse_dates=["date"])
                   .set_index("date", verify_integrity=True).rename_axis("day")
                   .loc[EXTENSION_START:EXTENSION_END])
    pd.testing.assert_index_equal(diagnostics.index, days[days >= EXTENSION_START])
    diagnostics = diagnostics.rename(columns={"monitor_status_raw": "report_status"})
    if not diagnostics["report_status"].eq("系统运行正常").all():
        raise ValueError("A day has an unverified operational status.")
    diagnostics["positive_advance"] = diagnostics["report_advance_m"].gt(0)
    diagnostics["raw_catalogue_count"] = raw_extension.groupby("day").size().reindex(diagnostics.index, fill_value=0)
    diagnostics["raw_count_difference"] = diagnostics["raw_catalogue_count"] - diagnostics["report_total_count"]
    diagnostics["in_domain_count"] = counts["catalog_count"]
    diagnostics["observed_cd"] = counts[CD]
    diagnostics["observed_d"] = counts[D]
    diagnostics["report_cd_positive"] = diagnostics["report_max_energy_j"].ge(CD)
    diagnostics["cd_label_agree"] = diagnostics["report_cd_positive"].eq(diagnostics["observed_cd"].gt(0))
    diagnostics["report_max_energy_missing"] = diagnostics["report_max_energy_j"].isna()
    daily, scores = score_predictions(prediction, diagnostics)

    output.mkdir(parents=True, exist_ok=False)
    for name, table in {
        "extension_events_local": raw_extension,
        "after_reports_d_events": new.loc[new["day"].gt(EXTENSION_END) & new["energy_j"].ge(D)],
        "day_forensics": diagnostics.reset_index(),
        "daily_forecasts": daily,
        "summary": scores,
        "paired_intervals": paired_intervals(daily),
    }.items():
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    summarize(output / "实验小结.md", diagnostics, scores, raw_extension, audit, cfg, d_share)
    receipt = {
        "target": {"threshold_j": [CD, D], "domain": domain["domain_id"],
                   "start": str(EXTENSION_START.date()), "end": str(EXTENSION_END.date())},
        "method": {"issue_lag_days": 2, "recent_rate": cfg, "fixed_d_share": d_share,
                   "reestimated_parameter_count": 0},
        "checks": {"archived_daily_rates_reproduced": archived_checks,
                   "future_mutation_checks": len(diagnostics),
                   "report_count_matches": int(diagnostics["raw_count_difference"].eq(0).sum()),
                   "report_cd_label_matches": int(diagnostics["cd_label_agree"].sum()),
                   "report_days_normal": int(diagnostics["report_status"].eq("系统运行正常").sum()),
                   "overlap": audit},
        "sources": {key: {"name": str(path), "sha256": _hash(path)} for key, path in paths.items()},
        "outputs": {path.name: _hash(path) for path in sorted(output.iterdir())},
    }
    (output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalogue", type=Path, default=REPO.parent / "all_data/东滩/"
                        "6306工作面2022-02-10至2026-12-04(1).xls")
    parser.add_argument("--out", type=Path, default=REPO / "results/6306_frozen_temporal_extension_v1")
    arguments = parser.parse_args()
    print(run(arguments.out, arguments.catalogue.resolve()).query("cohort == 'all_93'").to_string(index=False))
