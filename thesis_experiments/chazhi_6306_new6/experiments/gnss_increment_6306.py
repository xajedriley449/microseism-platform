"""Run the locked, lagged GNSS daily-count comparison for Dongtan 6306."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import openpyxl
import pandas as pd
from scipy.optimize import minimize

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "dongtan_prior_experiment"))
from data import _hash, _load_events, _read_json
from temporal import (
    ISSUE_LAG_DAYS, _counts_by_date, _engineering_features, _forecast_scores,
    _verify_issue_cutoff, _recent_rate,
)

ARCHIVE_FILE = "数据/2022.7.16至2023.10.23地表沉降数据.xlsx"
DEFAULT_ARCHIVE = Path("D:/Backup/xwechat_files/wxid_6ulvwxffy86j22_a347/msg/file/2026-12/数据.rar")
DEFAULT_OUTPUT = REPO / "results/dongtan_gnss_increment_v1"
FROZEN = REPO / "results/dongtan_end_to_end_replay_v1"
FIT_START, FIT_END = pd.Timestamp("2022-07-24"), pd.Timestamp("2022-12-31")
TEST_START, TEST_END = pd.Timestamp("2023-01-01"), pd.Timestamp("2023-10-23")
THRESHOLD, D_THRESHOLD = 10_000, 100_000
RIDGE = 0.10
FEATURE_CLIP = 4.0
MIN_STATIONS = 4
STATIONS = tuple(f"{i}#" for i in range(1, 9))
GNSS_WINDOW = 7
ENGINEERING = ("chainage_d2_m", "advance_d2_to_d8_mean_m", "normal_production_d2")
ARMS = {
    "recent_rate": (),
    "recent_plus_engineering": ENGINEERING,
    "recent_plus_engineering_availability": (*ENGINEERING, "usable_stations"),
    "recent_plus_engineering_gnss": (*ENGINEERING, "usable_stations", "station_slope_median"),
}
PAIRS = (
    ("recent_plus_engineering", "recent_rate"),
    ("recent_plus_engineering_availability", "recent_plus_engineering"),
    ("recent_plus_engineering_gnss", "recent_plus_engineering_availability"),
    ("recent_plus_engineering_gnss", "recent_rate"),
)
ARM_LABELS = {
    "recent_rate": "冻结近期率",
    "recent_plus_engineering": "近期率＋采动",
    "recent_plus_engineering_availability": "近期率＋采动＋有效站数",
    "recent_plus_engineering_gnss": "近期率＋采动＋有效站数＋沉降",
}


def archive_workbook(archive):
    # Windows bsdtar writes RAR members reliably to disk, including Chinese names.
    # Extract into a disposable directory and rely on bsdtar's normal path checks.
    with TemporaryDirectory(prefix="dongtan-gnss-") as scratch:
        subprocess.run(["tar.exe", "-xf", str(archive), "-C", scratch],
                       stdin=subprocess.DEVNULL, check=True, timeout=60)
        return (Path(scratch) / ARCHIVE_FILE).read_bytes()


def read_gnss(payload):
    workbook = openpyxl.load_workbook(BytesIO(payload), data_only=True, read_only=True)
    rows, audit = [], []
    try:
        assert tuple(workbook.sheetnames) == STATIONS
        for sheet in workbook.worksheets:
            raw = list(sheet.values)
            assert raw[0] == ("时间", "沉降位移", "沉降速度")
            values = pd.DataFrame(raw[1:], columns=["timestamp", "displacement", "speed"])
            values["timestamp"] = pd.to_datetime(values["timestamp"], errors="coerce")
            values["displacement"] = pd.to_numeric(values["displacement"], errors="coerce")
            values["speed"] = pd.to_numeric(values["speed"], errors="coerce")
            valid = values.loc[values.timestamp.notna() & np.isfinite(values.displacement)]
            audit.append({
                "station": sheet.title,
                "rows": len(values),
                "valid_time_and_displacement": len(valid),
                "duplicate_time_rows": int(valid.timestamp.duplicated().sum()),
                "speed_lt_zero_rows": int(values.speed.lt(0).sum()),
                "max_listed_speed": float(values.speed.max()),
            })
            # Count a time once before taking the median of a sampled day.
            distinct = valid.groupby("timestamp")["displacement"].median()
            daily = distinct.groupby(distinct.index.normalize()).median().rename(sheet.title)
            rows.append(daily)
    finally:
        workbook.close()
    panel = pd.concat(rows, axis=1).sort_index()
    return panel, pd.DataFrame(audit)


def robust_slope(window):
    days = np.flatnonzero(np.isfinite(window))
    if len(days) < 3 or days[-1] - days[0] < 3:
        return np.nan
    first, second = np.triu_indices(len(days), k=1)
    values = window[days]
    return np.median((values[second] - values[first]) / (days[second] - days[first]))


def gnss_features(panel, calendar):
    station_slopes = (panel.reindex(calendar).shift(ISSUE_LAG_DAYS)
                      .rolling(GNSS_WINDOW, min_periods=3).apply(robust_slope, raw=True))
    usable = station_slopes.notna().sum(axis=1)
    physical = station_slopes.median(axis=1).where(usable.ge(MIN_STATIONS))
    return pd.DataFrame({"usable_stations": usable, "station_slope_median": physical})


def full_features(panel, production, calendar):
    engineered = _engineering_features(production, calendar)
    normal = production["production_opinion"].eq("正常生产").astype(float)
    engineered["normal_production_d2"] = (
        normal.where(production["opinion_valid"].eq(1)).reindex(calendar).shift(ISSUE_LAG_DAYS)
    )
    return engineered.join(gnss_features(panel, calendar))


def calibrate(features, offsets, observed, fit_mask):
    train = features.loc[fit_mask]
    center = train.median()
    assert center.notna().all(), "An input has no usable fitting values"
    spread = train.fillna(center).std(ddof=0).replace(0, 1.0)
    standardized = ((features.fillna(center) - center) / spread).clip(-FEATURE_CLIP, FEATURE_CLIP)
    design = np.column_stack((np.ones(len(features)), standardized.to_numpy()))
    fit_design, fit_counts = design[fit_mask], observed[fit_mask]
    fit_offset = np.log(offsets[fit_mask])

    def objective(weights):
        eta = fit_offset + fit_design @ weights
        mean = np.exp(eta)
        log_loss = np.mean(mean - fit_counts * eta) + 0.5 * RIDGE * (weights[1:] @ weights[1:])
        gradient = fit_design.T @ (mean - fit_counts) / len(fit_counts)
        gradient[1:] += RIDGE * weights[1:]
        return log_loss, gradient

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B",
                      options={"maxiter": 1000, "gtol": 1e-10, "ftol": 1e-13})
    assert result.success, result.message
    assert np.linalg.norm(result.jac, ord=np.inf) < 1e-6
    rates = offsets * np.exp(design @ result.x)
    assert np.isfinite(rates).all() and (rates > 0).all()
    return rates, {
        "intercept": float(result.x[0]),
        "coefficients_standardized": dict(zip(features.columns, result.x[1:].tolist())),
        "fit_median": center.to_dict(),
        "fit_standard_deviation": spread.to_dict(),
        "optimization_gradient_maxabs": float(np.linalg.norm(result.jac, ord=np.inf)),
    }


def frozen_baseline(domain, canonical):
    domain_calendar = pd.date_range(*domain["calendar"], name="day")
    counts = _counts_by_date(canonical, domain_calendar)
    archive_path = FROZEN / "6306_main/temporal_forecasts.csv"
    archive_protocol = _read_json(FROZEN / "6306_main/temporal_summary.json")["protocol"]
    recent = archive_protocol["selected"][str(THRESHOLD)]["recent_rate"]
    assert recent == {"window_days": 60, "prior_exposure_days": 7}
    first = pd.Timestamp(archive_protocol["first_fit_target_day"])
    last = pd.Timestamp(archive_protocol["last_fit_target_day"])
    assert last < FIT_START
    cut = pd.read_csv(archive_path, parse_dates=["day", "asof_day"])
    baseline = (cut.loc[cut.threshold_j.eq(THRESHOLD) & cut.model.eq("recent_rate")]
                .set_index("day", verify_integrity=True).sort_index())
    pd.testing.assert_series_equal(baseline.n_obs, counts.loc[baseline.index, THRESHOLD], check_names=False)
    assert (baseline.asof_day == baseline.index - pd.Timedelta(days=ISSUE_LAG_DAYS)).all()
    reproduced = _recent_rate(counts[THRESHOLD], recent["window_days"], counts.loc[first:last, THRESHOLD].mean())
    np.testing.assert_allclose(reproduced.reindex(baseline.index), baseline.mu, rtol=0, atol=1e-13)
    return domain_calendar, counts, reproduced.rename("frozen_mu")


def verify_cutoff(panel, production, calendar, features, counts):
    _verify_issue_cutoff(counts, production, _engineering_features(production, calendar))
    checked = []
    for day in pd.to_datetime(["2022-08-01", "2023-01-01", "2023-06-17", "2023-10-23"]):
        available = day - pd.Timedelta(days=ISSUE_LAG_DAYS)
        altered_panel = panel.copy()
        altered_panel.loc[altered_panel.index > available] = 123_456.0
        altered_reports = production.copy()
        altered_reports.loc[altered_reports.index > available, "production_opinion"] = "正常生产"
        altered_reports.loc[altered_reports.index > available, "opinion_valid"] = 1
        changed = full_features(altered_panel, altered_reports, calendar)
        pd.testing.assert_series_equal(changed.loc[day], features.loc[day])
        checked.append(str(day.date()))
    return checked


def score_forecasts(inputs, raw_rates, mark_share):
    results = []
    for name, means in raw_rates.items():
        base = inputs.copy()
        for count_name, actual, rate in (
            ("C+D", base["observed_cd"], means),
            ("D", base["observed_d"], means * mark_share),
        ):
            probability, scores = _forecast_scores(actual.to_numpy(), rate)
            results.append(base.assign(
                arm=name, threshold=count_name, observed=actual, mu=rate, p_any=probability,
                **scores,
            ))
    return pd.concat(results, ignore_index=True)


def daily_metrics(forecasts):
    rows = []
    for (split, threshold, arm), group in forecasts.groupby(["split", "threshold", "arm"], sort=False):
        positive = group.observed.gt(0)
        # Outcome-selected strata are descriptive rather than validation cohorts.
        cohorts = {
            "same_calendar": group,
            "four_stations_or_more": group.loc[group.usable_stations.ge(MIN_STATIONS)],
            "observed_positive_days_diagnostic": group.loc[positive],
            "observed_zero_days_diagnostic": group.loc[~positive],
        }
        for cohort, selected in cohorts.items():
            if selected.empty:
                continue
            rows.append({
                "split": split, "threshold": threshold, "arm": arm, "cohort": cohort,
                "days": len(selected), "event_days": int(selected.observed.gt(0).sum()),
                "observed_events": int(selected.observed.sum()), "expected_events": selected.mu.sum(),
                **selected[["poisson_nll", "brier", "occurrence_log_loss", "count_mae"]].mean().to_dict(),
            })
    return pd.DataFrame(rows)


def paired_intervals(forecasts):
    rows = []
    reproductive = forecasts.loc[forecasts.split.eq("evaluation") & forecasts.threshold.eq("C+D")]
    for candidate, baseline in PAIRS:
        left = reproductive.loc[reproductive.arm.eq(candidate)].set_index("day", verify_integrity=True)
        right = reproductive.loc[reproductive.arm.eq(baseline)].set_index("day", verify_integrity=True)
        pd.testing.assert_index_equal(left.index, right.index)
        pd.testing.assert_index_equal(left.index, pd.date_range(TEST_START, TEST_END, name="day"))
        n = len(left)
        for block in (14, 28):
            rng = np.random.default_rng(6306 + block)
            starts = rng.integers(n, size=(4_000, int(np.ceil(n / block))))
            samples = (starts[:, :, None] + np.arange(block)).reshape(4_000, -1)[:, :n] % n
            for metric in ("poisson_nll", "brier", "occurrence_log_loss"):
                delta = (left[metric] - right[metric]).to_numpy()
                lower, upper = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
                rows.append({
                    "candidate": candidate, "baseline": baseline, "metric": metric,
                    "block_days": block, "days": n, "mean_delta": delta.mean(),
                    "ci95_lower": lower, "ci95_upper": upper,
                })
    return pd.DataFrame(rows)


def show_summary(out, metrics, intervals, station_audit, feature_tally):
    selected = metrics.loc[metrics.split.eq("evaluation") & metrics.cohort.eq("same_calendar")]
    pairs = intervals.loc[intervals.candidate.eq("recent_plus_engineering_gnss") & intervals.metric.eq("poisson_nll")]
    lines = [
        "# 东滩 6306 地表沉降的滞后增量检验", "",
        "每日目标为固定三维研究域内的目录事件次数。C+D 阈值为 10 kJ，D 阈值为 100 kJ。", "",
        "冻结近期率已逐日复现历史存档。采动项为累计推进、近七日进尺和日报生产状态。"
        "沉降特征是截至 D−2 的近七日日位移 Theil–Sen 斜率的跨站中位数。"
        "每站至少测到三天且跨三日，至少四站进入中位数。缺测用拟合期中位数中性化，有效站数单独检验。"
        "归档速度列用于质控，回归使用位移重算。输入原单位未单独确认。", "",
        f"拟合 {FIT_START.date()} 至 {FIT_END.date()}，留后 {TEST_START.date()} 至 {TEST_END.date()}。"
        "所有归一化和权重使用拟合段。D 级以既有固定标记率乘 C+D 日率，未对 D 级另选模型。", "",
        f"拟合段实录 {feature_tally['fit_cd']} 起 C+D（{feature_tally['fit_d']} 起 D）。"
        f"留后有 {feature_tally['evaluation_days_above_fit_chainage']} 日的起报前累计推进超过拟合段最高值，"
        "说明留后还检验了推进阶段外推。", "",
        "| 能级 | 模型 | 日期数 | 实录起数 | 预计总次数 | 次数 NLL | 有震 Brier |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in selected.itertuples():
        lines.append(f"| {row.threshold} | {ARM_LABELS[row.arm]} | {row.days} | {row.observed_events} | "
                     f"{row.expected_events:.2f} | {row.poisson_nll:.5f} | {row.brier:.5f} |")
    lines += ["", "### C+D 配对次数 NLL", "", "差值为加沉降组减参照组，负值表示落在更高的预测概率处。", "",
              "| 参照 | 时间块 | 平均差 | 95% 区间 |", "| --- | ---: | ---: | --- |"]
    for row in pairs.itertuples():
        lines.append(f"| {ARM_LABELS[row.baseline]} | {row.block_days} 日 | {row.mean_delta:+.5f} | "
                     f"[{row.ci95_lower:+.5f}, {row.ci95_upper:+.5f}] |")
    direct = pairs.loc[pairs.baseline.eq("recent_plus_engineering_availability")]
    lower = direct.ci95_lower.min()
    upper = direct.ci95_upper.max()
    if upper < 0:
        interpretation = "加入沉降后，同日次数评分在两个时间块尺度均改善。"
    elif lower > 0:
        interpretation = "加入沉降后，同日次数评分在两个时间块尺度均变差。"
    else:
        interpretation = "这组数据对沉降的次数评分增量证据不足。"
    lines += ["", interpretation, "",
              f"八站归档 {station_audit.rows.sum():,} 行，试验留后 {feature_tally['evaluation_days']} 天中 "
              f"{feature_tally['evaluation_gnss_supported_days']} 天有足够的起报前斜率输入。"
              "GNSS 时间按北京时间的观测日期处理，实时发布延迟待核。"
              "监测覆盖尚缺独立证明，零值按冻结目录零记录评分。日期曾用于论文回顾性比较。", "",
              "按冻结配置的坐标边界重新判域，逐日实录与既有时间分支完全一致。"
              f"旧表入域标记在本次留后 C+D 范围有 {feature_tally['evaluation_legacy_flag_exclusions']} 条误入，"
              "细项见 `legacy_domain_mismatch.csv`。", ""]
    (out / "实验结果.md").write_text("\n".join(lines), encoding="utf-8")


def plot_validation(out, forecasts):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter, MonthLocator

    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    sample = forecasts.loc[forecasts.split.eq("evaluation") & forecasts.threshold.eq("C+D")]
    means = sample.pivot(index="day", columns="arm", values="mu")
    losses = sample.pivot(index="day", columns="arm", values="poisson_nll")
    observations = sample.loc[sample.arm.eq("recent_rate")].set_index("day").observed
    fig, (count_plot, score_plot) = plt.subplots(2, 1, figsize=(8.4, 6.0), sharex=True, layout="constrained")
    count_plot.step(observations.index, observations.cumsum(), where="post", color="#242424", label="目录实录")
    colors = ("#2b67a4", "#9f6e27", "#89949b", "#007e73")
    for color, (arm, label) in zip(colors, ARM_LABELS.items(), strict=True):
        count_plot.plot(means.index, means[arm].cumsum(), color=color, label=label, linewidth=1.45)
    count_plot.set_ylabel("累计起数")
    count_plot.set_title("6306 地表沉降增量检验 · C+D 留后期")
    count_plot.legend(ncols=2, frameon=False, fontsize=9)
    candidate = losses["recent_plus_engineering_gnss"]
    for arm, color in (("recent_rate", colors[0]), ("recent_plus_engineering_availability", colors[-1])):
        score_plot.plot(losses.index, (candidate - losses[arm]).cumsum(), color=color, linewidth=1.5,
                        label=f"加沉降组 相对 {ARM_LABELS[arm]}")
    score_plot.axhline(0, color="#8d8d8d", linestyle="--", linewidth=0.8)
    score_plot.set_ylabel("累计次数 NLL 差")
    score_plot.set_xlabel("目标日（2023 年）")
    score_plot.legend(frameon=False, fontsize=9)
    score_plot.xaxis.set_major_locator(MonthLocator())
    score_plot.xaxis.set_major_formatter(DateFormatter("%m月"))
    for axes in (count_plot, score_plot):
        axes.grid(axis="y", color="#dddddd", linewidth=0.6)
        axes.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "gnss_holdout.png", dpi=220)
    plt.close(fig)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    cli.add_argument("--gnss-file", type=Path, help="Read an already extracted copy of the one workbook")
    cli.add_argument("--output", default=DEFAULT_OUTPUT, type=Path)
    args = cli.parse_args()
    from_archive = archive_workbook(args.archive)
    payload = from_archive if args.gnss_file is None else args.gnss_file.read_bytes()
    assert payload == from_archive, "Extracted workbook differs from the archive member"
    panel, station_audit = read_gnss(payload)
    domain_path = REPO / "config/domain.json"
    catalogue_path = REPO / "data/source/events_local.csv"
    production_path = REPO / "data/reference/production_daily.csv"
    domain = _read_json(domain_path)
    canonical, _ = _load_events(catalogue_path, domain)
    assert canonical.event_id.is_unique and canonical.source_row.is_unique
    calendar, counts, baseline = frozen_baseline(domain, canonical)
    production = (pd.read_csv(production_path, parse_dates=["source_day"])
                  .set_index("source_day", verify_integrity=True).reindex(calendar))
    features = full_features(panel, production, calendar)
    gnss_cutoff_checks = verify_cutoff(panel, production, calendar, features, counts)
    fit_full = calendar.to_series().between(FIT_START, FIT_END).to_numpy()
    test_full = calendar.to_series().between(TEST_START, TEST_END).to_numpy()
    report_mask = fit_full | test_full
    fit = fit_full[report_mask]
    assert fit.sum() == 161 and test_full.sum() == 296 and not (fit_full & test_full).any()
    inputs = features.loc[report_mask].copy()
    inputs = inputs.assign(
        split=np.where(fit, "fit", "evaluation"),
        observed_cd=counts.loc[report_mask, THRESHOLD],
        observed_d=counts.loc[report_mask, D_THRESHOLD],
        asof_day=inputs.index - pd.Timedelta(days=ISSUE_LAG_DAYS),
        catalog_count=counts.loc[report_mask, "catalog_count"],
    ).rename_axis("day").reset_index()
    rates = {"recent_rate": baseline.loc[report_mask].to_numpy()}
    frozen_offset = rates["recent_rate"]
    fits = {}
    outcomes = inputs.observed_cd.to_numpy()
    for arm in list(ARMS)[1:]:
        rates[arm], fits[arm] = calibrate(inputs[list(ARMS[arm])], frozen_offset, outcomes, fit)
        # Refitting with replaced evaluation outcomes must leave all fitted predictions identical.
        changed = outcomes.copy()
        changed[~fit] += 100
        mutation, _ = calibrate(inputs[list(ARMS[arm])], frozen_offset, changed, fit)
        np.testing.assert_array_equal(rates[arm], mutation)

    frozen_mark = _read_json(FROZEN / "d_temporal/experiment.json")["forecast"]["train_mark_share"]
    forecasts = score_forecasts(inputs, rates, frozen_mark)
    metrics = daily_metrics(forecasts)
    intervals = paired_intervals(forecasts)
    evaluator = inputs.loc[inputs.split.eq("evaluation")]
    flagged = pd.read_csv(catalogue_path, usecols=["event_id", "source_row", "timestamp", "energy_j", "z_m",
                                                  "local_x_m", "local_y_m", "in_study_domain"])
    day = pd.to_datetime(flagged.timestamp, utc=True).dt.tz_convert(domain["timezone"]).dt.tz_localize(None)
    mismatches = flagged.loc[day.dt.normalize().between(TEST_START, TEST_END) & flagged.energy_j.ge(THRESHOLD)
                             & flagged.in_study_domain.eq(True) & ~flagged.event_id.isin(canonical.event_id)]
    tally = {
        "evaluation_days": len(evaluator),
        "evaluation_gnss_supported_days": int(evaluator.usable_stations.ge(MIN_STATIONS).sum()),
        "evaluation_days_above_fit_chainage": int(evaluator.chainage_d2_m.gt(inputs.loc[fit, "chainage_d2_m"].max()).sum()),
        "evaluation_legacy_flag_exclusions": len(mismatches),
        "evaluation_cd": int(evaluator.observed_cd.sum()),
        "evaluation_d": int(evaluator.observed_d.sum()),
        "fit_cd": int(inputs.loc[fit, "observed_cd"].sum()),
        "fit_d": int(inputs.loc[fit, "observed_d"].sum()),
    }
    receipt = {
        "sources": {str(path): _hash(path) for path in (
            args.archive, domain_path, catalogue_path, production_path,
            FROZEN / "6306_main/temporal_forecasts.csv", FROZEN / "6306_main/temporal_summary.json",
            FROZEN / "d_temporal/experiment.json", Path(__file__).resolve(),
        )},
        "archive_member": ARCHIVE_FILE,
        "domain": domain["domain_id"],
        "fit": [str(FIT_START.date()), str(FIT_END.date())],
        "evaluation": [str(TEST_START.date()), str(TEST_END.date())],
        "lag_days": ISSUE_LAG_DAYS,
        "gnss_slope_window_days": GNSS_WINDOW,
        "minimum_stations_to_aggregate": MIN_STATIONS,
        "minimum_station_days": 3,
        "minimum_station_day_span": 3,
        "gnss_cutoff_perturbation_checks": gnss_cutoff_checks,
        "evaluation_outcome_mutation_preserves_fitted_predictions": True,
        "ridge_penalty_on_non_intercept_coefficients": RIDGE,
        "training_standardized_predictor_clip": FEATURE_CLIP,
        "frozen_d_mark_share": frozen_mark,
        "parameters": fits,
        **tally,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    with np.errstate(invalid="ignore"):
        for name, table in (("station_audit", station_audit), ("daily_forecasts", forecasts),
                            ("daily_metrics", metrics), ("paired_intervals", intervals),
                            ("legacy_domain_mismatch", mismatches)):
            table.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    (args.output / "experiment.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2,
                                                              allow_nan=False) + "\n", encoding="utf-8")
    show_summary(args.output, metrics, intervals, station_audit, tally)
    plot_validation(args.output, forecasts)


if __name__ == "__main__":
    main()
