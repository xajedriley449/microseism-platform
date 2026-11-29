"""Prospectively ordered selection on existing daily energy replay dates."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, LogisticRegression, TweedieRegressor
from sklearn.preprocessing import StandardScaler

from direct_energy_data import THRESHOLDS, load_site


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "energy_optimization"
MAIN_BASE = "history9"
ARCHIVE = ROOT / "direct_energy_experiment"
BLOCK_DAYS = 14
BOOTSTRAPS = 4000


@dataclass(frozen=True)
class Candidate:
    family: str
    arguments: tuple = ()

    @property
    def name(self):
        return self.family + ("_" + "_".join(map(str, self.arguments)) if self.arguments else "")


BASE = Candidate(MAIN_BASE)
CANDIDATES = (
    BASE,
    *(Candidate("window", (w,)) for w in (3, 7, 14, 21, 28, 56)),
    *(Candidate("ewm", (h,)) for h in (2, 4, 8, 16, 32, 64)),
    *(Candidate("robust_ewm", (h, q, r)) for h in (4, 8, 16, 32) for q in (.90, .95, .98) for r in (0., .25)),
    *(Candidate("robust_trend", (fast, slow, cap)) for fast in (3, 7) for slow in (16, 32) for cap in (.95, .98)),
    *(Candidate("tweedie", (alpha, power, source)) for alpha in (.1, 1., 10.) for power in (1.3, 1.6)
      for source in ("target", "all")),
    *(Candidate("hurdle", (alpha, tail, source)) for alpha in (.1, 1., 10.) for tail in (1., .98)
      for source in ("target", "all")),
)


def previous_mean(values, window):
    cumulative = np.r_[0., np.cumsum(values, dtype=np.float64)]
    days = np.arange(len(values))
    return (cumulative[days] - cumulative[np.maximum(days - window, 0)]) / window


def previous_ewm(values, half_life):
    decay = 2. ** (-1. / half_life)
    result = np.empty(len(values), dtype=np.float64)
    state = 0.
    for day, value in enumerate(values):
        result[day] = state
        state = decay * state + (1. - decay) * value
    return result


class DailyData:
    """Raw catalogue totals in threshold units, indexed by consecutive dates."""

    def __init__(self, site):
        self.data = load_site(site)
        self.cohort = self.data.cohort.reset_index(drop=True)
        self.threshold = self.data.threshold_j
        self.origin = min(self.cohort.day.min() - 9, self.data.event_day.min())
        last = max(self.cohort.day.max(), self.data.event_day.max())
        self.issue = self.cohort.day.to_numpy() - self.origin
        all_offsets = self.data.event_day - self.origin
        all_energy = self.data.event_energy_j / self.threshold
        high = all_energy >= 1.
        self.marks = all_energy[high]
        self.mark_days = all_offsets[high]
        self.days = last - self.origin + 1
        self.daily = self.aggregate(self.marks)
        lower = np.bincount(all_offsets[~high], all_energy[~high], minlength=self.days)
        self.actual = self.daily[self.issue]
        self.baseline = previous_mean(self.daily, 9)[self.issue]
        self.features = self.history_features(lower)
        counts = np.bincount(self.mark_days, minlength=self.days)
        np.testing.assert_array_equal(counts[self.issue], self.cohort.n_cd)
        np.testing.assert_allclose(self.baseline * self.threshold,
                                   [self.data.day(d).recent9_j for d in self.cohort.date], atol=2e-7, rtol=0)
        self._cap_cache = {}
        self._ewm_cache = {}

    def aggregate(self, mark_values):
        return np.bincount(self.mark_days, mark_values, minlength=self.days)

    def history_features(self, lower):
        lagged = np.r_[0., self.daily[:-1]]
        daily_columns = [lagged, *(previous_mean(self.daily, w) for w in (3, 9, 21, 54)),
                         previous_ewm(self.daily, 4)]
        positive_share = previous_mean(self.daily > 0., 9)
        history = np.column_stack((*[np.log1p(x) for x in daily_columns], positive_share))
        all_history = np.column_stack((history, *[np.log1p(previous_mean(lower, w)) for w in (3, 9, 30)]))
        return {"target": history[self.issue], "all": all_history[self.issue]}

    def cap_history(self, train, quantile):
        key = (int(train[-1]), quantile)
        if key not in self._cap_cache:
            eligible = np.isin(self.mark_days, self.issue[train])
            cap = float(np.quantile(self.marks[eligible], quantile))
            self._cap_cache[key] = (self.aggregate(np.minimum(self.marks, cap)), cap)
        return self._cap_cache[key]

    def predict(self, config, train, predict):
        name, args = config.family, config.arguments
        if name == MAIN_BASE:
            return self.baseline[predict], {}
        if name == "window":
            return previous_mean(self.daily, args[0])[self.issue[predict]], {}
        if name == "ewm":
            if args[0] not in self._ewm_cache:
                self._ewm_cache[args[0]] = previous_ewm(self.daily, args[0])
            return self._ewm_cache[args[0]][self.issue[predict]], {}
        if name == "robust_ewm":
            half, quantile, restore = args
            clipped, cap = self.cap_history(train, quantile)
            values = previous_ewm((1. - restore) * clipped + restore * self.daily, half)
            return values[self.issue[predict]], {"cap_j": cap * self.threshold}
        if name == "robust_trend":
            fast, slow, quantile = args
            clipped, cap = self.cap_history(train, quantile)
            a, b = (previous_ewm(.8 * clipped + .2 * self.daily, half) for half in (fast, slow))
            scale = np.clip((a + .15) / (b + .15), .5, 2.)
            return (b * scale ** .65)[self.issue[predict]], {"cap_j": cap * self.threshold}

        alpha, shape, source = args
        features = self.features[source]
        scaler = StandardScaler().fit(features[train])
        x_train = np.clip(scaler.transform(features[train]), -5., 5.)
        x_predict = np.clip(scaler.transform(features[predict]), -5., 5.)
        y = self.actual[train]
        if name == "tweedie":
            model = TweedieRegressor(power=shape, link="log", alpha=alpha, max_iter=500).fit(x_train, y)
            return model.predict(x_predict), {}
        active = y > 0.
        occurrence = LogisticRegression(C=1. / alpha, max_iter=500).fit(x_train, active)
        cap = float(np.quantile(y[active], shape)) if shape < 1. else np.inf
        positive = GammaRegressor(alpha=alpha, max_iter=500).fit(x_train[active], np.minimum(y[active], cap))
        prediction = occurrence.predict_proba(x_predict)[:, 1] * np.maximum(1., positive.predict(x_predict))
        return prediction, {"positive_day_cap_j": cap * self.threshold if np.isfinite(cap) else None}


def metric_pair(actual, forecast):
    error = forecast - actual
    return np.array((np.mean(np.abs(error)), np.sqrt(np.mean(error * error))))


def objective(metrics, baseline):
    return float(np.mean(metrics / baseline))


def fold_record(data, train, valid):
    return {key: [data.cohort.iloc[rows[0]].date, data.cohort.iloc[rows[-1]].date, len(rows)]
            for key, rows in (("train", train), ("validation", valid))}


def select_models(data, train, valid):
    # One expanding prefix and three contiguous in-training validation blocks.
    folds = tuple(np.array_split(train[len(train) // 2:], 3))
    rolling = np.concatenate(folds)
    baseline_roll = metric_pair(data.actual[rolling], data.baseline[rolling])
    baseline_valid = metric_pair(data.actual[valid], data.baseline[valid])
    base_folds = [metric_pair(data.actual[block], data.baseline[block]) for block in folds]
    sessions = [(train[train < block[0]], block) for block in folds]
    candidate_rows = []
    details = {}
    for config in CANDIDATES:
        forecast = [data.predict(config, past, block)[0] for past, block in sessions]
        roll_metric = metric_pair(data.actual[rolling], np.concatenate(forecast))
        gains = [base - metric_pair(data.actual[block], prediction) for base, block, prediction
                 in zip(base_folds, folds, forecast, strict=True)]
        candidate_rows.append({"family": config.family, "candidate": config.name,
                               "rolling_mae_kj": roll_metric[0] * data.threshold / 1000,
                               "rolling_rmse_kj": roll_metric[1] * data.threshold / 1000,
                               "rolling_objective": objective(roll_metric, baseline_roll),
                               "positive_rolling_mae_folds": sum(item[0] > 0 for item in gains),
                               "positive_rolling_rmse_folds": sum(item[1] > 0 for item in gains),
                               "positive_both_rolling_folds": sum(np.all(item > 0) for item in gains)})
        details[config.name] = config
    grid = pd.DataFrame(candidate_rows)
    picked = grid.groupby("family", sort=False).rolling_objective.idxmin()
    grid["family_winner"] = grid.index.isin(picked)
    grid["validation_mae_kj"] = grid["validation_rmse_kj"] = grid["validation_objective"] = np.nan
    selected = {}
    for index in picked:
        config = details[grid.at[index, "candidate"]]
        forecast, fitting = data.predict(config, train, valid)
        values = metric_pair(data.actual[valid], forecast)
        grid.loc[index, ["validation_mae_kj", "validation_rmse_kj"]] = values * data.threshold / 1000
        grid.at[index, "validation_objective"] = objective(values, baseline_valid)
        selected[config.family] = (config, fitting)
    winner = grid.loc[grid.validation_objective.idxmin(), "family"]
    grid["promoted_by_validation"] = grid.family.eq(winner) & grid.family_winner
    return winner, selected, grid, [fold_record(data, a, b) for a, b in sessions]


def paired_intervals(actual, baseline, forecast, dates):
    error_a, error_b = baseline - actual, forecast - actual
    block = (dates - dates.min()) // BLOCK_DAYS
    _, index = np.unique(block, return_inverse=True)
    packed = np.column_stack((np.abs(error_a) - np.abs(error_b), error_a ** 2, error_b ** 2, np.ones(len(dates))))
    totals = np.zeros((int(index.max()) + 1, packed.shape[1]))
    np.add.at(totals, index, packed)
    n_blocks = len(totals)
    if n_blocks < 3:
        return np.full((2, 2), np.nan), n_blocks
    draws = np.random.default_rng(4269).integers(n_blocks, size=(BOOTSTRAPS, n_blocks))
    mae, old_sq, new_sq, n = totals[draws].sum(axis=1).T
    deltas = np.column_stack((mae / n, np.sqrt(old_sq / n) - np.sqrt(new_sq / n)))
    return np.quantile(deltas, [.025, .975], axis=0).T, n_blocks


def metrics(data, name, pred, index, role):
    units = data.threshold / 1000.
    y, a, b = data.actual[index] * units, data.baseline[index] * units, pred * units
    ear, ebr = np.abs(y - a), np.abs(y - b)
    strict = y > 0.
    base, score = metric_pair(y, a), metric_pair(y, b)
    ci, blocks = paired_intervals(y, a, b, data.issue[index])
    peak = np.argmax(y)
    lead = (data.issue[index] - data.issue[index].min()) // BLOCK_DAYS
    gain = pd.Series(ear - ebr).groupby(lead).mean()
    return {"site": data.data.name, "threshold_j": data.threshold, "method": name, "role": role,
            "split": data.cohort.iloc[index[0]].split, "days": len(index), "positive_days": int(strict.sum()),
            "zero_days": int((~strict).sum()), "blocks": blocks,
            "baseline_mae_kj": base[0], "baseline_rmse_kj": base[1], "mae_kj": score[0], "rmse_kj": score[1],
            "mae_gain_kj": base[0] - score[0], "rmse_gain_kj": base[1] - score[1],
            "mae_ci_low_kj": ci[0, 0], "mae_ci_high_kj": ci[0, 1],
            "rmse_ci_low_kj": ci[1, 0], "rmse_ci_high_kj": ci[1, 1],
            "day_wins": int(np.sum(ebr < ear - 1e-9)), "day_ties": int(np.sum(np.abs(ebr - ear) <= 1e-9)),
            "zero_day_mae_kj": float(ebr[~strict].mean()), "baseline_zero_day_mae_kj": float(ear[~strict].mean()),
            "active_day_mae_kj": float(ebr[strict].mean()), "baseline_active_day_mae_kj": float(ear[strict].mean()),
            "bias_kj": float(np.mean(b - y)), "peak_actual_kj": float(y[peak]), "peak_predicted_kj": float(b[peak]),
            "peak_history9_kj": float(a[peak]), "peak_date": data.cohort.iloc[index[peak]].date,
            "last_block_mae_gain_kj": float(gain.iloc[-1]), "improved_mae_blocks": int((gain > 0).sum())}


def archive_predictions(data, valid, test):
    folder = ARCHIVE / data.data.name
    old = pd.read_csv(folder / "daily.csv", float_precision="round_trip").set_index("date", verify_integrity=True)
    indexes = np.r_[valid, test]
    matched = old.loc[data.cohort.date.iloc[indexes]]
    split = matched.split.replace({"val": "validation", "eval": "evaluation"})
    np.testing.assert_array_equal(split, data.cohort.split.iloc[indexes])
    np.testing.assert_allclose(matched.actual_j, data.actual[indexes] * data.threshold, rtol=1e-12)
    np.testing.assert_allclose(matched.history9_j, data.baseline[indexes] * data.threshold, atol=2e-7, rtol=0)
    return matched.predicted_j.to_numpy() / data.threshold


def comparison_tables(predictions):
    pairs, periods = [], []
    for (site, split), rows in predictions.groupby(["site", "split"], sort=False):
        selected = rows[rows.role.eq("selected")].set_index("date")
        ewm = rows[rows.method.str.startswith("ewm_")].set_index("date").loc[selected.index]
        actual, selected_j, raw9, ewm_j = (values.to_numpy() / 1000 for values in
                                         (selected.actual_j, selected.predicted_j, selected.history9_j, ewm.predicted_j))
        days = selected.day.to_numpy()
        for comparator, archived in ((MAIN_BASE, raw9), (ewm.method.iloc[0], ewm_j)):
            inc = metric_pair(actual, archived) - metric_pair(actual, selected_j)
            ci, blocks = paired_intervals(actual, archived, selected_j, days)
            pairs.append({"site": site, "split": split, "selected": selected.method.iloc[0],
                          "reference": comparator, "blocks": blocks, "mae_gain_kj": inc[0], "rmse_gain_kj": inc[1],
                          "mae_ci_low_kj": ci[0, 0], "mae_ci_high_kj": ci[0, 1],
                          "rmse_ci_low_kj": ci[1, 0], "rmse_ci_high_kj": ci[1, 1]})
        labels = pd.DatetimeIndex(pd.to_datetime(selected.index)).to_period("M")
        for month in labels.unique():
            part = labels == month
            inc = metric_pair(actual[part], raw9[part]) - metric_pair(actual[part], selected_j[part])
            periods.append({"site": site, "split": split, "month": str(month), "days": int(part.sum()),
                            "mae_gain_kj": inc[0], "rmse_gain_kj": inc[1]})
    return pd.DataFrame(pairs), pd.DataFrame(periods)


def run(site):
    data = DailyData(site)
    train, valid, test = (np.flatnonzero(data.cohort.split.eq(split)) for split in ("train", "validation", "evaluation"))
    winner, selected, grid, folds = select_models(data, train, valid)
    # Evaluation first enters here, after all candidate and family choices were made.
    evaluation = np.r_[valid, test]
    summaries, forecasts = [], []
    predictions = [(config.name, data.predict(config, train, evaluation)[0],
                    "selected" if family == winner else "family_control") for family, (config, _) in selected.items()]
    predictions.append(("archived_direct_cnn", archive_predictions(data, valid, test), "archived_control"))
    for name, values, role in predictions:
        if np.any(~np.isfinite(values)) or np.any(values < 0):
            raise ValueError(f"Invalid predictions for {site}/{name}")
        for index, estimates in ((valid, values[:len(valid)]), (test, values[len(valid):])):
            summaries.append(metrics(data, name, estimates, index, role))
        forecasts.append(data.cohort.iloc[evaluation][["date", "day", "split", "n_cd"]].assign(
            site=site, method=name, role=role, actual_j=data.actual[evaluation] * data.threshold,
            history9_j=data.baseline[evaluation] * data.threshold, predicted_j=values * data.threshold))
    chosen = grid[grid.promoted_by_validation].iloc[0]
    main = next(row for row in summaries if row["role"] == "selected" and row["split"] == "evaluation")
    val_main = next(row for row in summaries if row["role"] == "selected" and row["split"] == "validation")
    main["criterion_met"] = bool(main["mae_gain_kj"] > 0 and main["rmse_gain_kj"] > 0
                                 and main["mae_ci_low_kj"] > 0 and main["rmse_ci_low_kj"] > 0
                                 and val_main["mae_gain_kj"] > 0 and val_main["rmse_gain_kj"] > 0
                                 and chosen.positive_both_rolling_folds >= 2)
    protocol = {"site": site, "threshold_j": data.threshold, "selected_family": winner,
                "selected_model": selected[winner][0].name, "selected_arguments": selected[winner][0].arguments,
                "selected_parameters": selected[winner][1],
                "family_fits": {key: {"model": config.name, **fit} for key, (config, fit) in selected.items()},
                "rolling_origin_folds": folds, "source_sha256": data.data.provenance,
                "archive_daily_sha256": sha256((ARCHIVE / site / "daily.csv").read_bytes()).hexdigest()}
    print(site, winner, selected[winner][0].name,
          f"MAE {main['baseline_mae_kj']:.2f}→{main['mae_kj']:.2f}, RMSE {main['baseline_rmse_kj']:.2f}→{main['rmse_kj']:.2f}",
          "criterion", main["criterion_met"], flush=True)
    return pd.DataFrame(summaries), pd.concat(forecasts, ignore_index=True), grid.assign(site=site), protocol


def write_text(path, value):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False, mode="w", encoding="utf-8") as stream:
        pending = Path(stream.name)
        stream.write(value)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def report(scores, grid, pairs, periods, protocols):
    top = scores[(scores.role == "selected") & (scores.split == "evaluation")]
    lines = ["# 四工作面日累计能量优化", "",
             "次日目标为固定研究域内达标事件的原始焦耳数之和。6306、1208 采用 10,000 J，7303、7304 采用 5,000 J。零达标日保留。基线为起报前九个自然日的原始目录累计能量日均值。更长历史中的目录空日只代表零条记录，监测在线情况不由此确认。", "",
             "在训练期用三个扩展起点的留段比较候选，每类方法只带一个候选进入原验证期，方法按 MAE 与 RMSE 相对基线比值的均值选择。验证期选型完成后，冻结权重和变换，用同一留后日期计算误差。每天允许使用当时已发生的历史目录。旧三视图日模型作为另一个归档对照，未参与选型。", "",
             "留后误差单位为 kJ/日。增益为基线减候选，95% 区间为 14 个自然日成对分块重抽样。留后期在前期已使用，结果是历史复核。联合判据要求留后 MAE 和 RMSE 均下降且双方区间下限为正，验证期两项均下降，三个训练留段中至少两段两项均下降。", "",
             "| 工作面 | 验证选定方法 | MAE 基线→候选 | RMSE 基线→候选 | MAE 增益区间 | RMSE 增益区间 | 留后逐日胜／总日 | 联合判据 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for r in top.itertuples(index=False):
        lines.append(f"| {r.site} | `{r.method}` | {r.baseline_mae_kj:.2f}→{r.mae_kj:.2f} | "
                     f"{r.baseline_rmse_kj:.2f}→{r.rmse_kj:.2f} | [{r.mae_ci_low_kj:.2f}, {r.mae_ci_high_kj:.2f}] | "
                     f"[{r.rmse_ci_low_kj:.2f}, {r.rmse_ci_high_kj:.2f}] | {r.day_wins}／{r.days} | "
                     f"{'达到' if r.criterion_met else '未达到'} |")
    for r in top.itertuples(index=False):
        choice = grid[(grid.site == r.site) & grid.promoted_by_validation].iloc[0]
        lines.extend(("", f"{r.site} 的三个训练留段中有 {choice.positive_both_rolling_folds} 段同时改善两项误差。"
                          f"留后零事件日 MAE 为 {r.baseline_zero_day_mae_kj:.2f}→{r.zero_day_mae_kj:.2f}，"
                          f"正事件日为 {r.baseline_active_day_mae_kj:.2f}→{r.active_day_mae_kj:.2f}。"
                          f"最高能量日为 {r.peak_date}，实测、九日基线和候选分别为 {r.peak_actual_kj:.2f}、"
                          f"{r.peak_history9_kj:.2f}、{r.peak_predicted_kj:.2f} kJ。"))
    mine = next(p for p in protocols if p["site"] == "6306")
    if mine["selected_family"] == "robust_ewm":
        ref = pairs[pairs.site.eq("6306") & pairs.split.eq("evaluation") & pairs.reference.ne(MAIN_BASE)].iloc[0]
        months = periods[periods.site.eq("6306") & periods.split.eq("evaluation")]
        half_life, quantile, restore = mine["selected_arguments"]
        restored = f"、混入 {restore:.0%} 未截尾历史" if restore else ""
        lines.extend(("", f"6306 候选用训练期第 {quantile * 100:g} 百分位 "
                          f"{mine['selected_parameters']['cap_j'] / 1000:.2f} kJ 截尾{restored}，"
                          f"再按 {half_life} 日半衰期做指数平滑。"
                          f"实际评分仍用目录原始能量。相对训练滚动选定的无截尾指数均值，留后 MAE 改善 "
                          f"{ref.mae_gain_kj:.2f} kJ/日，区间 [{ref.mae_ci_low_kj:.2f}, {ref.mae_ci_high_kj:.2f}]。"
                          f"RMSE 改善 {ref.rmse_gain_kj:.2f} kJ/日，区间 [{ref.rmse_ci_low_kj:.2f}, {ref.rmse_ci_high_kj:.2f}]。"
                          f"对九日基线的月 MAE 改善在 {sum(months.mae_gain_kj > 0)}/{len(months)} 个月为正。"))
    lines.extend(("", "[逐日预测](daily_predictions.csv) · [各候选训练与验证](daily_train_validation_candidates.csv) · "
                      "[基线配对误差](daily_reference_pairs.csv) · [自然月增益](daily_monthly_gains.csv) · "
                      "[选型与来源记录](daily_protocol.json)", "",
                      "在 `chazhi_st_triview_integrated` 下使用当前 Python 环境执行 `python -B optimize_energy_daily.py` 即可复算。"))
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(exist_ok=True)
    results = list(zip(*(run(str(site)) for site in THRESHOLDS), strict=True))
    scores, predictions, grid = (pd.concat(frames, ignore_index=True) for frames in results[:3])
    pairs, periods = comparison_tables(predictions)
    for name, frame in (("daily_metrics.csv", scores), ("daily_predictions.csv", predictions),
                        ("daily_train_validation_candidates.csv", grid), ("daily_reference_pairs.csv", pairs),
                        ("daily_monthly_gains.csv", periods)):
        write_text(OUT / name, "\ufeff" + frame.astype(object).where(frame.notna(), "").to_csv(index=False))
    write_text(OUT / "daily_protocol.json", json.dumps({"candidates": [asdict(c) for c in CANDIDATES],
               "selection": "rolling train then original validation; mean of MAE and RMSE ratios to raw history9",
               "evaluation": "retrospective common holdout including zero event days", "block_days": BLOCK_DAYS,
               "bootstrap_repetitions": BOOTSTRAPS, "sites": results[3]}, ensure_ascii=False, allow_nan=False, indent=2))
    write_text(OUT / "daily_report.md", report(scores, grid, pairs, periods, results[3]))


if __name__ == "__main__":
    main()
