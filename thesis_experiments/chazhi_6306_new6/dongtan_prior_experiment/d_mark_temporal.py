"""Replay a D-grade event mark on the frozen 6306 C+D daily rate."""

from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.special import gammaln, xlogy, xlog1py

from data import REPO, _hash, _load_events, _read_json


ARCHIVE = REPO / "results/dongtan_engineering_prior_v3"
DEFAULT_OUTPUT = REPO / "results/dongtan_d_mark_transfer_v1/temporal"
CD_THRESHOLD_J = 10_000
D_THRESHOLD_J = 100_000
LAG_DAYS = 2
RECENT_WINDOW_DAYS = 60
PSEUDO_EVENTS = 25
MARK_MODELS = ("fixed_train_share", "recent_60d_shrunk_share")
BLOCK_LENGTHS = (14, 28)


def catalog_counts(domain, events):
    days = pd.date_range(*domain["calendar"], freq="D", name="date")
    rows = events.loc[events["energy_j"].ge(CD_THRESHOLD_J)].copy()
    rows["is_D"] = rows["energy_j"].ge(D_THRESHOLD_J)
    counts = rows.groupby("day")["is_D"].agg(observed_cd="size", observed_D="sum")
    return counts.reindex(days, fill_value=0), rows


def frozen_rates(receipt, paths, counts, validation_start, evaluation_start):
    assert all(_hash(paths[name]) == receipt["input_audit"]["sources"][name]["sha256"]
               for name in ("events", "catalog_manifest", "domain"))
    assert all(_hash(paths[name]) == receipt["result_files"][paths[name].name]
               for name in ("archive_forecasts", "archive_summary"))

    summary = _read_json(paths["archive_summary"])
    assert summary["protocol"]["latest_feature_day"].startswith("D-2")
    archived = pd.read_csv(paths["archive_forecasts"], parse_dates=["day", "asof_day"])
    canonical_dates = counts.index[counts.index >= validation_start]
    rates = {}
    for threshold, outcome in ((CD_THRESHOLD_J, "observed_cd"), (D_THRESHOLD_J, "observed_D")):
        table = (archived.loc[archived["threshold_j"].eq(threshold) &
                              archived["model"].eq("recent_rate")]
                 .set_index("day", verify_integrity=True).sort_index())
        pd.testing.assert_index_equal(table.index.rename("date"), canonical_dates)
        np.testing.assert_array_equal(table["n_obs"], counts.loc[canonical_dates, outcome])
        np.testing.assert_array_equal(table["asof_day"], canonical_dates - pd.Timedelta(days=LAG_DAYS))
        np.testing.assert_array_equal(table["split"], np.where(table.index < evaluation_start,
                                                              "validation", "evaluation"))
        assert (table["mu"].gt(0) & np.isfinite(table["mu"])).all()
        rates[threshold] = table["mu"].rename_axis("date")
    return rates, {str(threshold): summary["protocol"]["selected"][str(threshold)]["recent_rate"]
                   for threshold in rates}


def recent_share(counts, train_share):
    history = counts.shift(LAG_DAYS).rolling(RECENT_WINDOW_DAYS, min_periods=1).sum().fillna(0)
    return (history["observed_D"] + PSEUDO_EVENTS * train_share) / (history["observed_cd"] + PSEUDO_EVENTS)


def score(rows, model, mu, q_d):
    result = rows.assign(model=model, q_d=q_d, mu=mu)
    observed = result["observed_D"]
    result["p_any"] = -np.expm1(-mu)
    result["poisson_nll"] = mu - xlogy(observed, mu) + gammaln(observed + 1)
    positive_day = observed.gt(0)
    result["occurrence_nll"] = np.where(positive_day, -np.log(result["p_any"]), mu)
    result["brier"] = (positive_day.astype(float) - result["p_any"]) ** 2
    result["mark_nll_sum"] = (-xlogy(observed, q_d)
                              - xlog1py(result["observed_cd"] - observed, -q_d))
    return result


def paired_intervals(forecasts):
    rows = []
    for split, frame in forecasts.groupby("split", sort=False):
        base = frame.loc[frame["model"].eq(MARK_MODELS[0])].set_index("date")
        for arm in (*MARK_MODELS[1:], "selected_mark", "direct_d_recent_rate"):
            candidate = frame.loc[frame["model"].eq(arm)].set_index("date")
            pd.testing.assert_index_equal(candidate.index, base.index)
            for metric in ("poisson_nll", "occurrence_nll", "brier"):
                delta = (candidate[metric] - base[metric]).to_numpy()
                for block in BLOCK_LENGTHS:
                    rng = np.random.default_rng(6306 + block)
                    starts = rng.integers(0, len(delta), (4000, int(np.ceil(len(delta) / block))))
                    calendar_ix = ((starts[:, :, None] + np.arange(block)) % len(delta))
                    draws = delta[calendar_ix.reshape(len(starts), -1)[:, :len(delta)]].mean(axis=1)
                    lower, upper = np.quantile(draws, [0.025, 0.975])
                    rows.append({"split": split, "model": arm, "reference": MARK_MODELS[0],
                                 "metric": metric, "days": len(delta), "block_days": block,
                                 "mean_delta": delta.mean(), "lower_95": lower, "upper_95": upper})
    return pd.DataFrame(rows)


def summarize(forecasts):
    rows = []
    for (split, model), days in forecasts.groupby(["split", "model"], sort=False):
        observed_days = days["observed_D"].gt(0).sum()
        rows.append({
            "split": split, "model": model, "days": len(days),
            "observed_cd": int(days["observed_cd"].sum()),
            "observed_D": int(days["observed_D"].sum()),
            "predicted_D": days["mu"].sum(),
            "days_with_D": int(observed_days), "predicted_days_with_D": days["p_any"].sum(),
            "poisson_nll": days["poisson_nll"].mean(), "occurrence_nll": days["occurrence_nll"].mean(),
            "brier": days["brier"].mean(),
            "mark_nll_per_cd_event": (days["mark_nll_sum"].sum() / days["observed_cd"].sum()
                                      if days["q_d"].notna().all() else np.nan),
        })
    return pd.DataFrame(rows)


def chinese_summary(summary, trained_share, selected, out):
    label = {
        "fixed_train_share": "固定 D 占比",
        "recent_60d_shrunk_share": "近期 60 日收缩 D 占比",
        "selected_mark": "验证期锁定的 D 占比",
        "direct_d_recent_rate": "直接预测 D 级的近期率",
    }
    lines = [
        "# 6306 次日 D 级计数与能级标记",
        "",
        "沿用冻结的 6306 C+D 近期率预测。以 C+D 事件为分母，把 D 级标记概率乘以日次数预测得到 D 级期望次数。",
        f"训练期固定 D 占比为 {trained_share:.2%}。动态规则用截至起报日减两日的前 60 日记录，将 D 占比向训练期总体比例收缩。",
        f"按 2022 年可用于选型的逐日 D 级计数 NLL 锁定了「{label[selected]}」。",
        "",
        "| 分期 | 方法 | 观测 D 级次数 | 预测 D 级期望总数 | 日次数 NLL | 有震 Brier | 逐震标记 NLL |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples():
        split = "验证" if row.split == "validation" else "留后"
        mark = f"{row.mark_nll_per_cd_event:.4f}" if np.isfinite(row.mark_nll_per_cd_event) else "—"
        lines.append(f"| {split} | {label[row.model]} | {row.observed_D} | {row.predicted_D:.2f} | "
                     f"{row.poisson_nll:.5f} | {row.brier:.5f} | {mark} |")
    lines += [
        "",
        "留后日期此前已用于实验。表格衡量记录矿震，零记录日期的监测完整性仍需独立核实。",
        "有震概率基于 Poisson 分布。小样本与配对区间见逐日表和区间表。",
        "",
    ]
    (out / "实验小结.md").write_text("\n".join(lines), encoding="utf-8")


def run(output):
    paths = {
        "domain": REPO / "config/domain.json",
        "events": REPO / "data/source/events_local.csv",
        "catalog_manifest": REPO / "data/source/manifest.json",
        "archive_forecasts": ARCHIVE / "temporal_forecasts.csv",
        "archive_summary": ARCHIVE / "temporal_summary.json",
        "archive_receipt": ARCHIVE / "run_receipt.json",
        "catalog_read_code": Path(__file__).with_name("data.py"),
        "script": Path(__file__),
    }
    domain = _read_json(paths["domain"])
    expected_source = next(row["snapshot_sha256"] for row in _read_json(paths["catalog_manifest"])
                           if row["file"] == "events_local.csv")
    assert _hash(paths["events"]) == expected_source
    assert domain["energy_edges_j"][1:] == [CD_THRESHOLD_J, D_THRESHOLD_J]
    events, _ = _load_events(paths["events"], domain)
    counts, cd_events = catalog_counts(domain, events)
    validation_start = pd.Timestamp(f"{domain['splits']['validation_year']}-01-01")
    evaluation_start = pd.Timestamp(domain["splits"]["evaluation_start"])
    lag = pd.Timedelta(days=LAG_DAYS)
    rates, archive_parameters = frozen_rates(_read_json(paths["archive_receipt"]), paths, counts,
                                             validation_start, evaluation_start)

    first_training_day = counts.index[domain["history"]["lookback_days"]]
    last_training_day = min(pd.Timestamp(domain["splits"]["train_end"]), validation_start - lag)
    last_validation_selection_day = evaluation_start - lag
    train = counts.loc[first_training_day:last_training_day]
    assert train.index.max() <= validation_start - lag
    train_share = float(train["observed_D"].sum() / train["observed_cd"].sum())
    assert 0 < train_share < 1
    dynamic = recent_share(counts, train_share)
    cutoff_checks = pd.to_datetime(["2022-01-01", "2022-09-01", "2023-01-01", "2023-10-01"])
    for date in cutoff_checks:
        mutated = counts.copy()
        mutated.loc[date - lag + pd.Timedelta(days=1):, "observed_cd"] += 100
        mutated.loc[date - lag + pd.Timedelta(days=1):, "observed_D"] += 99
        assert recent_share(mutated, train_share).at[date] == dynamic.at[date]

    daily = counts.loc[validation_start:].copy()
    daily["asof_date"] = daily.index - lag
    daily["split"] = np.where(daily.index < evaluation_start, "validation", "evaluation")
    assert daily.groupby("split").size().to_dict() == {"evaluation": 383, "validation": 365}
    daily["mu_cd"] = rates[CD_THRESHOLD_J]
    fixed_q = pd.Series(train_share, index=daily.index)
    dynamic_q = dynamic.reindex(daily.index)
    assert dynamic_q.between(0, 1, inclusive="neither").all()

    # Fit-free candidate selection exposes only the validation window.
    candidate_shares = dict(zip(MARK_MODELS, (fixed_q, dynamic_q), strict=True))
    selection_days = daily.loc[:last_validation_selection_day]
    assert selection_days["split"].eq("validation").all()
    selection = []
    for model in MARK_MODELS:
        q_d = candidate_shares[model].loc[selection_days.index]
        scored = score(selection_days, model, selection_days["mu_cd"] * q_d, q_d)
        selection.append({"model": model, "validation_days": len(selection_days),
                          "validation_poisson_nll": float(scored["poisson_nll"].mean())})
    selected = min(selection, key=lambda item: item["validation_poisson_nll"])["model"]
    assert selected in MARK_MODELS

    forecasts = [score(daily, model, daily["mu_cd"] * q_d, q_d)
                 for model, q_d in candidate_shares.items()]
    forecasts.append(score(daily, "selected_mark", daily["mu_cd"] * candidate_shares[selected],
                           candidate_shares[selected]))
    forecasts.append(score(daily, "direct_d_recent_rate", rates[D_THRESHOLD_J], np.nan))
    forecasts = pd.concat(forecasts).rename_axis("date").reset_index()
    for model in MARK_MODELS + ("selected_mark",):
        arm = forecasts[forecasts["model"].eq(model)]
        np.testing.assert_array_equal(arm["mu_cd"], rates[CD_THRESHOLD_J])
        assert arm["mu"].le(arm["mu_cd"]).all()
    for item in selection:
        item["selected"] = item["model"] == selected
    assert sum(item["selected"] for item in selection) == 1

    scores = summarize(forecasts)
    pairs = paired_intervals(forecasts)
    marked = forecasts.loc[forecasts["q_d"].notna(), ["date", "split", "model", "q_d"]]
    mark_scores = marked.merge(cd_events[["day", "event_id", "source_row", "energy_j", "is_D"]],
                                left_on="date", right_on="day", how="inner", validate="many_to_many")
    assert not mark_scores.duplicated(["event_id", "model"]).any()
    mark_scores["mark_nll"] = np.where(mark_scores["is_D"], -np.log(mark_scores["q_d"]),
                                      -np.log1p(-mark_scores["q_d"]))
    for row in scores.loc[scores["mark_nll_per_cd_event"].notna()].itertuples():
        match = mark_scores.loc[mark_scores["model"].eq(row.model) & mark_scores["split"].eq(row.split)]
        np.testing.assert_allclose(match["mark_nll"].mean(), row.mark_nll_per_cd_event, atol=1e-15)
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (
        ("daily_forecasts", forecasts), ("summary", scores),
        ("selection", pd.DataFrame(selection)), ("paired_intervals", pairs),
        ("event_marks", mark_scores.drop(columns="day")),
    ):
        table.fillna("").to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig",
                                date_format="%Y-%m-%d")
    chinese_summary(scores, train_share, selected, output)
    record = {
        "target": {"C+D_j_inclusive": CD_THRESHOLD_J, "D_j_inclusive": D_THRESHOLD_J,
                   "domain": domain["domain_id"], "timezone": domain["timezone"]},
        "lag_days": LAG_DAYS,
        "forecast": {"recent_window_days": RECENT_WINDOW_DAYS, "pseudo_events": PSEUDO_EVENTS,
                     "train_mark_share": train_share, "archive_recent_rate_parameters": archive_parameters,
                     "binary_probability_model": "Poisson, P(N_D >= 1) = 1 - exp(-mu_D)"},
        "training": {"first_day": str(first_training_day.date()), "last_day": str(last_training_day.date()),
                     "fit_days": len(train), "cd_events": int(train["observed_cd"].sum()),
                     "D_events": int(train["observed_D"].sum())},
        "selection": {"metric": "mean daily D-grade Poisson NLL", "last_day": str(last_validation_selection_day.date()),
                      "selection_days": len(selection_days), "ties": "first candidate, fixed training share",
                      "selected_mark_model": selected, "candidates": selection},
        "scope": "Retrospective archive with previously reviewed late holdout. D-2 tracks calendar lag, "
                 "historical publication timestamps and catalogue completeness are unverified. No spatial "
                 "D score or new receiving-face event exposure is supplied by this experiment.",
        "checks": {"future_catalogue_mutation_invariance": cutoff_checks.strftime("%Y-%m-%d").tolist(),
                   "archive_dates_and_counts_match": True, "frozen_CD_forecasts_preserved": True,
                   "event_mark_loss_crosscheck": True},
        "sha256": {str(path): _hash(path) for path in paths.values()},
    }
    (output / "experiment.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().out)
