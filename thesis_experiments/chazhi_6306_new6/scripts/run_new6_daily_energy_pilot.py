"""Causal C+D energy conversion with the original, frozen HM count predictions."""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/new6_daily_energy_pilot_v1"
CATALOG = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
PREDICTIONS = ROOT / "results/new6_count_field_integration_v1/daily_predictions.csv"
KEYS = ROOT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
SEEDS = (42, 43, 44)
BASE = "train_mean"
METHODS = (BASE, "recent_mean_9d", "recent_mean_60d", "recent_D_share_60d")
RAW_REFERENCE = ("direct_energy_history", "raw_9d_daily_mean")
PRIOR_EVENTS = 20
EXPECTED = {"train": (678, 515), "validation": (365, 36), "evaluation": (383, 139)}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, payload):
    (OUT / name).write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def source_hashes():
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (CATALOG, DOMAIN, PREDICTIONS, KEYS, Path(__file__))}


def load_inputs():
    domain = json.loads(DOMAIN.read_text(encoding="utf8"))
    start, end = map(date.fromisoformat, domain["calendar"])
    n_days = (end - start).days + 1
    event_days = [[] for _ in range(n_days)]
    c_min, d_min = domain["energy_edges_j"][1:]
    for row in read_rows(CATALOG):
        energy = float(row["energy_j"])
        point = [float(row[c]) for c in ("local_x_m", "local_y_m", "z_m")]
        if energy < c_min or not all(domain[f"{a}_min_m"] <= x <= domain[f"{a}_max_m"] for a, x in zip("xyz", point)):
            continue
        day = date.fromisoformat(row["timestamp"][:10])
        assert start <= day <= end
        event_days[(day - start).days].append({"date": day.isoformat(), "source_row": row["source_row"],
                                                "event_id": row["event_id"], "band": "D" if energy >= d_min else "C",
                                                "energy_j": energy})
    hm = defaultdict(dict)
    for row in read_rows(PREDICTIONS):
        if row["method"] != "HM":
            continue
        i, seed, rate = int(row["day_index"]), int(row["seed"]), float(row["mu"])
        assert row["date"] == (start + timedelta(days=i)).isoformat()
        assert len(event_days[i]) == int(row["n_cd"]) and np.isfinite(rate) and rate >= 0
        assert seed not in hm[i]
        hm[i][seed] = rate, row["split"]

    indexes = np.arange(9, n_days)
    assert set(hm) == set(indexes)
    splits = []
    for i in indexes:
        assert set(hm[i]) == set(SEEDS)
        labels = {split for _, split in hm[i].values()}
        assert len(labels) == 1
        splits.append(labels.pop())
    splits = np.array(splits)
    for label, expected in EXPECTED.items():
        days = indexes[splits == label]
        assert (len(days), sum(len(event_days[i]) for i in days)) == expected
    assert list(dict.fromkeys(splits)) == list(EXPECTED)
    original_keys = {(row["split"], row["date"], row["source_row"], row["event_id"], int(row["energy_band"]))
                     for row in read_rows(KEYS)}
    actual_keys = {(split, e["date"], e["source_row"], e["event_id"], 3 if e["band"] == "D" else 2)
                   for i, split in zip(indexes, splits) if split != "train" for e in event_days[i]}
    assert actual_keys == original_keys and len(actual_keys) == 175
    return start, event_days, indexes, splits, hm


def energy_per_event(event_days, indexes, splits):
    training_events = [event for day in indexes[splits == "train"] for event in event_days[day]]
    average = float(np.mean([e["energy_j"] for e in training_events]))
    band_average = {band: float(np.mean([e["energy_j"] for e in training_events if e["band"] == band])) for band in ("C", "D")}
    d_rate = sum(e["band"] == "D" for e in training_events) / len(training_events)
    cumulative = np.cumsum([[0, 0, 0]] + [[sum(e["energy_j"] for e in group), len(group), sum(e["band"] == "D" for e in group)]
                                         for group in event_days], axis=0)
    forecasts = {method: [] for method in METHODS}
    for day in indexes[splits != "train"]:
        assert day >= 60
        s9, n9, _ = cumulative[day] - cumulative[day - 9]
        s60, n60, d60 = cumulative[day] - cumulative[day - 60]
        q = (d60 + PRIOR_EVENTS * d_rate) / (n60 + PRIOR_EVENTS)
        marks = (average, (s9 + PRIOR_EVENTS * average) / (n9 + PRIOR_EVENTS),
                 (s60 + PRIOR_EVENTS * average) / (n60 + PRIOR_EVENTS),
                 (1 - q) * band_average["C"] + q * band_average["D"])
        for method, value in zip(METHODS, marks):
            forecasts[method].append(value)
    assert all(np.isfinite(values).all() and min(values) > 0 for values in forecasts.values())
    stats = {"training_events": len(training_events), "mean_j": average, "band_mean_j": band_average, "D_share": d_rate}
    return {method: np.array(values) for method, values in forecasts.items()}, stats


def summarize(groups, target, predictions, slices):
    rows = []
    for (count, method), prediction in predictions.items():
        for (split, subset), mask in slices.items():
            difference = prediction[mask] - target[mask]
            rows.append({"split": split, "subset": subset, "count_source": count, "energy_rule": method,
                         "days": int(mask.sum()), "events": sum(len(g) for g, use in zip(groups, mask) if use),
                         "MAE_j": float(np.abs(difference).mean()), "RMSE_j": float(np.sqrt(np.mean(difference**2))),
                         "mean_bias_j": float(difference.mean()), "observed_sum_j": float(target[mask].sum()),
                         "predicted_sum_j": float(prediction[mask].sum())})
    return rows


def bootstrap(dates, target, predictions, slices, winner):
    rows = []
    fixed = ("HM_mean", BASE)
    pairs = [(("HM_mean", method), fixed) for method in METHODS[1:]]
    pairs.append((("HM_mean", winner), RAW_REFERENCE))
    for (split, subset), mask in slices.items():
        if subset not in ("all", "active"):
            continue
        months = sorted({d[:7] for d, use in zip(dates, slices[split, "all"]) if use})
        mapping = {month: i for i, month in enumerate(months)}
        month_ids = np.array([mapping[d[:7]] for d, use in zip(dates, mask) if use])
        counts = np.bincount(month_ids, minlength=len(months))
        rng = np.random.default_rng(20261121)
        draws = rng.integers(len(months), size=(2000, len(months)))
        sampled_counts = counts[draws].sum(1)
        keep = sampled_counts > 0
        for candidate, reference in pairs:
            errors = [predictions[key][mask] - target[mask] for key in (candidate, reference)]
            for metric, loss, aggregate in (("MAE_j", np.abs, lambda a: a), ("RMSE_j", np.square, np.sqrt)):
                totals = [np.bincount(month_ids, weights=loss(err), minlength=len(months)) for err in errors]
                pair = [aggregate(t[draws[keep]].sum(1) / sampled_counts[keep]) for t in totals]
                low, median, high = np.quantile(pair[0] - pair[1], [0.025, 0.5, 0.975])
                rows.append({"split": split, "subset": subset, "energy_rule": candidate[1], "reference": reference[1], "metric": metric,
                             "q025": low, "median": median, "q975": high, "resamples": int(keep.sum())})
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = source_hashes()
    write_json("protocol.json", {"target": "daily summed in-domain C+D catalog energy in joules", "source_hashes": hashes,
                                 "count": "frozen HM seeds 42/43/44, primary arithmetic mean of their daily mu",
                                 "candidate_rules": METHODS, "prior_pseudoevents": PRIOR_EVENTS,
                                 "mark_history": "full days before target; no current-day marks",
                                 "selection": "smallest validation all-day RMSE, ties in fixed candidate order",
                                 "additional_reference": "direct mean daily catalog C+D energy over D-9 through D-1, including zero days; added after original conversion comparison, excluded from its selection",
                                 "tail_sensitivity": "omit largest-single-event days (three distinct days), or omit all D days; paired scoring only",
                                 "bootstrap": "2000 paired calendar-month draws including empty months",
                                 "fixed_data_scope": "existing Dongtan 6306 catalog; chronological historical evaluation"})
    start, event_days, indexes, all_splits, hm = load_inputs()
    marks, training = energy_per_event(event_days, indexes, all_splits)
    closed = indexes[all_splits != "train"]
    splits = all_splits[all_splits != "train"]
    groups = [event_days[i] for i in closed]
    dates = [(start + timedelta(days=int(i))).isoformat() for i in closed]
    total_energy = np.array([sum(e["energy_j"] for e in g) for g in groups])
    true_counts = np.array([len(g) for g in groups])
    rates = {f"HM_{s}": np.array([hm[i][s][0] for i in closed]) for s in SEEDS}
    rates["HM_mean"] = np.mean(list(rates.values()), axis=0)
    predictions = {(source, arm): rate * mean for source, rate in rates.items() for arm, mean in marks.items()}
    # Actual counts are used only as a diagnostic for the energy conversion.
    predictions.update({("observed_count_diagnostic", arm): true_counts * mean for arm, mean in marks.items()})
    cumulative = np.cumsum([0.] + [sum(e["energy_j"] for e in g) for g in event_days])
    predictions[RAW_REFERENCE] = (cumulative[closed] - cumulative[closed - 9]) / 9
    slices, tails = {}, []
    d_days = np.array([any(e["band"] == "D" for e in group) for group in groups])
    for split in ("validation", "evaluation"):
        mask = splits == split
        slices[split, "all"] = mask
        slices[split, "active"] = mask & (true_counts > 0)
        largest = sorted(np.flatnonzero(mask & (true_counts > 0)),
                         key=lambda i: (-max(e["energy_j"] for e in groups[i]), dates[i]))[:3]
        slices[split, "exclude_top3_event_days"] = mask & ~np.isin(np.arange(len(groups)), largest)
        slices[split, "exclude_D_days"] = mask & ~d_days
        es = sorted([e for g, use in zip(groups, mask) if use for e in g], key=lambda e: -e["energy_j"])
        d_marks = [e["energy_j"] for e in es if e["band"] == "D"]
        energy_sum = sum(e["energy_j"] for e in es)
        tails.append({"split": split, "events": len(es), "D_events": len(d_marks),
                      "observed_energy_j": energy_sum, "observed_mean_j_per_event": energy_sum / len(es),
                      "D_energy_share": sum(d_marks) / energy_sum,
                      "top3_event_energy_share": sum(e["energy_j"] for e in es[:3]) / energy_sum,
                      "excluded_top3_dates": " ".join(dates[i] for i in largest)})

    # Freeze the selection from validation predictions before any evaluation errors are summarized.
    mask = slices["validation", "all"]
    val_scores = {arm: float(np.sqrt(np.mean((predictions["HM_mean", arm][mask] - total_energy[mask])**2))) for arm in METHODS}
    winner = min(METHODS, key=val_scores.__getitem__)
    write_json("selection.json", {"selected_rule": winner, "validation_RMSE_j": val_scores, "training_mark_statistics": training,
                                  "evaluation_used_for_selection": False})
    metrics = summarize(groups, total_energy, predictions, slices)
    intervals = bootstrap(dates, total_energy, predictions, slices, winner)
    write_rows("metrics.csv", metrics)
    write_rows("monthly_bootstrap.csv", intervals)
    write_rows("energy_concentration.csv", tails)
    write_rows("cohort_events.csv", [{"split": split, **e} for i, split in zip(indexes, all_splits) for e in event_days[i]])
    write_rows("daily_predictions.csv", [{"date": d, "split": splits[i], "truth_count": int(true_counts[i]),
                                           "truth_j": total_energy[i], "count_source": source, "energy_rule": arm,
                                           "rate": rates[source][i] if source in rates else (true_counts[i] if source == "observed_count_diagnostic" else ""),
                                           "estimated_j_per_event": marks[arm][i] if arm in marks else "", "predicted_j": forecast[i]}
                                          for (source, arm), forecast in predictions.items() for i, d in enumerate(dates)])
    assert source_hashes() == hashes
    lines = ["# 次日 C+D 累积能量试验", "",
             f"固定换算系数取训练期 {training['training_events']} 个 C+D 事件的单次平均能量 {training['mean_j']:.2f} J。",
             "各候选共享同一组已保存的 HM 次数预测。因果候选用此前 9 或 60 日的能量均值，或此前 60 日的 D 占比，并使用训练期统计作收缩。",
             f"按验证期全日 RMSE 选择的规则为 `{winner}`。", "",
             "| 规则 | 验证 MAE / RMSE（kJ/日） | 评价 MAE / RMSE（kJ/日） | 评价活动日 MAE / RMSE（kJ/日） |",
             "|---|---:|---:|---:|"]
    for source, arm in [("HM_mean", method) for method in METHODS] + [RAW_REFERENCE]:
        rows = [next(r for r in metrics if (r["split"], r["subset"], r["count_source"], r["energy_rule"]) ==
                     (split, group, source, arm)) for split, group in (("validation", "all"), ("evaluation", "all"), ("evaluation", "active"))]
        lines.append("| " + " | ".join([arm] + [f"{r['MAE_j']/1000:.3f} / {r['RMSE_j']/1000:.3f}" for r in rows]) + " |")
    evaluation_tail = next(r for r in tails if r["split"] == "evaluation")
    average_kj = evaluation_tail["observed_mean_j_per_event"] / 1000
    d_share = evaluation_tail["D_energy_share"] * 100
    lines.extend(["", "`raw_9d_daily_mean` 是额外加入的原始历史参照，直接取前九日每日 C+D 累能的均值。候选规则仍按原验证结果冻结。",
                  f"评价期实际单次平均能量为 {average_kj:.2f} kJ，{evaluation_tail['D_events']} 个 D 事件占总能量 {d_share:.2f}%。",
                  "固定训练均值与评价期实际均值的差异可解释一部分换算误差。",
                  "已知真实次数的行用于诊断能量换算本身。最大事件日剔除和月块区间另见表格。",
                  "日总量试验已完成，空间位置相关的单次能量预测属于下一层问题。", ""])
    (OUT / "阶段小结.md").write_text("\n".join(lines), encoding="utf8")
    write_json("completion.json", {"status": "completed", "validation_days": 365, "evaluation_days": 383,
                                    "canonical_event_keys_matched": 175, "training_runs": 0, "neural_forwards": 0,
                                    "selected_rule": winner, "source_hashes_unchanged": True})
    print(f"Daily energy pilot completed: selected {winner}; 365 validation days, 383 evaluation days.")


if __name__ == "__main__":
    main()
