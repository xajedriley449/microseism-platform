"""Audit frozen 6306 count/location comparisons under fixed retrospective exclusions."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from datetime import date, timedelta
import hashlib
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/new6_frequency_robustness_review_v1"
SPATIAL = ROOT / "results/new6_t_gap_ablation_v1"
ALIGNED = ROOT / "results/new6_spatial_aligned_final_v1"
COUNT = ROOT / "results/new6_count_field_reporting_correction_v1"
CATALOG = ROOT / "data/source/events_local.csv"
SOURCES = (
    CATALOG,
    ALIGNED / "canonical_event_keys.csv",
    ALIGNED / "spatial_daily_metrics.csv",
    ALIGNED / "T_vs_AB_CD.csv",
    SPATIAL / "event_metrics.csv",
    SPATIAL / "paired_metrics.csv",
    SPATIAL / "evaluation_protocol.json",
    COUNT / "daily_paired_errors.csv",
    COUNT / "count_summary.csv",
)
PERIODS = {"validation": ("2022-01-01", "2022-12-31", 36, 29),
           "evaluation": ("2023-01-01", "2024-01-18", 139, 107)}
VIEWS = ("XYZ", "XY", "XZ", "YZ")
SEEDS = ("42", "43", "44")
ABLATIONS = ("T_no_mining", "T_no_strat", "D_xy_xz", "D_xy_yz", "D_xz_yz")
COUNT_CONTRASTS = ("HM-H", "H-history9", "HM-history9")
SPACE_KEYS = ("density_nll", "hit_5", "hit_10", "distance_5_m", "distance_10_m")
SPACE_METRICS = ("density_nll", "coverage_5", "coverage_10", "distance_5_m", "distance_10_m")
COUNT_METRICS = ("nll", "mae", "mse", "brier")
RAW_BASELINES = {"T": (1.0, 0.0, 0.0), "AB": (0.0, 1.0, 0.0), "CD": (0.0, 0.0, 1.0)}


@dataclass(frozen=True)
class Event:
    date: str
    band: int
    energy_j: float


@dataclass(frozen=True)
class Unit:
    date: str
    n: int
    totals: tuple[float, ...]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row["source_row"], row["event_id"]


def index(rows, by, value):
    records = {}
    for row in rows:
        identity = by(row)
        if identity in records:
            raise ValueError(f"Duplicate record: {identity}")
        records[identity] = value(row)
    return records


def close(actual, reference):
    if not math.isclose(actual, reference, rel_tol=1e-10, abs_tol=1e-10):
        raise ValueError(f"Could not reproduce source aggregate: {actual} versus {reference}")


def calendar(split):
    first, last, _, _ = PERIODS[split]
    start, end = date.fromisoformat(first), date.fromisoformat(last)
    return [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]


def load_events():
    rows = read_csv(ALIGNED / "canonical_event_keys.csv")
    catalog = index(read_csv(CATALOG), key, lambda r: r)
    result = {split: {} for split in PERIODS}
    for row in rows:
        event_key = key(row)
        source = catalog[event_key]
        timestamp, band, energy = source["timestamp"], int(source["energy_band"]), float(source["energy_j"])
        split, day = row["split"], row["date"]
        if event_key in result[split] or day != timestamp[:10] or band != int(row["energy_band"]) or band not in (2, 3):
            raise ValueError(f"Invalid canonical C+D identity: {event_key}")
        result[split][event_key] = Event(day, band, energy)
    for split, events in result.items():
        days = {event.date for event in events.values()}
        _, _, event_count, active_count = PERIODS[split]
        if len(events) != event_count or len(days) != active_count or days.difference(calendar(split)):
            raise ValueError(f"Invalid frozen split denominator: {split}")
    return result


def load_location_scores(events_by_split):
    rows = read_csv(SPATIAL / "event_metrics.csv")
    for row in rows:
        event = events_by_split[row["split"]][key(row)]
        if (event.date, event.band) != (row["date"], int(row["energy_band"])):
            raise ValueError(f"Mismatched location-event metadata: {key(row)}")
    scores = index(rows, lambda r: (r["split"], r["view"], r["arm"], r["seed"], key(r)),
                   lambda r: tuple(float(r[k]) for k in SPACE_KEYS))
    expected = sum(map(len, events_by_split.values())) * len(VIEWS) * (1 + len(ABLATIONS)) * len(SEEDS)
    if len(scores) != expected:
        raise ValueError("Unexpected number of location-score records")
    return scores


def load_count_scores():
    rows = read_csv(COUNT / "daily_paired_errors.csv")
    columns = ("delta_nll", "delta_ae", "delta_se", "delta_brier")
    return index(rows, lambda r: (r["split"], r["contrast"], r["date"], r["seed"]),
                 lambda r: (int(r["n_cd"]), r["group"], tuple(float(r[k]) for k in columns)))


def load_raw_scores():
    rows = read_csv(ALIGNED / "spatial_daily_metrics.csv")
    weights = {value: label for label, value in RAW_BASELINES.items()}
    pure = []
    for row in rows:
        mixture = tuple(float(row[k]) for k in ("wT", "wAB", "wCD"))
        if mixture in weights:
            pure.append({**row, "label": weights[mixture]})
    return index(pure, lambda r: (r["split"], r["view"], r["date"], r["label"], float(r["budget"])),
                 lambda r: (int(r["events"]), float(r["nll_sum"]), int(r["hits"]), float(r["distance_sum_m"])))


def mean_columns(values):
    return tuple(math.fsum(column) / len(column) for column in zip(*values))


def difference(left, right):
    return tuple(a - b for a, b in zip(left, right))


def spatial_units(scores, events, split, view, arm):
    result = {}
    for event_key, event in events.items():
        deltas = [difference(scores[split, view, "T", seed, event_key], scores[split, view, arm, seed, event_key])
                  for seed in SEEDS]
        result[event_key] = Unit(event.date, 1, mean_columns(deltas))
    return result


def count_units(scores, split, contrast, daily_truth):
    result = {}
    for day in calendar(split):
        rows = [scores[split, contrast, day, seed] for seed in SEEDS]
        n = daily_truth[day]
        group = "active" if n else "zero"
        if any((count, label) != (n, group) for count, label, _ in rows):
            raise ValueError(f"Daily count truth disagrees with canonical event keys on {day}")
        result[day] = Unit(day, 1, mean_columns([row[2] for row in rows]))
    return result


def raw_units(scores, split, view, baseline, daily_truth):
    result = []
    for day, count in sorted(daily_truth.items()):
        by_budget = []
        for budget in (0.05, 0.1):
            n_left, *left = scores[split, view, day, "T", budget]
            n_right, *right = scores[split, view, day, baseline, budget]
            if n_left != count or n_right != count:
                raise ValueError(f"Raw-reference event denominator differs on {day}")
            by_budget.append(difference(left, right))
        five, ten = by_budget
        close(five[0], ten[0])
        result.append(Unit(day, count, (five[0], five[1], ten[1], five[2], ten[2])))
    return result


def summarize(units, width):
    n = sum(r.n for r in units)
    total = tuple(math.fsum(r.totals[column] for r in units) for column in range(width))
    return n, total


def collect(label, metrics, groups, split_months, monthly, sensitivity, ranges):
    units = groups["all"]
    width = len(metrics)
    n, full = summarize(units, width)
    per_month = defaultdict(list)
    for row in units:
        per_month[row.date[:7]].append(row)
    months = {month: summarize(per_month[month], width) for month in split_months}
    stats_by_metric = {}
    for column, metric in enumerate(metrics):
        identity = {**label, "metric": metric}
        overall = full[column] / n
        omissions = []
        improving = 0
        higher_is_better = metric.startswith("coverage_")
        for month, (month_n, sums) in months.items():
            delta = sums[column]
            leave_out = (full[column] - delta) / (n - month_n) if month_n < n else None
            if month_n:
                improving += int(delta > 0 if higher_is_better else delta < 0)
                if leave_out is not None:
                    omissions.append((leave_out, month))
            monthly.append({**identity, "month": month, "units": month_n, "period_units": n,
                            "within_month_mean": delta / month_n if month_n else None,
                            "contribution_to_period_mean": delta / n, "leave_one_month_out_mean": leave_out})
        low, high = min(omissions), max(omissions)
        supported = sum(count > 0 for count, _ in months.values())
        stats = {**identity, "units": n, "mean_delta": overall, "months_with_support": supported,
                 "months_favoring_left": improving, "leave_one_month_out_min": low[0], "min_omitted_month": low[1],
                 "leave_one_month_out_max": high[0], "max_omitted_month": high[1]}
        ranges.append(stats)
        stats_by_metric[metric] = stats
    for name, rows in groups.items():
        count, total = summarize(rows, width)
        for metric, value in zip(metrics, total):
            sensitivity.append({**label, "metric": metric, "subset": name, "units": count, "period_units": n,
                                "mean_delta": value / count if count else None, "contribution_to_period_mean": value / n})
    return {metric: row["mean_delta"] for metric, row in stats_by_metric.items()}


def write_summary(ranges, sensitivity):
    lookup = {(r["family"], r["contrast"], r["view"], r["metric"]): r for r in ranges if r["split"] == "evaluation"}
    by_slice = {(r["family"], r["contrast"], r["view"], r["metric"], r["subset"]): r
                for r in sensitivity if r["split"] == "evaluation"}
    lines = ["# 冻结频次计数场的稳定性复核", "",
             "使用东滩 6306 已存预测。位置部分以 139 个 C+D 事件为分母，日次数部分以 383 个自然日为分母。"
             "模型先在同种子配对，然后平均三个种子的差值。原始热点对照采用已存三种子 T 集成。", "",
             "## XYZ 密度评分", "",
             "| 对照 | 全期 NLL 差 | 逐一删月范围 | 改善月份 | C 级差 | D 级差 | 删除最高能量三事件后 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    names = {"T_no_mining": "T−采动置零", "T_no_strat": "T−层序置零", "D_xy_xz": "T−XY+XZ",
             "D_xy_yz": "T−XY+YZ", "D_xz_yz": "T−XZ+YZ"}
    for arm, name in names.items():
        identity = ("spatial_ablation", f"T-{arm}", "XYZ", "density_nll")
        r = lookup[identity]
        c, d, trimmed = (by_slice[(*identity, group)]["mean_delta"] for group in ("C", "D", "exclude_highest_3_events"))
        lines.append(f"| {name} | {r['mean_delta']:+.4f} | [{r['leave_one_month_out_min']:+.4f}, "
                     f"{r['leave_one_month_out_max']:+.4f}] | {r['months_favoring_left']}/{r['months_with_support']} "
                     f"| {c:+.4f} | {d:+.4f} | {trimmed:+.4f} |")
    lines += ["", "## XYZ 固定体积覆盖", "",
              "| 对照 | 5% 覆盖差 | 5% 逐一删月范围 | 10% 覆盖差 | 10% 逐一删月范围 |",
              "|---|---:|---:|---:|---:|"]
    comparison_rows = [("spatial_ablation", f"T-{arm}", name) for arm, name in names.items()]
    comparison_rows += [("raw_history", f"T_ensemble-{label}_raw", f"T 集成−{label} 原始热点") for label in ("AB", "CD")]
    for family, contrast, name in comparison_rows:
        cells = [name]
        for budget in (5, 10):
            r = lookup[family, contrast, "XYZ", f"coverage_{budget}"]
            cells.extend((f"{100 * r['mean_delta']:+.2f}",
                          f"[{100 * r['leave_one_month_out_min']:+.2f}, {100 * r['leave_one_month_out_max']:+.2f}]"))
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "覆盖表单位为百分点。平均距离见 `leave_one_month_out.csv`。"]
    lines += ["", "## 日次数评分", "",
              "| 对照 | 全日 NLL 差 | 逐一删月范围 | 改善月份 | 零日均差 | 活动日均差 | 活动日 MAE 差 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for contrast in COUNT_CONTRASTS:
        identity = ("daily_count", contrast, "all", "nll")
        r = lookup[identity]
        zero, active = (by_slice[(*identity, group)]["mean_delta"] for group in ("zero", "active"))
        ae = by_slice["daily_count", contrast, "all", "mae", "active"]["mean_delta"]
        lines.append(f"| {contrast} | {r['mean_delta']:+.4f} | [{r['leave_one_month_out_min']:+.4f}, "
                     f"{r['leave_one_month_out_max']:+.4f}] | {r['months_favoring_left']}/{r['months_with_support']} "
                     f"| {zero:+.4f} | {active:+.4f} | {ae:+.4f} |")
    lines += ["", "月贡献使用全期分母。删月范围为逐次分别删除一个有观测支持的自然月后重新计算，"
              "极端事件删点使用目录中的实测能量。两种结果均为对现有样本的描述性敏感性分析。", "",
              "完整的四视图、逐月贡献、按事件数分组及验证期资料见 CSV。", ""]
    (OUT / "阶段小结.md").write_text("\n".join(lines), encoding="utf8")


def main():
    before = {path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCES}
    spatial_protocol = json.loads((SPATIAL / "evaluation_protocol.json").read_text(encoding="utf8"))
    if before[CATALOG.relative_to(ROOT).as_posix()] != spatial_protocol["event_catalog_sha256"]:
        raise ValueError("Event catalog does not match the saved T comparison")
    canonical_path = (ALIGNED / "canonical_event_keys.csv").relative_to(ROOT).as_posix()
    if before[canonical_path] != spatial_protocol["canonical_keys_sha256"]:
        raise ValueError("Canonical event keys do not match the saved T comparison")

    events_by_split = load_events()
    spatial = load_location_scores(events_by_split)
    counts = load_count_scores()
    raw = load_raw_scores()
    spatial_reference = index(read_csv(SPATIAL / "paired_metrics.csv"),
                              lambda r: tuple(r[k] for k in ("split", "contrast", "view", "subset", "seed")), lambda r: r)
    count_reference = index(read_csv(COUNT / "count_summary.csv"),
                            lambda r: (r["split"], r["method"], r["seed"]), lambda r: r)
    raw_reference = index(read_csv(ALIGNED / "T_vs_AB_CD.csv"),
                          lambda r: (r["view"], r["baseline"], float(r["budget"])), lambda r: r)
    monthly, sensitivity, ranges, exclusions = [], [], [], {}
    for split, events in events_by_split.items():
        truth = Counter(event.date for event in events.values())
        month_keys = list(dict.fromkeys(day[:7] for day in calendar(split)))
        biggest = sorted(events, key=lambda k: (-events[k].energy_j, k))[:3]
        d_days = {event.date for event in events.values() if event.band == 3}
        exclusions[split] = [{"source_row": k[0], "event_id": k[1], "date": events[k].date,
                              "energy_j": events[k].energy_j} for k in biggest]

        for view, arm in itertools.product(VIEWS, ABLATIONS):
            units = spatial_units(spatial, events, split, view, arm)
            groups = {"all": list(units.values()),
                      "C": [u for k, u in units.items() if events[k].band == 2],
                      "D": [u for k, u in units.items() if events[k].band == 3],
                      "exclude_highest_1_event": [u for k, u in units.items() if k != biggest[0]],
                      "exclude_highest_3_events": [u for k, u in units.items() if k not in biggest]}
            label = {"split": split, "family": "spatial_ablation", "contrast": f"T-{arm}", "view": view, "unit": "event"}
            result = collect(label, SPACE_METRICS, groups, month_keys, monthly, sensitivity, ranges)
            reference = spatial_reference[split, f"T-{arm}", view, "CD", "mean"]
            for metric, source in zip(SPACE_METRICS, SPACE_KEYS):
                close(result[metric], float(reference[source]))

        for view, baseline in itertools.product(VIEWS, ("AB", "CD")):
            units = raw_units(raw, split, view, baseline, truth)
            groups = {"all": units, "exclude_D_episode_days": [u for u in units if u.date not in d_days]}
            label = {"split": split, "family": "raw_history", "contrast": f"T_ensemble-{baseline}_raw", "view": view, "unit": "event"}
            result = collect(label, SPACE_METRICS, groups, month_keys, monthly, sensitivity, ranges)
            if split == "evaluation":
                for budget, suffix in ((0.05, 5), (0.1, 10)):
                    reference = raw_reference[view, baseline, budget]
                    for target, source in (("density_nll", "nll"), (f"coverage_{suffix}", "coverage"),
                                           (f"distance_{suffix}_m", "distance_m")):
                        close(result[target], float(reference[f"T_minus_baseline_{source}"]))

        high_days = {events[k].date for k in biggest}
        for contrast in COUNT_CONTRASTS:
            units = count_units(counts, split, contrast, truth)
            groups = {"all": list(units.values()), "zero": [u for day, u in units.items() if not truth[day]],
                      "active": [u for day, u in units.items() if truth[day]],
                      "single_event": [u for day, u in units.items() if truth[day] == 1],
                      "multiple_events": [u for day, u in units.items() if truth[day] > 1],
                      "active_exclude_D_episode_days": [u for day, u in units.items() if truth[day] and day not in d_days],
                      "exclude_highest_3_event_days": [u for day, u in units.items() if day not in high_days]}
            label = {"split": split, "family": "daily_count", "contrast": contrast, "view": "all", "unit": "day"}
            result = collect(label, COUNT_METRICS, groups, month_keys, monthly, sensitivity, ranges)
            left, right = contrast.split("-")
            lscore = count_reference[split, left, "mean"]
            rscore = count_reference[split, right, "NA" if right == "history9" else "mean"]
            for metric in COUNT_METRICS:
                close(result[metric], float(lscore[metric]) - float(rscore[metric]))

    if before != {path.relative_to(ROOT).as_posix(): sha256(path) for path in SOURCES}:
        raise ValueError("A source changed during the audit")
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "monthly_contributions.csv", monthly)
    write_csv(OUT / "leave_one_month_out.csv", ranges)
    write_csv(OUT / "sensitivity_by_subset.csv", sensitivity)
    write_summary(ranges, sensitivity)
    protocol = {"status": "passed", "source_hashes_unchanged": True, "source_sha256": before,
                "evaluation_units": {"C+D spatial events": 139, "calendar days": 383, "active days": 107},
                "raw_history": "frozen ensemble T compared with un-smoothed AB and CD history counts from aligned report",
                "pairing": "Within matched seed and event identity or date; average over three seeds before aggregation",
                "months": "calendar months in fixed splits; unsupported location months contribute zero and do not affect leave-one-month-out extrema",
                "top_energy_event_sensitivity": exclusions,
                "model_loads": 0, "training_runs": 0, "neural_forwards": 0, "hyperparameter_search": 0,
                "counts": {"monthly_records": len(monthly), "leave_one_month_out_records": len(ranges),
                           "sensitivity_records": len(sensitivity)}}
    (OUT / "completion.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(protocol["counts"], ensure_ascii=False))


if __name__ == "__main__":
    main()
