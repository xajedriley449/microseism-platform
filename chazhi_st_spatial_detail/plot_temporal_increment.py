"""Audit and render matched engineering-sequence and rolling-history forecasts."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_protocol import THRESHOLD_J
import plot_next_experiments as paired_plots
import report_plots as maps


ROOT = Path(__file__).resolve().parent / "next_experiments" / "temporal_increment"
ENGINEERING = ("engineering_base", "engineering_summary", "engineering_sequence")
HISTORY = ("engineering_shape", "history_low", "history_primary", "history_shape", "history_rate", "history_all")
HISTORY_MAP = HISTORY[:4]
MODEL_STYLE = {
    "engineering_base": ("当期工程条件", "#6f7f88", "s"),
    "engineering_summary": ("工程 14 日窗口汇总", "#2f798b", "^"),
    "engineering_sequence": ("工程 14 日有序序列", "#954352", "o"),
    "engineering_shape": ("仅工程形状", "#6f7f88", "s"),
    "history_all": ("工程＋可用历史事件", "#2f798b", "D"),
    "history_low": ("工程＋低能量事件历史", "#997138", "^"),
    "history_primary": ("工程＋目标事件历史", "#954352", "o"),
    "history_shape": ("工程＋两档历史位置", "#2f798b", "D"),
    "history_rate": ("工程＋历史次数", "#6e5486", "P"),
}
COHORT_LABELS = {
    "all_available": "完整评估日历", "full_E14": "14 日均有记录",
    "history_available": "历史可用日期", "full_H7": "7 日历史可用", "main": "配对历史可用日期",
    "all_eligible": "完整评估日历", "h7_full": "两档历史完整", "h7_partial": "历史部分可用", "h7_none": "历史缺失",
}
ENGINEERING_PAIRS = (
    ("序列 − 汇总", "engineering_sequence", "engineering_summary"),
    ("汇总 − 当期", "engineering_summary", "engineering_base"),
)
HISTORY_PAIRS = (
    ("两档位置历史 − 仅工程", "history_shape", "engineering_shape"),
    ("低能量历史 − 仅工程", "history_low", "engineering_shape"),
    ("目标事件历史 − 仅工程", "history_primary", "engineering_shape"),
)


def setup_labels():
    maps.LABELS.update({key: value[0] for key, value in MODEL_STYLE.items()})
    maps.MODEL_STYLES.update({key: value[1:] for key, value in MODEL_STYLE.items()})
    paired_plots.SCENARIO_NAMES.update(COHORT_LABELS)


def open_score_folds(input_dir, permitted):
    folds, rows = {}, []
    for face in maps.FACES:
        folder = input_dir / face
        summary_path = folder / "summary.csv"
        if not summary_path.exists():
            continue
        source = pd.read_csv(summary_path, dtype={"site": str})
        for cohort, table in source.groupby("cohort", sort=False):
            arms = tuple(arm for arm in permitted if arm in set(table.model))
            if len(arms) < 2:
                continue
            scoring = folder / cohort if (folder / cohort / "summary.csv").exists() else folder
            table = maps.merged_summary([scoring], THRESHOLD_J, arms, cohort)
            if table is None or set(table.site) != {face} or set(table.model) != set(arms):
                raise ValueError(f"Invalid matched scores for {face} and {cohort} in {folder}")
            if table.duplicated(["site", "cohort", "model"]).any():
                raise ValueError(f"Duplicate score rows for {face} and {cohort} in {folder}")
            folds[face, cohort] = scoring
            rows.append(table.drop(columns="delta_mass_nll"))
    if not rows:
        return None, {}
    return pd.concat(rows, ignore_index=True), folds


def pairing_interval(frame, cohort, metric, candidate, reference):
    if frame.empty:
        return np.nan, np.nan, np.nan, "missing"
    correct = frame.loc[frame.cohort.eq(cohort) & frame.metric.eq(metric)]
    direct = correct.loc[correct.comparison.eq(candidate) & correct.reference.eq(reference)]
    if not direct.empty:
        row = direct.iloc[0]
        return row.q025, row.q975, row.blocks, row.status
    reverse = correct.loc[correct.comparison.eq(reference) & correct.reference.eq(candidate)]
    if not reverse.empty:
        row = reverse.iloc[0]
        return -row.q975, -row.q025, row.blocks, row.status
    return np.nan, np.nan, np.nan, "missing"


def effects_table(scores, folders, comparisons):
    rows = []
    for (face, cohort), table in scores.groupby(["site", "cohort"], sort=False):
        score = table.set_index("model")
        path = folders[face, cohort] / "paired_14d.csv"
        intervals = pd.read_csv(path) if path.exists() else pd.DataFrame()
        for label, candidate, reference in comparisons:
            if {candidate, reference}.difference(score.index):
                continue
            a, b = score.loc[candidate], score.loc[reference]
            for metric, column, factor in (("mass_nll", "mass_nll", 1), ("hit_5", "capture_5_pct", 100)):
                qlo, qhi, blocks, status = pairing_interval(intervals, cohort, metric, candidate, reference)
                rows.append({"site": face, "threshold_j": a.threshold_j, "group": cohort, "comparison": label,
                             "candidate": candidate, "reference": reference, "metric": metric,
                             "days": a.test_days, "events": a.events, "candidate_value": a[column],
                             "reference_value": b[column], "delta": a[column] - b[column],
                             "q025": qlo * factor, "q975": qhi * factor, "blocks": blocks, "status": status})
    return pd.DataFrame(rows)


def model_cases(folder, face, allowed):
    prepared = {}
    for date, case in maps.case_inventory(folder.parent, face).items():
        if date != str(case["date"]) or float(case["threshold_j"]) != THRESHOLD_J[face]:
            raise ValueError(f"Case identity mismatches {face} {date} in {folder}")
        if "site" in case and str(case["site"]) != face:
            raise ValueError(f"Case site mismatches {face} {date} in {folder}")
        if all(f"{arm}_xy" in case for arm in allowed):
            prepared[date] = case
    return prepared


def draw_matched_cases(plate, arms, scores, directories, title, output, cohort):
    if not plate:
        return pd.DataFrame()
    values = scores.loc[scores.cohort.eq(cohort)]
    hits = paired_plots.hits_for(values)
    rows = maps.draw_plate(plate, arms, THRESHOLD_J, output, title, fold_hits=hits)
    maps.draw_plate(plate, arms, THRESHOLD_J, output.with_name(f"{output.name}_zoom"), title, local=True, fold_hits=hits)
    return maps.audit_illustrated_scores(pd.DataFrame(rows), directories, THRESHOLD_J, cohort)


def engineering_caption(case):
    n = int(case["history_days_known"])
    if not 0 <= n <= 14:
        raise ValueError("Engineering case needs an explicit known-day count between zero and 14")
    if "history_advance_m" in case:
        sequence = np.asarray(case["history_advance_m"], dtype=float)
        if sequence.shape != (14,) or np.isfinite(sequence).sum() != n:
            raise ValueError("Engineering case sequence and its availability flag disagree")
    return f"14 日工程记录 {n} 日可用"


def draw_engineering_results(input_dir, output, manifest, chronological=False):
    scores, folders = open_score_folds(input_dir, ENGINEERING)
    if scores is None:
        return False
    output.mkdir(parents=True, exist_ok=True)
    paired_plots.write_csv(scores, output / "scores.csv")
    deltas = effects_table(scores, folders, ENGINEERING_PAIRS)
    paired_plots.write_csv(deltas, output / "score_differences.csv")
    protocol = "严格前推" if chronological else "四面整面留出"
    paired_plots.draw_effects(deltas, output / "score_differences", f"{protocol}　·　工程序列与窗口汇总")
    cohort = "all_available"
    primary = []
    companion = []
    index = []
    for face in maps.FACES:
        folder = folders.get((face, cohort))
        if folder is None:
            continue
        cases = model_cases(input_dir / face, face, ENGINEERING)
        if not cases:
            continue
        key = f"{'strict_forward' if chronological else 'whole_face'}:{face}"
        dates = manifest["folds"][key]["display_engineering_dates"]
        if set(dates).difference(cases):
            raise ValueError(f"Frozen engineering illustration dates missing for {key}")
        main_date = dates[len(dates) // 2]
        primary.append((face, dict(cases[main_date], plot_label=engineering_caption(cases[main_date]))))
        index.append({"face": face, "date": main_date, "selection": "predeclared_calendar_midpoint"})
        if len(dates) > 1:
            other = next(value for value in dates if value != main_date)
            companion.append((face, dict(cases[other], plot_label=engineering_caption(cases[other]))))
            index.append({"face": face, "date": other, "selection": "predeclared_first_case"})
    score_paths = [path for (_, name), path in folders.items() if name == cohort]
    audits = [draw_matched_cases(plate, ENGINEERING, scores, score_paths, f"{protocol}　·　同日工程概率图",
                                output / name, cohort) for plate, name in ((primary, "reference_cases"), (companion, "early_cases"))]
    if primary:
        paired_plots.write_csv(pd.concat(audits, ignore_index=True), output / "illustrated_morphology.csv")
        paired_plots.write_csv(pd.DataFrame(index), output / "illustration_index.csv")
    return True


def validate_past_events(case):
    issue = np.datetime64(str(case["date"]), "D")
    for prefix in ("past_low", "past_primary"):
        dates = np.asarray(case[f"{prefix}_dates"], dtype="datetime64[D]")
        xy = np.asarray(case[f"{prefix}_xy"], dtype=float).reshape(-1, 2)
        if len(dates) != len(xy) or not np.isfinite(xy).all():
            raise ValueError(f"Misaligned historical input locations for {case['site']} {issue}")
        if np.isnat(dates).any() or np.any((dates < issue - 8) | (dates > issue - 2)):
            raise ValueError(f"Input event outside D−8…D−2 for {case['site']} {issue}")
    counts = np.asarray(case["history_counts"], dtype=float)
    if counts.shape != (7, 2) or bool(case["h7_full"]) != bool(np.isfinite(counts).all()):
        raise ValueError(f"History availability fields mismatch for {case['site']} {issue}")


def draw_history_results(input_dir, output, chronological=False):
    scores, folders = open_score_folds(input_dir, HISTORY)
    if scores is None:
        return False
    output.mkdir(parents=True, exist_ok=True)
    paired_plots.write_csv(scores, output / "scores.csv")
    deltas = effects_table(scores, folders, HISTORY_PAIRS)
    paired_plots.write_csv(deltas, output / "score_differences.csv")
    protocol = "严格前推" if chronological else "整面留出"
    full = deltas.loc[deltas.group.eq("h7_full")].copy()
    paired_plots.draw_effects(full, output / "score_differences", f"{protocol}　·　滚动可用事件历史的位置增量")
    cohort = "h7_full"
    plate, case_keys = [], []
    for face in maps.FACES:
        folder = folders.get((face, cohort))
        if folder is None:
            continue
        rows = pd.read_csv(folder / "daily_scores.csv")
        target_days = sorted(rows.date.unique())
        midpoint = target_days[int(np.rint(.5 * (len(target_days) - 1)))]
        cases = model_cases(input_dir / face, face, HISTORY_MAP)
        if midpoint not in cases:
            raise ValueError(f"Missing H7-complete calendar median illustration for {face} in {input_dir}")
        case = cases[midpoint]
        validate_past_events(case)
        if not bool(case["h7_full"]):
            raise ValueError(f"Plotted full-H7 case {face} {midpoint} is incomplete")
        low, high = (int(value) for value in np.asarray(case["history_counts"]).sum(axis=0))
        label = f"输入历史：低能级 {low}、目标能级 {high} 条"
        plate.append((face, dict(case, plot_label=label, plot_past_events=True)))
        case_keys.append({"face": face, "date": midpoint, "selection": "calendar_midpoint_in_h7_full"})
    folder_list = [path for (_, name), path in folders.items() if name == cohort]
    audit = draw_matched_cases(plate, HISTORY_MAP, scores, folder_list,
                              f"{protocol}　·　滚动评估与 D−8 至 D−2 输入事件", output / "h7_cases", cohort)
    if not audit.empty:
        paired_plots.write_csv(audit, output / "illustrated_morphology.csv")
        paired_plots.write_csv(pd.DataFrame(case_keys), output / "illustration_index.csv")
    return True


def draw_availability(support, output):
    plt = maps.plot_setup()
    from matplotlib.lines import Line2D

    raw = support.pivot(index="site", columns="scope", values="days").reindex(maps.FACES)
    roles = (("E14", "14 日推进记录"), ("H7", "两档滚动事件历史"))
    colors = ("#377d8c", "#d1ad62", "#d4dce0")
    positions = np.arange(len(raw))
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.88), sharey=True, layout="constrained", facecolor="#f9fbfc")
    fig.suptitle("两类历史输入的可用性　·　四工作面原始评估日历", x=.045, ha="left", fontsize=15, weight="semibold")
    axes[0].set_yticks(positions, [f"{face}　{int(raw.loc[face, 'all']):,} 日" for face in raw.index])
    axes[0].set_ylim(len(positions) - .5, -.5)
    for axis, (key, title) in zip(axes, roles, strict=True):
        axis.set_title(title, loc="left", fontsize=11, weight="semibold")
        axis.set_facecolor("#f9fbfc")
        totals = raw["all"].to_numpy()
        left = np.zeros(len(raw))
        for kind, color in zip(("full", "partial", "none"), colors, strict=True):
            values = raw[f"{key}_{kind}"].to_numpy()
            shares = 100 * values / totals
            axis.barh(positions, shares, left=left, height=.48, color=color)
            if kind == "full":
                for i, (share, value) in enumerate(zip(shares, values, strict=True)):
                    if share > 15:
                        axis.text(share / 2, i, f"{value:,} 日", ha="center", va="center", color="white", fontsize=8.4)
                    elif value == 0:
                        axis.text(50, i, "0 日完整", ha="center", va="center", color="#53636e", fontsize=8.4)
            left += shares
        axis.set(xlim=(0, 100), xlabel="占该面全部评估日（%）")
        axis.grid(axis="x", color="#dbe6eb", linewidth=.75)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelsize=8)
        for spine in axis.spines.values():
            spine.set_visible(False)
    legend = [Line2D([0], [0], color=c, linestyle="none", marker="s", markersize=7, label=label)
              for c, label in zip(colors, ("完整", "部分", "缺失"), strict=True)]
    note = "事件历史可用性依各面目录与日报核对口径确定；6306 和赵楼仍包含目录记录代理。"
    fig.legend(handles=legend, loc="outside lower center", ncol=3, frameon=False, title=note, title_fontsize=7.5,
               fontsize=8.2)
    for extension in (".png", ".pdf"):
        fig.savefig(output.with_suffix(extension), dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--only", choices=("engineering", "history", "availability"))
    args = parser.parse_args()
    root = args.root
    visual = root / "visuals"
    setup_labels()
    if args.only in (None, "engineering"):
        manifest = json.loads((root / "design" / "protocol.json").read_text(encoding="utf-8"))
        for name in ("engineering", "engineering_forward"):
            draw_engineering_results(root / name, visual / name, manifest, chronological=name.endswith("_forward"))
    if args.only in (None, "history"):
        for name in ("whole_face", "strict_forward"):
            draw_history_results(root / "history" / name, visual / f"history_{name}", chronological=name == "strict_forward")
    if args.only in (None, "availability"):
        visual.mkdir(parents=True, exist_ok=True)
        support = pd.read_csv(root / "design" / "site_availability.csv", dtype={"site": str})
        draw_availability(support, visual / "input_availability")


if __name__ == "__main__":
    main()
