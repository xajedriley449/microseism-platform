"""Render paired holdout results from multiscale and scenario experiments."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_protocol import THRESHOLD_J
import report_plots as maps


ROOT = Path(__file__).resolve().parent / "next_experiments"
MULTISCALE = ("gaussian", "single_scale", "multi_scale")
COMBINATION = ("seen_additive", "seen_interaction", "withheld_additive", "withheld_interaction")
NATURAL_UNSEEN = ("unseen_additive", "unseen_interaction")
MODELS = {
    "single_scale": ("单尺度 U-Net", "#1a7b93", "D"),
    "multi_scale": ("多尺度损失 U-Net", "#a04659", "o"),
    "seen_additive": ("见过组合 · 相加", "#617c8d", "s"),
    "seen_interaction": ("见过组合 · 交互", "#235879", "D"),
    "withheld_additive": ("留出组合 · 相加", "#c67740", "^"),
    "withheld_interaction": ("留出组合 · 交互", "#953f4a", "o"),
    "unseen_additive": ("自然未见 · 相加", "#b36f34", "^"),
    "unseen_interaction": ("自然未见 · 交互", "#8c354f", "o"),
}
SCENARIO_NAMES = {
    "near_slow": "近断层 · 较慢", "near_rapid": "近断层 · 较快",
    "far_slow": "远断层 · 较慢", "far_rapid": "远断层 · 较快",
    "early_slow": "早期推进 · 较慢", "early_rapid": "早期推进 · 较快",
    "late_slow": "后期推进 · 较慢", "late_rapid": "后期推进 · 较快",
}
PROTOCOL_NAMES = {
    "whole_face": "整面留出 · 源面与目标距离范围分离",
    "forward_7304": "7304 同面前推 · 断层距离 × 推进速度",
    "forward_7304_70pct": "7304 较早截点检查 · 断层距离 × 推进速度",
    "earlier_source_faces": "6306、1208 → 7304 · 推进阶段 × 推进速度",
}
COMBINATION_CONTRASTS = (
    ("见过组合：交互 − 相加", "seen_interaction", "seen_additive"),
    ("留出组合：交互 − 相加", "withheld_interaction", "withheld_additive"),
    ("自然未见：交互 − 相加", "unseen_interaction", "unseen_additive"),
)
REMOVAL_CONTRASTS = (
    ("相加模型：留出 − 见过", "withheld_additive", "seen_additive"),
    ("交互模型：留出 − 见过", "withheld_interaction", "seen_interaction"),
)
PRIMARY_SCENARIOS = {"forward_7304": "far_rapid", "earlier_source_faces": "late_rapid"}


def install_labels():
    maps.LABELS.update({key: name for key, (name, _, _) in MODELS.items()})
    maps.MODEL_STYLES.update({key: (color, marker) for key, (_, color, marker) in MODELS.items()})


def cohort_in(folder):
    scores = pd.read_csv(folder / "summary.csv", dtype={"site": str})
    cohorts = scores.cohort.unique()
    if len(cohorts) != 1:
        raise ValueError(f"Expected one scoring cohort in {folder}: {cohorts}")
    return cohorts[0]


def confidence_row(path, metric, candidate, reference):
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype={"site": str})
    pair = frame.loc[frame.metric.eq(metric) & frame.comparison.eq(candidate) & frame.reference.eq(reference)]
    if not pair.empty:
        return pair.iloc[0][["q025", "q975", "blocks", "status"]].to_dict()
    inverse = frame.loc[frame.metric.eq(metric) & frame.comparison.eq(reference) & frame.reference.eq(candidate)]
    if not inverse.empty:
        row = inverse.iloc[0]
        return {"q025": -row.q975, "q975": -row.q025, "blocks": row.blocks, "status": row.status}
    return {}


def score_differences(summary, folder, comparisons, group):
    result = []
    by_model = summary.set_index("model")
    for label, candidate, reference in comparisons:
        a, b = by_model.loc[candidate], by_model.loc[reference]
        for metric, units in (("mass_nll", 1), ("hit_5", 100 / a.events if a.events else np.nan)):
            uncertainty = confidence_row(folder / "paired_14d.csv", metric, candidate, reference)
            approximate = ((b.mass_nll, a.mass_nll) if metric == "mass_nll"
                           else (b.hit_5 * units, a.hit_5 * units))
            interval_factor = 100 if metric == "hit_5" else 1
            result.append({"site": a.site, "threshold_j": a.threshold_j, "days": a.test_days, "events": a.events,
                           "group": group, "comparison": label, "reference": reference, "candidate": candidate,
                           "metric": metric, "reference_value": approximate[0], "candidate_value": approximate[1],
                           "delta": approximate[1] - approximate[0],
                           "q025": uncertainty.get("q025", np.nan) * interval_factor,
                           "q975": uncertainty.get("q975", np.nan) * interval_factor,
                           "blocks": uncertainty.get("blocks", np.nan), "interval_status": uncertainty.get("status", "missing")})
    return pd.DataFrame(result)


def draw_effects(effects, output, title):
    plt = maps.plot_setup()
    from matplotlib.lines import Line2D

    pairs = effects[["site", "group", "threshold_j", "events"]].drop_duplicates().reset_index(drop=True)
    row_index = {(row.site, row.group): pos for pos, row in pairs.iterrows()}
    groups = list(dict.fromkeys(effects.comparison))
    offsets = [0.] if len(groups) == 1 else np.linspace(-.18, .18, len(groups))
    banks = dict(zip(groups, zip(offsets, ("#235879", "#953f4a", "#947330", "#4a7867"), ("o", "D", "s", "^"))))
    height = max(3.15, 1.78 + .52 * len(row_index))
    figure, axes = plt.subplots(1, 2, figsize=(11.8, height), sharey=True, layout="constrained", facecolor="#f9fbfc")
    figure.suptitle(title, x=.035, ha="left", fontsize=15, weight="semibold")
    ticks = [f"{row.site}  ≥{row.threshold_j / 1000:g} kJ  {SCENARIO_NAMES.get(row.group, '')}  {int(row.events):,} 条"
             for row in pairs.itertuples()]
    axes[0].set_yticks(np.arange(len(ticks)), ticks)
    axes[0].set_ylim(len(ticks) - .5, -.5)
    for axis, metric, label in zip(axes, ("mass_nll", "hit_5"), ("每震位置 NLL 差（越小越好）", "5% 面积命中率差（百分点，越大越好）")):
        axis.set_facecolor("#f9fbfc")
        axis.set_title(label, loc="left", fontsize=10.5, weight="semibold")
        axis.axvline(0, color="#8b9ba6", linewidth=.9)
        axis.grid(axis="x", color="#dde7eb", linewidth=.8)
        axis.set_axisbelow(True)
        axis.tick_params(length=0, labelsize=8.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for row in effects.loc[effects.metric.eq(metric)].itertuples():
            offset, color, marker = banks[row.comparison]
            y = row_index[row.site, row.group] + offset
            if np.isfinite(row.q025) and np.isfinite(row.q975):
                axis.hlines(y, row.q025, row.q975, linewidth=1.25, color=color, alpha=.82)
            axis.scatter(row.delta, y, marker=marker, color=color, edgecolors="white", linewidths=.5, s=42, zorder=3)
    handles = [Line2D([0], [0], linestyle="none", marker=marker, color=color, label=label, markersize=5.5)
               for label, (_, color, marker) in banks.items()]
    note = "有横线时表示按 14 日块配对重抽样得到的 95% 区间。"
    figure.legend(handles=handles, loc="outside lower center", frameon=False, ncol=len(handles), fontsize=8.5,
                  title=note, title_fontsize=7.5)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def hits_for(summary):
    return {(r.site, r.model): (int(r.hit_5), int(r.events)) for r in summary.itertuples()}


def write_csv(frame, output):
    frame.to_csv(output, index=False, encoding="utf-8-sig")


def calibration_and_coverage(folders, output):
    plt = maps.plot_setup()
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(4, 2, figsize=(10.8, 10.2), sharex="col", sharey=True,
                                layout="constrained", facecolor="#f9fbfc")
    figure.suptitle("概率区间覆盖与报警面积　·　工作面固定能量阈值", x=.06, ha="left", fontsize=15,
                    weight="semibold")
    for folder, (cal_axis, area_axis) in zip(folders, axes, strict=True):
        cal = pd.read_csv(folder / "calibration.csv", dtype={"site": str})
        coverage = pd.read_csv(folder / "coverage_curve.csv", dtype={"site": str})
        face = folder.name
        if any(set(table.site) != {face} or set(table.threshold_j) != {THRESHOLD_J[face]}
               or set(table.model) != set(MULTISCALE) for table in (cal, coverage)):
            raise ValueError(f"Coverage rows have inconsistent face, model or threshold in {folder}")
        events = cal.events.iloc[0]
        cal_axis.set_ylabel(f"{face}  ≥{THRESHOLD_J[face] / 1000:g} kJ\n{events:,} 条  ·  实际覆盖（%）", fontsize=8.5)
        cal_axis.plot([42, 96], [42, 96], color="#8b9ba6", linestyle="--", linewidth=.8, zorder=1)
        area_axis.axvline(5, color="#8b9ba6", linestyle="--", linewidth=.8, zorder=1)
        for arm, offset in zip(MULTISCALE, (-.7, 0, .7), strict=True):
            color, marker = maps.MODEL_STYLES[arm]
            cells = cal.loc[cal.model.eq(arm)].sort_values("nominal_pct")
            plotted_x = cells.nominal_pct + offset
            cal_axis.vlines(plotted_x, cells.q025_pct, cells.q975_pct, color=color, linewidth=1.0, alpha=.72)
            cal_axis.plot(plotted_x, cells.observed_pct, marker=marker, markersize=3.9, linewidth=.85, color=color)
            curve = coverage.loc[coverage.model.eq(arm)].sort_values("area_pct")
            area_axis.plot(curve.area_pct, curve.capture_pct, marker=marker, markevery=2, markersize=3.3,
                           linewidth=1.1, color=color)
        for axis in (cal_axis, area_axis):
            axis.set_facecolor("#f9fbfc")
            axis.set_axisbelow(True)
            axis.grid(color="#dee8ed", linewidth=.7)
            axis.set_ylim(-3, 103)
            axis.set_yticks([0, 50, 100])
            axis.tick_params(length=0, labelsize=8)
            for spine in axis.spines.values():
                spine.set_visible(False)
    axes[0, 0].set_title("名义概率区间的实际覆盖率", loc="left", fontsize=11, weight="semibold")
    axes[0, 1].set_title("相同报警面积内的真实事件覆盖", loc="left", fontsize=11, weight="semibold")
    axes[-1, 0].set(xlim=(42, 96), xticks=[50, 80, 90], xlabel="名义概率区间（%）")
    axes[-1, 1].set(xlim=(0, 50), xticks=[0, 5, 10, 20, 30, 40, 50], xlabel="最高密度区占全域面积（%）")
    handles = [Line2D([0], [0], color=maps.MODEL_STYLES[arm][0], marker=maps.MODEL_STYLES[arm][1],
                      markersize=4.5, label=maps.LABELS[arm]) for arm in MULTISCALE]
    figure.legend(handles=handles, loc="outside lower center", ncol=len(MULTISCALE), frameon=False, fontsize=8.5,
                  title="左列竖线表示按 14 日块重抽样的 95% 区间。", title_fontsize=7.5)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def multiscale_report(input_dir, output):
    folders = [input_dir / face for face in maps.FACES]
    cohorts = {cohort_in(folder) for folder in folders}
    if len(cohorts) != 1:
        raise ValueError("Multiscale comparisons have different scoring cohorts across folds")
    cohort = cohorts.pop()
    summary = maps.merged_summary(folders, THRESHOLD_J, MULTISCALE, cohort)
    if missing := maps.checked_pairs(summary, MULTISCALE):
        raise ValueError(f"Missing matched multiscale scores: {sorted(missing)}")
    plates = maps.collect_cases([input_dir], MULTISCALE, THRESHOLD_J)
    if not all(len(plate) == len(maps.FACES) for plate in plates):
        raise ValueError("Need both registered dates for each multiscale fold")
    output.mkdir(parents=True, exist_ok=True)
    effects = pd.concat([
        score_differences(summary.loc[summary.site.eq(face)], input_dir / face,
                          [("多尺度 − 单尺度", "multi_scale", "single_scale")], "multiscale") for face in maps.FACES
    ], ignore_index=True)
    write_csv(summary, output / "scores.csv")
    write_csv(effects, output / "score_differences.csv")
    maps.draw_scores(summary, MULTISCALE, THRESHOLD_J, output / "scores")
    draw_effects(effects, output / "score_differences", "同一 U-Net 的多尺度损失检验")
    if all((folder / filename).exists() for folder in folders for filename in ("calibration.csv", "coverage_curve.csv")):
        calibration_and_coverage(folders, output / "calibration_and_coverage")
    cases = []
    for plate, name, title in zip(plates, ("registered_cases", "first_positive_cases"),
                                   ("预设日期的单尺度与多尺度概率场", "首个评分事件日期的单尺度与多尺度概率场")):
        geometries = maps.draw_plate(plate, MULTISCALE, THRESHOLD_J, output / name, title,
                                    fold_hits=hits_for(summary))
        cases.extend(geometries)
        maps.draw_plate(plate, MULTISCALE, THRESHOLD_J, output / f"{name}_zoom", title, local=True,
                        fold_hits=hits_for(summary))
    shape_audit = maps.audit_illustrated_scores(pd.DataFrame(cases), folders, THRESHOLD_J, cohort)
    write_csv(shape_audit, output / "illustrated_morphology.csv")
    shapes = maps.summarize_season_shapes([folder / "morphology_sample.csv" for folder in folders], MULTISCALE)
    if shapes is not None:
        shapes.insert(1, "threshold_j", shapes.site.map(THRESHOLD_J))
        write_csv(shapes, output / "sampled_morphology.csv")
        maps.draw_season_shapes(shapes, MULTISCALE, THRESHOLD_J, output / "sampled_morphology")
    print(f"{output}  ·  {len(summary)} protocol rows  ·  {len(shape_audit)} illustrated checks passed", flush=True)


def scenario_cases(folder, arms, face):
    cases = maps.case_inventory(folder.parent, folder.name)
    for date, case in cases.items():
        if "threshold_j" not in case or float(case["threshold_j"]) != THRESHOLD_J[face]:
            raise ValueError(f"Unexpected threshold in {folder} {date}")
        if "site" not in case or str(case["site"]) != face:
            raise ValueError(f"Unexpected site in {folder} {date}")
        if not all(f"{arm}_xy" in case for arm in arms):
            raise ValueError(f"Missing comparable surfaces in {folder} {date}")
    return cases


def plot_scenario_case(comparison, output, filename):
    face, scenario, protocol = (comparison[key] for key in ("face", "scenario", "protocol"))
    cases = comparison["cases"]
    if not cases:
        raise ValueError(f"No deterministic case archives in {comparison['folder']}")
    positive_dates = [date for date, case in cases.items() if len(case["observed_xy"])]
    date = min(positive_dates or cases)
    kind = "首个有评分事件日" if positive_dates else "预设首日"
    title = f"{PROTOCOL_NAMES[protocol].split(' · ')[0]}　·　{SCENARIO_NAMES[scenario]}　·　{kind}"
    case = cases[date]
    model_hits = hits_for(comparison["summary"])
    shapes = maps.draw_plate([(face, case)], comparison["arms"], THRESHOLD_J, output / filename,
                             title, fold_hits=model_hits)
    maps.draw_plate([(face, case)], comparison["arms"], THRESHOLD_J, output / f"{filename}_zoom", title,
                    local=True, fold_hits=model_hits)
    audit = maps.audit_illustrated_scores(pd.DataFrame(shapes), [comparison["folder"]], THRESHOLD_J, comparison["cohort"])
    audit.insert(0, "protocol", protocol)
    audit.insert(1, "scenario", scenario)
    return audit


def fault_support_plot(support, output):
    plt = maps.plot_setup()
    fault = support.loc[support.experiment.eq("fault")]
    if fault.empty:
        return
    complete = fault.loc[fault.combination.ne("missing")].groupby("site").agg(
        known=("days", "sum"), low=("marginal_low", "min"), high=("marginal_high", "max"),
    ).reindex(maps.FACES)
    missing = fault.loc[fault.combination.eq("missing")].set_index("site").days.reindex(maps.FACES)
    positions = np.arange(len(complete))
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 3.75), sharey=True, layout="constrained", facecolor="#f9fbfc")
    figure.suptitle("断层距离 × 推进速度　·　可分组日期与配准后的距离范围", x=.043, ha="left", fontsize=15,
                    weight="semibold")
    axes[0].set_yticks(positions, complete.index)
    axes[0].set_ylim(len(complete) - .5, -.5)
    axes[0].barh(positions, complete.known, color="#307589", height=.38, label="两项条件均可分组")
    axes[0].barh(positions, missing, left=complete.known, color="#c5d0d5", height=.38, label="条件缺失")
    axes[0].set_xlabel("日数", fontsize=8.5)
    for y, row in enumerate(complete.itertuples()):
        if row.known:
            axes[1].hlines(y, row.low, row.high, color="#307589", linewidth=2.6)
            axes[1].scatter([row.low, row.high], [y, y], color="#307589", s=17)
            axes[1].text(.5 * (row.low + row.high), y - .17, f"{row.low:.0f}–{row.high:.0f} m",
                         ha="center", va="bottom", color="#265b6d", fontsize=8.5)
        else:
            axes[1].text(.02, y, "没有可分组日期", transform=axes[1].get_yaxis_transform(), va="center",
                         fontsize=8, color="#60717b")
    axes[1].axvline(150, linestyle="--", color="#9c6355", linewidth=.9)
    axes[1].set_xlabel("推进线至已测绘断层的距离（m）", fontsize=8.5)
    for axis in axes:
        axis.set_facecolor("#f9fbfc")
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dde7eb", linewidth=.75)
        axis.tick_params(labelsize=8.5, length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8.5,
                  title="虚线为近断层分界 150 m。右图仅统计两项条件均可分组的日期。", title_fontsize=7.5)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def combination_report(input_dir, output):
    comparisons = []
    score_rows, effect_rows = [], []
    for summary_path in sorted(input_dir.glob("**/*/*/summary.csv")):
        folder = summary_path.parent
        parts = folder.relative_to(input_dir).parts
        if len(parts) not in (3, 4):
            continue
        protocol, face, scenario = parts[-3:]
        if protocol not in PROTOCOL_NAMES or scenario not in SCENARIO_NAMES:
            continue
        cohort = cohort_in(folder)
        all_models = set(pd.read_csv(summary_path, usecols=["model"]).model)
        arms = tuple(arm for arm in (*COMBINATION, *NATURAL_UNSEEN) if arm in all_models)
        if not arms or len(arms) == 1:
            raise ValueError(f"Incomplete combination score arms in {folder}: {all_models}")
        scores = maps.merged_summary([folder], THRESHOLD_J, arms, cohort)
        if scores is None or set(scores.site) != {face} or set(scores.model) != set(arms):
            raise ValueError(f"Combination scores disagree with path: {folder}")
        contrast = [pair for pair in (*COMBINATION_CONTRASTS, *REMOVAL_CONTRASTS) if set(pair[1:]) <= set(arms)]
        if not contrast:
            raise ValueError(f"Missing additive vs interaction comparisons in {folder}")
        effects = score_differences(scores, folder, contrast, scenario).assign(protocol=protocol)
        score_rows.append(scores.assign(protocol=protocol, scenario=scenario))
        effect_rows.append(effects)
        if PRIMARY_SCENARIOS.get(protocol) == scenario:
            cases = scenario_cases(folder, arms, face)
            comparisons.append({"folder": folder, "protocol": protocol, "scenario": scenario, "face": face,
                                "arms": arms, "cases": cases, "cohort": cohort, "summary": scores})
    if not comparisons:
        raise ValueError(f"No scored combination scenarios found under {input_dir}")
    output.mkdir(parents=True, exist_ok=True)
    scores = pd.concat(score_rows, ignore_index=True)
    effects = pd.concat(effect_rows, ignore_index=True)
    write_csv(scores.drop(columns="delta_mass_nll"), output / "scores.csv")
    write_csv(effects, output / "score_differences.csv")
    interactions = effects.loc[effects.comparison.isin(pair[0] for pair in COMBINATION_CONTRASTS)]
    for protocol, data in interactions.groupby("protocol"):
        draw_effects(data, output / f"{protocol}_score_differences", PROTOCOL_NAMES[protocol])
    primary = effects.loc[effects.group.eq(effects.protocol.map(PRIMARY_SCENARIOS))]
    removal = primary.loc[primary.comparison.isin(pair[0] for pair in REMOVAL_CONTRASTS)]
    draw_effects(removal, output / "primary_removal_differences", "主要组合的留出影响　·　同面断层与跨面推进")
    audits = [plot_scenario_case(row, output, f"{row['protocol']}_{row['scenario']}_case") for row in comparisons]
    write_csv(pd.concat(audits, ignore_index=True), output / "illustrated_morphology.csv")
    fault_support_plot(pd.read_csv(input_dir / "support.csv", dtype={"site": str}), output / "fault_support")
    print(f"{output}  ·  {len(scores)} protocol rows  ·  {sum(len(audit) for audit in audits)} illustrated checks passed",
          flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Experiment output directory")
    parser.add_argument("--only", choices=("multiscale", "combination"))
    args = parser.parse_args()
    install_labels()
    root = args.root
    reports = {"multiscale": multiscale_report, "combination": combination_report}
    for experiment, report in reports.items():
        if args.only in (None, experiment):
            report(root / experiment, root / "visuals" / experiment)


if __name__ == "__main__":
    main()
