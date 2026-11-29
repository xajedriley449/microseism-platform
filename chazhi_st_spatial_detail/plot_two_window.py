"""Render matched forecasts and engineering support for the two-window experiment."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_protocol import THRESHOLD_J
import plot_next_experiments as effects_plots
import report_plots as maps
from two_window_design import FOLDS, HELD_STATE, JOINT_SUPPORT_M_DAY, SPEED_THRESHOLD_M_DAY


ROOT = Path(__file__).resolve().parent / "next_experiments"
NEURAL = ("seen_additive", "seen_fusion", "withheld_additive", "withheld_fusion")
BASELINE = ("seen_loglinear", "withheld_loglinear")
MODEL_STYLE = {
    "seen_additive": ("见过慢→快 · 分支相加", "#66828f", "s"),
    "seen_fusion": ("见过慢→快 · 神经融合", "#26768d", "D"),
    "withheld_additive": ("留出慢→快 · 分支相加", "#b56937", "^"),
    "withheld_fusion": ("留出慢→快 · 神经融合", "#973d59", "o"),
    "seen_loglinear": ("见过慢→快 · 对数线性", "#627547", "P"),
    "withheld_loglinear": ("留出慢→快 · 对数线性", "#6d548e", "v"),
}
NEURAL_CONTRASTS = (
    ("见过组合：融合 − 相加", "seen_fusion", "seen_additive"),
    ("留出组合：融合 − 相加", "withheld_fusion", "withheld_additive"),
)
EXPOSURE_CONTRASTS = (
    ("神经相加：留出 − 见过", "withheld_additive", "seen_additive"),
    ("神经融合：留出 − 见过", "withheld_fusion", "seen_fusion"),
    ("对数线性：留出 − 见过", "withheld_loglinear", "seen_loglinear"),
)


def install_models():
    maps.LABELS.update({arm: style[0] for arm, style in MODEL_STYLE.items()})
    maps.MODEL_STYLES.update({arm: style[1:] for arm, style in MODEL_STYLE.items()})


def draw_absolute_scores(summary, output):
    panels = (("mass_nll", "每震位置 NLL", "越小越好", None, None),
              ("capture_5_pct", "最高密度 5% 区域命中", "命中率（%） · 越大越好", 0, None),
              ("area_for_80pct_events_pct", "覆盖 80% 事件所需面积", "占全域面积（%） · 越小越好", 0, None))
    names = {}
    for face, rows in summary.groupby("site"):
        names[face] = f"{face}  ≥{THRESHOLD_J[face] / 1000:g} kJ\n{int(rows.test_days.iloc[0])} 日 · {int(rows.events.iloc[0])} 条"
    arms = tuple(arm for arm in (*NEURAL, *BASELINE) if arm in set(summary.model))
    maps.draw_comparison(summary, arms, output, "慢→快组合留出　·　配对预测评分", panels, names,
                         takeaway="两段推进速度均以 2 m/日为分快慢的阈值。")


def read_scores(neural, baseline, target, state):
    folders = [neural / target / state]
    static = baseline / target / state
    arms = NEURAL
    if (static / "summary.csv").exists():
        folders.append(static)
        arms += BASELINE
    cohort = effects_plots.cohort_in(folders[0])
    summary = maps.merged_summary(folders, THRESHOLD_J, arms, cohort)
    if summary is None or set(summary.site) != {target} or set(summary.model) != set(arms):
        raise ValueError(f"Wrong score support at {folders}")
    if not summary.cohort.eq(state).all() or summary.threshold_j.nunique() != 1:
        raise ValueError(f"Expected one consistent slowdown/speed-up cohort at {folders}")
    return summary.drop(columns="delta_mass_nll"), folders


def score_contrasts(summary, folders):
    neural = effects_plots.score_differences(
        summary, folders[0], [*NEURAL_CONTRASTS, *EXPOSURE_CONTRASTS[:2]], HELD_STATE
    )
    if len(folders) == 1:
        return neural
    baseline = effects_plots.score_differences(summary, folders[1], EXPOSURE_CONTRASTS[2:], HELD_STATE)
    return pd.concat([neural, baseline], ignore_index=True)


def prepared_cases(folder, target):
    cases = maps.case_inventory(folder.parent, folder.name)
    if not cases:
        raise ValueError(f"No deterministic held-state example archives in {folder}")
    for date, case in cases.items():
        if str(case["site"]) != target or float(case["threshold_j"]) != THRESHOLD_J[target]:
            raise ValueError(f"Case identity disagrees in {folder} on {date}")
        if not all(f"{model}_xy" in case for model in NEURAL):
            raise ValueError(f"Missing paired neural field in {folder} on {date}")
    return cases


def rates_for_case(case):
    prior = case.get("early_rate_m_day", case.get("prior_rate_m_day", np.nan))
    recent = case.get("late_rate_m_day", case.get("recent_rate_m_day", np.nan))
    return float(prior), float(recent)


def context_for_case(case):
    early, late = rates_for_case(case)
    rates = f"前 4 日 {early:.2f}、近 3 日 {late:.2f} m/日" if np.isfinite([early, late]).all() else "双窗口推进速度"
    supported = case.get("target_joint_support", case.get("joint_support"))
    if supported is not None:
        source = "源期同组合有近邻" if bool(supported) else "源期同组合无近邻"
        return f"{rates} · {source}"
    return rates


def view_forecasts(cases, target, summary, folders, output):
    positive_dates = [date for date, case in cases.items() if len(case["observed_xy"])]
    focus = min(positive_dates or cases)
    comparisons = [(focus, "first_scored_event" if positive_dates else "first_eligible")]
    comparisons.extend((date, "calendar_case") for date in sorted(cases) if date != focus)
    scored = effects_plots.hits_for(summary)
    audit_frames = []
    for date, kind in comparisons:
        case = cases[date]
        note = context_for_case(case)
        header = "慢→快组合　·　" + ("首个有评分事件日" if kind == "first_scored_event" else "预先指定日期")
        header += f"　·　{note}"
        stem = output / f"{target}_{kind}_{date}"
        rows = maps.draw_plate([(target, case)], NEURAL, THRESHOLD_J, stem, header, fold_hits=scored)
        maps.draw_plate([(target, case)], NEURAL, THRESHOLD_J, output / f"{stem.name}_zoom", header,
                        local=True, fold_hits=scored)
        report = maps.audit_illustrated_scores(pd.DataFrame(rows), folders, THRESHOLD_J, HELD_STATE)
        report.insert(0, "selection", kind)
        early, late = rates_for_case(case)
        report["early_rate_m_day"] = early
        report["late_rate_m_day"] = late
        report["seen_same_state_joint_support"] = bool(case["target_joint_support"])
        report["nearest_seen_same_state_m_day"] = float(case["nearest_seen_same_state_m_day"])
        report["nearest_withheld_eligible_m_day"] = float(case["nearest_withheld_eligible_m_day"])
        audit_frames.append(report)
    return pd.concat(audit_frames, ignore_index=True)


def attach_design(cases, target, design, manifest, expected_days, expected_events):
    held = design.loc[design.target_face.eq(target) & design.state.eq(HELD_STATE)].set_index("date")
    frozen = manifest["folds"][target]
    if set(cases) != set(frozen["display_case_dates"]) or not set(cases) <= set(held.index):
        raise ValueError(f"{target} visual case dates differ from the frozen engineering picker")
    if len(held) != expected_days or int(held.events.sum()) != expected_events:
        raise ValueError(f"{target} held-state scorer differs from the frozen issue support")
    for date, case in cases.items():
        day = held.loc[date]
        exact = np.array([day.early_rate_m_day, day.late_rate_m_day])
        stated = np.array(rates_for_case(case))
        if np.isfinite(stated).any() and not np.allclose(exact, stated, rtol=0, atol=1e-7):
            raise ValueError(f"{target} {date} case rates do not match archived engineering geometry")
        if len(case["observed_xy"]) != int(day.events):
            raise ValueError(f"{target} {date} illustration count differs from frozen issue labels")
        case.update({"early_rate_m_day": exact[0], "late_rate_m_day": exact[1],
                     "target_joint_support": day.seen_same_state_joint_support,
                     "nearest_seen_same_state_m_day": day.nearest_seen_same_state_m_day,
                     "nearest_withheld_eligible_m_day": day.nearest_withheld_eligible_m_day})


def joint_support_figure(masks, design, targets, output):
    plt = maps.plot_setup()
    from matplotlib.lines import Line2D

    figure, axes = plt.subplots(len(targets), 2, figsize=(11.5, 2.9 * len(targets) + 1.05), squeeze=False,
                                layout="constrained", facecolor="#f9fbfc")
    figure.suptitle("慢→快工况的训练覆盖　·　两段推进速度", x=.045, ha="left", fontsize=15, weight="semibold")
    x, y = "early_rate_m_day", "late_rate_m_day"
    for target, (full, zoom) in zip(targets, axes, strict=True):
        source = masks.loc[masks.target_face.eq(target) & masks.train_seen]
        held = design.loc[design.target_face.eq(target) & design.state.eq(HELD_STATE)]
        retained = source.loc[source.train_withheld]
        deleted = source.loc[~source.train_withheld]
        targets_with_neighbor = held.loc[held.seen_same_state_joint_support]
        targets_without = held.loc[~held.seen_same_state_joint_support]
        full.set_title(f"{target} · 全部训练速度组合", loc="left", fontsize=11, weight="semibold")
        zoom.set_title(f"{target} · 慢→快 {len(held)} 日，删除后 {int(held.near_available_after_withholding.sum())} 日有近邻",
                       loc="left", fontsize=11, weight="semibold")
        for axis in (full, zoom):
            axis.set_facecolor("#f9fbfc")
            axis.scatter(retained[x], retained[y], color="#899fa8", marker="o", s=9, linewidths=0, alpha=.31)
            axis.scatter(deleted[x], deleted[y], color="#bc6b37", marker="+", s=24, linewidths=.75, alpha=.58)
            axis.scatter(targets_with_neighbor[x], targets_with_neighbor[y], marker="o", s=24, facecolors="none",
                         edgecolors="#2c798b", linewidths=.95)
            axis.scatter(targets_without[x], targets_without[y], color="#97425b", marker="x", s=25, linewidths=1.1)
            axis.axvline(SPEED_THRESHOLD_M_DAY, color="#7e8f97", linestyle="--", linewidth=.9)
            axis.axhline(SPEED_THRESHOLD_M_DAY, color="#7e8f97", linestyle="--", linewidth=.9)
            axis.set_axisbelow(True)
            axis.grid(color="#e0ebee", linewidth=.7)
            axis.set_xlabel("前 4 日平均推进速度（m/日）", fontsize=8.5)
            axis.set_ylabel("近 3 日平均推进速度（m/日）", fontsize=8.5)
            axis.tick_params(length=0, labelsize=8.5)
            for spine in axis.spines.values():
                spine.set_visible(False)
        high = pd.concat([deleted[y], held[y]]).max()
        zoom.set(xlim=(-.12, SPEED_THRESHOLD_M_DAY + JOINT_SUPPORT_M_DAY),
                 ylim=(SPEED_THRESHOLD_M_DAY - JOINT_SUPPORT_M_DAY, high + .22))
    labels = [
        Line2D([0], [0], color="#899fa8", marker="o", linestyle="none", label="保留的训练日"),
        Line2D([0], [0], color="#bc6b37", marker="+", linestyle="none", label="整类删去的训练日"),
        Line2D([0], [0], color="#2c798b", marker="o", markerfacecolor="none", linestyle="none", label="目标日 · 原训练同类有近邻"),
        Line2D([0], [0], color="#97425b", marker="x", linestyle="none", label="目标日 · 原训练同类无近邻"),
    ]
    figure.legend(handles=labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8,
                  title=f"虚线为 {SPEED_THRESHOLD_M_DAY:g} m/日。两段速度与同一训练日分别相差不超过 {JOINT_SUPPORT_M_DAY:g} m/日即为近邻。",
                  title_fontsize=7.5)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def counterfactual_figure(path, output):
    plt = maps.plot_setup()
    from matplotlib.colors import CenteredNorm, LogNorm
    from matplotlib.ticker import MaxNLocator

    case = maps.read_archive(path)
    face, date = str(case["site"]), str(case["date"])
    x, y = case["x_edges"], case["y_edges"]
    expected_shape = (len(x) - 1, len(y) - 1)
    order = tuple(case["case_order"])
    rates = case["rate_levels_m_day"]
    fields = case["withheld_fusion_fields_xy"]
    contrasts = {arm: case[f"{arm}_interaction_xy"] for arm in NEURAL}
    if len(order) != 4 or rates.shape != (4, 2) or fields.shape != (4, *expected_shape):
        raise ValueError(f"Invalid 2×2 response archive: {path}")
    if any(values.shape != expected_shape or not np.isfinite(values).all() for values in contrasts.values()):
        raise ValueError(f"Invalid signed log-score contrast: {path}")
    density = np.stack([mass / area * 1e6 for mass, area in (maps.validate_grid(z, x, y) for z in fields)])
    signed_scale = max(np.abs(values).max() for values in contrasts.values())
    density_scale = LogNorm(vmin=density.max() / 1000, vmax=density.max())
    contrast_scale = CenteredNorm(vcenter=0, halfrange=max(float(signed_scale), 1e-6))
    figure = plt.figure(figsize=(14.5, 6.35), layout="constrained", facecolor="#f9fbfc")
    figure.suptitle(f"{face}　{date}　·　固定工程几何，仅替换两段推进速度输入", x=.043, ha="left",
                    fontsize=15.5, weight="semibold")
    layout = figure.add_gridspec(3, 5, width_ratios=[1, 1, 1, 1, .045], height_ratios=[1, 1, .13])
    view = dict(case, observed_xy=np.empty((0, 2)))
    cases = {"slow_slow": "慢→慢", "slow_rapid": "慢→快", "rapid_slow": "快→慢", "rapid_rapid": "快→快"}
    for row in range(2):
        for col in range(4):
            axis = figure.add_subplot(layout[row, col])
            if row == 0:
                early, late = rates[col]
                label = f"{cases[order[col]]}　{early:g} / {late:g} m/日"
                field = np.maximum(density[col].T, density_scale.vmin)
                panel = axis.pcolormesh(x, y, field, cmap="magma", norm=density_scale, rasterized=True, shading="flat")
            else:
                arm = NEURAL[col]
                label = maps.LABELS[arm]
                panel = axis.pcolormesh(x, y, contrasts[arm].T, cmap="PuOr_r", norm=contrast_scale,
                                        rasterized=True, shading="flat")
            axis.set(xlim=x[[0, -1]], ylim=y[[0, -1]], aspect="equal")
            maps.reference_lines(axis, view)
            axis.set_title(label, loc="left", fontsize=9.3, weight="semibold")
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.tick_params(length=2, labelsize=7.5, labelleft=col == 0)
            axis.set_xlabel("本地 X（m）", fontsize=8)
            if col == 0:
                axis.set_ylabel("本地 Y（m）", fontsize=8)
        bar = figure.colorbar(panel, cax=figure.add_subplot(layout[row, 4]), extend="min" if row == 0 else "neither")
        bar.set_label("条件密度（km⁻²）" if row == 0 else "中心化对数分数交互", size=8)
        bar.ax.tick_params(labelsize=8)
    footer = figure.add_subplot(layout[-1, :])
    footer.set_axis_off()
    footer.text(.5, .5, "上排为训练时留出慢→快的融合模型对四组输入的响应。下排为去除空间均值后的 2×2 对数分数差分。此图未参与留出评分。",
                transform=footer.transAxes, ha="center", va="center", fontsize=8)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def print_summary(output, scores, shapes):
    print(f"{output}  |  {len(scores)} paired score records  |  {len(shapes)} illustrated checks passed", flush=True)


def render(root):
    install_models()
    neural = root / "two_window_neural"
    baseline = root / "two_window_baseline"
    output = root / "two_window_visuals"
    design_dir = root / "two_window_design"
    design = pd.read_csv(design_dir / "target_issue_joint_support.csv", dtype={"site": str, "target_face": str})
    masks = pd.read_csv(design_dir / "fold_masks.csv", dtype={"site": str, "target_face": str})
    manifest = json.loads((design_dir / "protocol.json").read_text(encoding="utf-8"))
    targets = [target for target in FOLDS if (neural / target / HELD_STATE / "summary.csv").exists()]
    if "7304" not in targets:
        raise ValueError(f"Primary 7304 held-state output missing under {neural}")
    output.mkdir(parents=True, exist_ok=True)
    tables, contrast_rows, audits = [], [], []
    for target in targets:
        summary, folders = read_scores(neural, baseline, target, HELD_STATE)
        tables.append(summary)
        contrast_rows.append(score_contrasts(summary, folders))
        cases = prepared_cases(folders[0], target)
        attach_design(cases, target, design, manifest, int(summary.test_days.iloc[0]), int(summary.events.iloc[0]))
        audits.append(view_forecasts(cases, target, summary, folders, output))
    summary = pd.concat(tables, ignore_index=True)
    contrasts = pd.concat(contrast_rows, ignore_index=True)
    shapes = pd.concat(audits, ignore_index=True)
    effects_plots.write_csv(summary, output / "slow_rapid_scores.csv")
    effects_plots.write_csv(contrasts, output / "slow_rapid_score_differences.csv")
    effects_plots.write_csv(shapes, output / "illustrated_morphology.csv")
    draw_absolute_scores(summary, output / "slow_rapid_scores")
    fusion = contrasts.loc[contrasts.comparison.isin(x[0] for x in NEURAL_CONTRASTS)]
    withheld = contrasts.loc[contrasts.comparison.isin(x[0] for x in EXPOSURE_CONTRASTS)]
    effects_plots.draw_effects(fusion, output / "fusion_differences", "慢→快测试日　·　神经融合相对分支相加")
    effects_plots.draw_effects(withheld, output / "removal_differences", "慢→快测试日　·　将该组合移出训练的影响")
    joint_support_figure(masks, design, targets, output / "joint_support")
    model_response = neural / "7304" / "fixed_geometry_counterfactual.npz"
    if model_response.exists():
        counterfactual_figure(model_response, output / "7304_fixed_geometry_model_response")
    print_summary(output, summary, shapes)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    render(args.root)


if __name__ == "__main__":
    main()
