"""Render engineering-scenario maps and scores on matched whole-face holdouts."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_protocol import THRESHOLD_J
import plot_next_experiments as evidence
import report_plots as maps


ROOT = Path(__file__).resolve().parent / "next_experiments" / "engineering_scenarios"
ARMS = ("gaussian", "loglinear_additive", "unet_core", "unet_engineering")
ARM_STYLES = {"loglinear_additive": ("工程条件相加模型", "#ac5c35", "^"),
              "unet_core": ("核心条件 U-Net", "#19778e", "D"),
              "unet_engineering": ("扩展工况 U-Net", "#48654c", "o")}
STAGE_LABELS = {"first_third": "推进前段", "middle_third": "推进中段", "last_third": "推进后段"}
CONDITION_NAMES = {
    **STAGE_LABELS,
    "zero": "记录推进量为零", "slow": "较慢推进", "rapid": "较快推进", "moving": "记录有推进",
    "logged_stop": "生产记录停采", "logged_active": "生产记录开采", "conflict": "记录冲突",
    "near": "临近已测绘构造", "far": "远离已测绘构造", "known": "资料可用", "missing": "资料缺失",
}
RATE_FAMILIES = ("day_speed_state", "operations_state")


def configure_labels(arms):
    for arm in arms:
        if arm in ARM_STYLES:
            name, color, marker = ARM_STYLES[arm]
            maps.LABELS[arm] = name
            maps.MODEL_STYLES[arm] = (color, marker)
        if arm not in maps.LABELS:
            raise ValueError(f"No display label for model {arm}")


def merge_cases(folders, face):
    combined = {}
    for folder in folders:
        for date, case in maps.case_inventory(folder.parent, face).items():
            if float(case["threshold_j"]) != THRESHOLD_J[face] or str(case["site"]) != face:
                raise ValueError(f"Invalid case identity in {folder} on {date}")
            previous = combined.setdefault(date, {})
            if previous:
                maps.match_xy(previous, case)
            for key, value in case.items():
                previous.setdefault(key, value)
    return combined


class StoredFields:
    """Look up native XY maps from the persisted fold arrays without loading the full cube."""

    def __init__(self, folders, arms):
        self.data = {}
        for folder in folders:
            index_path = folder / "daily_index.npz"
            if not index_path.exists():
                continue
            index = maps.read_archive(index_path)
            grid = (index["x_edges"], index["y_edges"])
            dates = {str(date): i for i, date in enumerate(index["dates"])}
            shape = (len(dates), len(grid[0]) - 1, len(grid[1]) - 1)
            for arm in arms:
                path = folder / f"daily_{arm}.npy"
                if not path.exists() or arm in self.data:
                    continue
                fields = np.load(path, allow_pickle=False, mmap_mode="r")
                if fields.shape != shape:
                    raise ValueError(f"Stored prediction cube in {path} has shape {fields.shape}, expected {shape}")
                self.data[arm] = (fields, dates, grid, float(index["threshold_j"]))

    def fill(self, date, case, arms):
        for arm in arms:
            key = f"{arm}_xy"
            if key in case:
                continue
            if arm not in self.data:
                raise ValueError(f"No stored {arm} map for {case['site']} {date}")
            fields, dates, grid, cutoff = self.data[arm]
            if cutoff != float(case["threshold_j"]) or not all(np.array_equal(a, b) for a, b in
                                                                zip(grid, (case["x_edges"], case["y_edges"]), strict=True)):
                raise ValueError(f"Stored {arm} grid mismatches scenario archive on {date}")
            if date not in dates:
                raise ValueError(f"Stored {arm} archive has no prediction on {date}")
            case[key] = fields[dates[date]]
        return case


def matched_scores(folders, arms):
    score_folders = [folder for fold in folders.values() for folder in fold]
    cohorts = {evidence.cohort_in(folder) for folder in score_folders if (folder / "summary.csv").exists()}
    if len(cohorts) != 1:
        raise ValueError("Whole-face score folders must share one complete scoring cohort")
    cohort = cohorts.pop()
    summary = maps.merged_summary(score_folders, THRESHOLD_J, arms, cohort)
    if missing := maps.checked_pairs(summary, arms):
        raise ValueError(f"Missing expected face/model scores: {sorted(missing)}")
    return summary, cohort


def case_panel(rows, arms, summary, output, title, *, zoom=True):
    hits = evidence.hits_for(summary)
    shapes = pd.DataFrame(maps.draw_plate(rows, arms, THRESHOLD_J, output, title, fold_hits=hits))
    if zoom:
        maps.draw_plate(rows, arms, THRESHOLD_J, output.with_name(f"{output.name}_zoom"), title,
                        local=True, fold_hits=hits)
    return shapes


def nominal_targets(cases):
    fixed, first = [], []
    for face, blocks in cases.items():
        date = maps.REFERENCE_DATES[face]
        if date not in blocks:
            raise ValueError(f"Missing registered reference date for {face}")
        fixed.append((face, blocks[date]))
        positives = [known for known, case in blocks.items() if len(case["observed_xy"])]
        if positives:
            first.append((face, blocks[min(positives)]))
    return fixed, first


def case_requests(cases, declared):
    def dates_for(requests):
        chosen = []
        for face, family, state, caption in requests:
            for date in declared[face].get(family, {}).get(state, []):
                if date not in cases[face]:
                    raise ValueError(f"No scenario archive for {face} {date}: {family}={state}")
                chosen.append((face, dict(cases[face][date], plot_label=caption)))
        return chosen

    fixed, first = nominal_targets(cases)
    all_faces = tuple(cases)
    requested = [
        ("registered", "原预设参考日 · 四面整面留出", fixed),
        ("first_positive", "首个有评分事件日 · 四面整面留出", first),
        ("operation_and_zero", "生产记录与单日推进量 · 工况预设日", dates_for([
            ("6306", "operations_state", "logged_stop", "D−2 生产记录停采"),
            ("6306", "operations_state", "logged_active", "D−2 生产记录开采"),
            ("1208", "day_speed_state", "zero", "D−2 推进量为零"),
            ("7304", "day_speed_state", "zero", "D−2 推进量为零"),
        ])),
        ("available_structures", "按可用测绘资料选取构造场景 · 工况预设日", dates_for([
            ("6306", "fault_state", "missing", "断层图缺失"),
            ("1208", "goaf_state", "near", "临近采空区 · 源面无同类资料"),
            ("7303", "fault_state", "near", "临近已测绘断层"),
            ("7304", "fault_state", "near", "临近已测绘断层"),
        ])),
    ]
    for face in all_faces:
        stages = dates_for([(face, "stage_state", state, name) for state, name in STAGE_LABELS.items()])
        if stages:
            requested.append((f"{face}_stages", f"{face} 按推进线位置分段 · 各段预设日", stages))
    return requested


def scored_records(folders, arms, cohort):
    daily, events = [], []
    for fold in folders.values():
        for folder in fold:
            for destination, filename in ((daily, "daily_scores.csv"), (events, "event_scores.csv")):
                path = folder / filename
                frame = pd.read_csv(path, dtype={"site": str})
                match = maps.protocol_rows(frame, THRESHOLD_J, cohort)
                destination.append(match.loc[match.model.isin(arms)])
    return (pd.concat(daily, ignore_index=True).drop_duplicates(["site", "date", "model"]),
            pd.concat(events, ignore_index=True).drop_duplicates(["site", "date", "model", "event_id"]))


def block_interval(group, seed):
    """Bootstrap observation means across occupied 14-day blocks within each stratum."""
    daily = group.assign(observed_any=group.events.gt(0))
    blocks = daily.groupby("calendar_block_14d").agg(days=("date", "size"), events=("events", "sum"),
                                                    any_days=("observed_any", "sum"))
    if len(blocks) < 4:
        return {"rate_q025": np.nan, "rate_q975": np.nan, "any_q025": np.nan, "any_q975": np.nan}
    sampled = np.random.default_rng(seed).integers(len(blocks), size=(1000, len(blocks)))
    arrays = blocks.to_numpy()[sampled].sum(axis=1)
    rate, any_event = (np.percentile(arrays[:, i] / arrays[:, 0], [2.5, 97.5]) for i in (1, 2))
    return {"rate_q025": rate[0], "rate_q975": rate[1], "any_q025": any_event[0], "any_q975": any_event[1]}


def scenario_scores(daily, events, design, support):
    checks = daily.groupby(["site", "date"])[["expected_count", "prob_any"]].agg(["max", "min"])
    for column in ("expected_count", "prob_any"):
        if not np.allclose(checks[column]["min"], checks[column]["max"], rtol=1e-9, atol=1e-9):
            raise ValueError("Count diagnostics require one common count forecast across spatial arms")
    columns = ["site", "date", "eligible", "events", *RATE_FAMILIES]
    engineering = design.loc[design.eligible, columns].rename(columns={"events": "engineer_events"})
    daily = daily.merge(engineering, on=["site", "date"], how="left", validate="many_to_one")
    if not daily.eligible.fillna(False).all() or not daily.events.eq(daily.engineer_events).all():
        raise ValueError("Predictor evaluation dates or counts differ from the frozen engineering ledger")
    blocks = pd.to_datetime(daily.date)
    daily["calendar_block_14d"] = (blocks - blocks.groupby(daily.site).transform("min")).dt.days // 14
    hits = events.groupby(["site", "date", "model"]).hit_5.sum().rename("h5").reset_index()
    daily = daily.merge(hits, on=["site", "date", "model"], how="left", validate="one_to_one")
    daily["h5"] = daily.h5.fillna(0)
    rows = []
    for family in RATE_FAMILIES:
        for (face, model, state), rows_for_model in daily.groupby(["site", "model", family], sort=False):
            observed = rows_for_model.events
            n_events, n_days = int(observed.sum()), len(observed)
            rows.append({"site": face, "threshold_j": THRESHOLD_J[face], "family": family, "state": state, "model": model,
                         "days": n_days, "events": n_events, "observed_rate": observed.mean(),
                         "expected_rate": rows_for_model.expected_count.mean(), "observed_any": observed.gt(0).mean(),
                         "expected_any": rows_for_model.prob_any.mean(), "count_nll": rows_for_model.count_nll.mean(),
                         "count_brier": rows_for_model.count_brier.mean(),
                         "position_nll": rows_for_model.spatial_nll_sum.sum() / n_events if n_events else np.nan,
                         "top5_hits": int(rows_for_model.h5.sum()),
                         "top5_capture_pct": 100 * rows_for_model.h5.sum() / n_events if n_events else np.nan,
                         **block_interval(rows_for_model, 63077304)})
    scores = pd.DataFrame(rows)
    indicators = support.loc[support.protocol.eq("whole_face_loo"), ["target", "family", "state", "target_location_status",
                                                                   "same_state_donor_faces", "same_state_donor_face_count",
                                                                   "target_event_blocks_14d", "target_joint_near_donor_days"]]
    return scores.merge(indicators.rename(columns={"target": "site"}), on=["site", "family", "state"],
                        how="left", validate="many_to_one")


def scenario_counts_figure(scores, output):
    plt = maps.plot_setup()
    from matplotlib.lines import Line2D

    requested = [(face, "day_speed_state", state) for face in ("6306", "1208", "7304") for state in ("zero", "rapid")]
    requested += [("6306", "operations_state", state) for state in ("logged_stop", "logged_active")]
    selection, names = [], []
    for face, family, state in requested:
        rows = scores.loc[scores.site.eq(face) & scores.family.eq(family) & scores.state.eq(state)]
        if not rows.empty:
            text = CONDITION_NAMES[state].replace("记录推进量为零", "推进量为零")
            names.append(f"{face}  {text}  {int(rows.days.iloc[0])} 日 / {int(rows.events.iloc[0])} 条")
            selection.append(rows.set_index("model"))
    figure, axes = plt.subplots(1, 2, figsize=(12.7, .47 * len(names) + 2.0), sharey=True,
                                layout="constrained", facecolor="#f9fbfc")
    figure.suptitle("记录推进状态对应的预测日次数　·　完整留出日历", x=.045, ha="left", fontsize=15, weight="semibold")
    axes[0].set_yticks(np.arange(len(names)), names)
    axes[0].set_ylim(len(names) - .5, -.5)
    metrics = (("observed_rate", "expected_rate", "rate_q025", "rate_q975", "平均目标事件数（次/日）", 1),
               ("observed_any", "expected_any", "any_q025", "any_q975", "当日至少一次目标事件（%）", 100))
    for axis, (obs, pred, low, high, title, scale) in zip(axes, metrics, strict=True):
        axis.set_title(title, loc="left", fontsize=10.5, weight="semibold")
        axis.set_facecolor("#f9fbfc")
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#dce8ed", linewidth=.75)
        axis.tick_params(length=0, labelsize=8.5)
        for spine in axis.spines.values():
            spine.set_visible(False)
        for i, values in enumerate(selection):
            actual = values.iloc[0]
            if np.isfinite(actual[low]) and np.isfinite(actual[high]):
                axis.hlines(i - .17, actual[low] * scale, actual[high] * scale, color="#52636c", linewidth=1)
            axis.scatter(actual[obs] * scale, i - .17, color="#253b47", marker="s", s=27, zorder=3)
            axis.scatter(actual[pred] * scale, i + .17, color="#19778e", marker="D", s=30, zorder=4)
        axis.set_xlim(left=0)
    legend = [Line2D([0], [0], marker=marker, color=color, linestyle="none", label=label, markersize=5.4)
              for label, color, marker in (("实测事件", "#253b47", "s"), ("共享工程次数模型", "#19778e", "D"))]
    figure.legend(handles=legend, loc="outside lower center", ncol=2, frameon=False, fontsize=8.3,
                  title="D−2 的状态用于预测日 D。横线为观测均值的 14 日块重抽样区间；7303 缺少可比推进量。", title_fontsize=7.5)
    for suffix in (".png", ".pdf"):
        figure.savefig(output.with_suffix(suffix), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def absolute_rate_plate(rows, arms, daily, output):
    plt = maps.plot_setup()
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    scenarios = [(face, case) for face, case in rows if face == "6306"]
    score = daily.set_index(["site", "date", "model"])
    predictions = []
    for face, case in scenarios:
        fields = {}
        for arm in arms:
            mass, area = maps.validate_grid(case[f"{arm}_xy"], case["x_edges"], case["y_edges"])
            mu = float(score.loc[(face, str(case["date"]), arm), "expected_count"])
            if not np.isfinite(mu) or mu < 0:
                raise ValueError(f"Invalid expected count for {face} {case['date']} {arm}")
            fields[arm] = mass / area * mu * 1e6, mu
        predictions.append(fields)
    peak = max((field.max() for fields in predictions for field, _ in fields.values()), default=0.)
    if not peak:
        return
    norm = LogNorm(peak / 1500, peak)
    figure = plt.figure(figsize=(11.8, 3.1 * len(scenarios) + .9), layout="constrained", facecolor="#f9fbfc")
    figure.suptitle("6306 生产记录停采与开采　·　预计每日事件密度　·　能量 ≥ 10 kJ", x=.048, ha="left", fontsize=15.5,
                    weight="semibold")
    layout = figure.add_gridspec(len(scenarios) + 2, len(arms) + 1, height_ratios=[1] * len(scenarios) + [.13, .047],
                                 width_ratios=[1] * len(arms) + [.05])
    legend = {}
    for row, (face, case) in enumerate(scenarios):
        x, y = case["x_edges"], case["y_edges"]
        extent = maps.local_extent(case)
        for col, arm in enumerate(arms):
            axis = figure.add_subplot(layout[row, col])
            field, mu = predictions[row][arm]
            panel = axis.pcolormesh(x, y, np.maximum(field.T, norm.vmin), shading="flat", cmap="magma",
                                    norm=norm, rasterized=True)
            legend.update(maps.reference_lines(axis, case))
            axis.set(xlim=extent[0], ylim=extent[1], aspect="equal")
            axis.set_title(f"{maps.LABELS[arm]}　·　预计 {mu:.2f} 次/日", loc="left", fontsize=9.25,
                           weight="semibold", pad=4.3)
            if col == 0:
                axis.set_ylabel("本地 Y（m）", fontsize=8)
                axis.text(0, 1.16, f"{case['date']}   {case['plot_label']}   {len(case['observed_xy'])} 条评分事件",
                          transform=axis.transAxes, fontsize=9.3, color="#325c73", weight="semibold", va="bottom")
            axis.set_xlabel("本地 X（m）", fontsize=8)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.tick_params(length=2, labelsize=7.7, labelleft=col == 0)
    bar = figure.colorbar(panel, cax=figure.add_subplot(layout[:-2, -1]), extend="min")
    bar.set_label("预计事件数（次/日/km²）", size=8.5)
    bar.ax.tick_params(labelsize=8)
    entries = [legend[key] for key in ("front", "event", *maps.OVERLAY_STYLE) if key in legend]
    legend_axis = figure.add_subplot(layout[-2, :])
    legend_axis.set_axis_off()
    legend_axis.legend(handles=entries, loc="center", ncol=max(1, len(entries)), frameon=True,
                       facecolor="#273b45", labelcolor="#eaf3f7", edgecolor="none", framealpha=1, fontsize=8)
    footer = figure.add_subplot(layout[-1, :])
    footer.set_axis_off()
    footer.text(.5, .5, "所有面板共享同一对数色标。预计次数 × 条件空间密度；真实事件来自对应预测日。两天的采面位置和工况均可不同。",
                transform=footer.transAxes, ha="center", va="center", fontsize=7.5)
    for suffix in (".png", ".pdf"):
        figure.savefig(output.with_suffix(suffix), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def sampled_shapes(folders, arms):
    records = []
    for face, paths in folders.items():
        stored = StoredFields(paths, arms)
        if any(arm not in stored.data for arm in arms):
            raise ValueError(f"Incomplete stored probability maps for four-arm shape audit in {face}")
        base_dates = sorted(stored.data[arms[0]][1])
        keep = np.rint(np.linspace(0, len(base_dates) - 1, min(25, len(base_dates)))).astype(int)
        for i in keep:
            date = base_dates[i]
            for arm in arms:
                fields, day_numbers, (x, y), cutoff = stored.data[arm]
                if cutoff != THRESHOLD_J[face] or date not in day_numbers:
                    raise ValueError(f"Misaligned shape audit on {face} {date} for {arm}")
                records.append({"site": face, "date": date, "model": arm, "threshold_j": cutoff,
                                **maps.morphology(fields[day_numbers[date]], x, y)})
    records = pd.DataFrame(records)
    rollup = records.assign(mass80_area_pct=100 * records.mass80_area_m2 / records.grid_area_m2,
                            split=100 * records.hpd5_robust_components.ge(2),
                            grid_edge=100 * records.hpd5_touches_grid_edge)
    summary = rollup.groupby(["site", "model", "threshold_j"], as_index=False).agg(
        dates=("date", "size"), separated_hpd5_pct=("split", "mean"), median_axis_ratio=("hpd5_axis_ratio", "median"),
        median_solidity=("hpd5_solidity", "median"), median_mass80_area_pct=("mass80_area_pct", "median"),
        edge_pct=("grid_edge", "mean"),
    )
    return records, summary


def fixed_geometry_control(path, arms, output):
    plt = maps.plot_setup()
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator

    case = maps.read_archive(path)
    face, date = str(case["site"]), str(case["date"])
    x, y = case["x_edges"], case["y_edges"]
    names = dict((str(name), i) for i, name in enumerate(case["scenario_names"]))
    options = {"steady_zero": "持续零推进", "steady_slow": "持续较慢", "steady_rapid": "持续较快",
               "slow_to_rapid": "由慢转快", "rapid_to_slow": "由快转慢"}
    available = [(name, label) for name, label in options.items() if name in names]
    fields = {}
    for name, _ in available:
        for arm in arms:
            mass, area = maps.validate_grid(case[f"{arm}_xy"][names[name]], x, y)
            fields[arm, name] = mass / area * 1e6
    peak = max(density.max() for density in fields.values())
    norm = LogNorm(peak / 1200, peak)
    figure = plt.figure(figsize=(3.15 * len(available) + 1, 2.4 * len(arms) + 1.0), layout="constrained", facecolor="#f9fbfc")
    figure.suptitle(f"{face}　{date}　·　固定工程几何下的推进输入敏感性　·　≥{THRESHOLD_J[face] / 1000:g} kJ",
                    x=.046, ha="left", fontsize=15, weight="semibold")
    layout = figure.add_gridspec(len(arms) + 2, len(available) + 1, width_ratios=[1] * len(available) + [.045],
                                 height_ratios=[1] * len(arms) + [.14, .06])
    legend = {}
    proxy = dict(case, observed_xy=np.empty((0, 2)))
    extent = maps.local_extent(proxy)
    for row, arm in enumerate(arms):
        for col, (name, label) in enumerate(available):
            i = names[name]
            early, recent = case["window_rates_m_day"][i]
            axis = figure.add_subplot(layout[row, col])
            density = np.maximum(fields[arm, name].T, norm.vmin)
            panel = axis.pcolormesh(x, y, density, cmap="magma", norm=norm, rasterized=True, shading="flat")
            legend.update(maps.reference_lines(axis, proxy))
            axis.set(xlim=extent[0], ylim=extent[1], aspect="equal")
            if row == 0:
                count = float(case["expected_count"][i])
                title = f"{label}　{early:g} / {recent:g} m/日\n预计 {count:.2f} 次/日"
                axis.set_title(title, loc="left", fontsize=9.1, weight="semibold")
            if col == 0:
                axis.set_ylabel(f"{maps.LABELS[arm]}\n本地 Y（m）", fontsize=8.1)
            axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
            axis.tick_params(length=2, labelsize=7.6, labelleft=col == 0)
            if row == len(arms) - 1:
                axis.set_xlabel("本地 X（m）", fontsize=8)
    bar = figure.colorbar(panel, cax=figure.add_subplot(layout[:-2, -1]), extend="min")
    bar.set_label("条件空间密度（km⁻²）", size=8)
    bar.ax.tick_params(labelsize=8)
    footer = figure.add_subplot(layout[-2, :])
    footer.set_axis_off()
    handles = [legend[key] for key in ("front", *maps.OVERLAY_STYLE) if key in legend]
    footer.legend(handles=handles, loc="center", ncol=len(handles), frameon=True,
                  facecolor="#273b45", edgecolor="none", framealpha=1, labelcolor="#eaf3f7", fontsize=8)
    notes = figure.add_subplot(layout[-1, :])
    notes.set_axis_off()
    notes.text(.5, .5, "标题数字依次为前 4 日和近 3 日日均推进量。所有面板共用对数色标。仅替换模型推进输入；图中没有真实评分事件。",
               transform=notes.transAxes, ha="center", va="center", fontsize=7.5)
    for suffix in (".png", ".pdf"):
        figure.savefig(output.with_suffix(suffix), dpi=200, facecolor=figure.get_facecolor())
    plt.close(figure)


def render_available_controls(root, arms, output):
    compared = tuple(arm for arm in ("loglinear_additive", "unet_core", "unet_engineering") if arm in arms)
    if not compared:
        return
    for face in ("6306", "7304"):
        paths = sorted((root / "controls" / face).glob("*.npz"))
        for path in paths:
            with np.load(path, allow_pickle=False) as archive:
                middle = str(archive["anchor_phase"]) == "middle_observed_clock"
            if middle:
                fixed_geometry_control(path, compared, output / f"{face}_fixed_geometry_scenarios")


def render(root, arms):
    configure_labels(arms)
    paths = {face: [root / "neural" / face, root / "additive" / face] for face in maps.FACES}
    output = root / "visuals"
    design = root / "design"
    scenario_ledger = pd.read_csv(design / "daily_engineering_scenarios.csv", dtype={"site": str})
    transfer = pd.read_csv(design / "transfer_opportunities.csv", dtype={"target": str})
    declared = json.loads((design / "case_dates.json").read_text(encoding="utf-8"))
    summary, cohort = matched_scores(paths, arms)
    daily, events = scored_records(paths, arms, cohort)
    output.mkdir(parents=True, exist_ok=True)
    evidence.write_csv(summary, output / "whole_face_scores.csv")
    maps.draw_scores(summary, arms, THRESHOLD_J, output / "whole_face_scores")
    per_state = scenario_scores(daily, events, scenario_ledger, transfer)
    evidence.write_csv(per_state, output / "occurrence_by_advance_state.csv")
    scenario_counts_figure(per_state, output / "recorded_operations_and_occurrence")
    cases = {face: merge_cases(folders, face) for face, folders in paths.items()}
    fields = {face: StoredFields(folders, arms) for face, folders in paths.items()}
    illustration_rows, audit_rows = [], []
    for label, title, chosen in case_requests(cases, declared):
        if not chosen:
            continue
        for face, case in chosen:
            date = str(case["date"])
            fields[face].fill(date, case, arms)
            if label == "first_positive" and date != events.loc[events.site.eq(face), "date"].min():
                raise ValueError(f"{face} illustration labelled as first scored event has the wrong date")
            illustration_rows.append({"plate": label, "site": face, "date": date, "label": case.get("plot_label", "")})
        audit_rows.append(case_panel(chosen, arms, summary, output / label, title))
        if label == "operation_and_zero":
            absolute = tuple(arm for arm in ("gaussian", "loglinear_additive", "unet_engineering") if arm in arms)
            absolute_rate_plate(chosen, absolute, daily, output / "6306_stop_active_event_density")
    evidence.write_csv(pd.DataFrame(illustration_rows), output / "illustration_index.csv")
    distinct = pd.concat(audit_rows, ignore_index=True).drop_duplicates(["face", "date", "model"])
    all_folders = [folder for group in paths.values() for folder in group]
    audit = maps.audit_illustrated_scores(distinct, all_folders, THRESHOLD_J, cohort)
    evidence.write_csv(audit, output / "illustrated_morphology.csv")
    date_shapes, season = sampled_shapes(paths, arms)
    evidence.write_csv(date_shapes, output / "sampled_morphology_by_date.csv")
    evidence.write_csv(season, output / "sampled_morphology.csv")
    maps.draw_season_shapes(season, arms, THRESHOLD_J, output / "sampled_morphology")
    render_available_controls(root, arms, output)
    print(f"{output} | {len(summary)} model-face results | {len(audit)} exact map-score checks passed", flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    args = parser.parse_args()
    render(args.root, args.arms)


if __name__ == "__main__":
    main()
