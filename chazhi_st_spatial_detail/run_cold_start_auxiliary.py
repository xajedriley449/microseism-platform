"""A source-only A+B loss for the frozen cold-start spatial scorer."""

from argparse import ArgumentParser
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from cold_start_plan import make_target_spec
from combination_design import face_segments
from evaluate import Evaluator
from fixed_protocol import primary_event_mask, threshold_for
from geometry_data import Geometry
from report_plots import morphology, plot_setup
from run_cold_start import ForecastGrid, MIX, MIX_WEIGHTS, NOMINAL, ORACLE, PLAN_ARMS, FRONT, masks_for, mixed_mass, score_packet, state_packet
from run_engineering_additive import BASE_RIDGE, CONTEXT_RIDGE, FEATURES, FLOOR, SpatialGrid, load_all
from run_loo import CASES


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE / "next_experiments"
OUTPUT = EXPERIMENTS / "cold_start_extension" / "auxiliary"
FROZEN = EXPERIMENTS / "cold_start_6307"
MIN_AUX_J = 100
AUX_WEIGHT = .20
HEAD_RIDGE = .030
PREFIXES = ("cd_only", "ab_aux")
MAIN_ARMS = (NOMINAL, MIX)
DIAGNOSTIC = (FRONT, ORACLE)


class MarkedTraining:
    def __init__(self, grid, eligible):
        site = grid.site
        chosen = eligible[site.event_day]
        cd = primary_event_mask(site)
        marked = (chosen & cd, chosen & ~cd & (site.event_energy >= MIN_AUX_J))
        positive = np.flatnonzero(np.bincount(site.event_day[marked[0] | marked[1]], minlength=len(grid.dates)))
        quadrature = np.empty((len(positive), len(grid.qlog_area), len(FEATURES)), dtype=np.float32)
        events = [[], []]
        groups = [[], []]
        for index, day in enumerate(positive):
            quadrature[index] = grid.spatial_features(day, grid.qindex)
            for head, keep in enumerate(marked):
                cells = site.event_cells[keep & (site.event_day == day), :2]
                if len(cells):
                    events[head].append(grid.spatial_features(day, tuple(cells.T)))
                    groups[head].extend([index] * len(cells))
        self.events = tuple(np.concatenate(mark) if mark else np.empty((0, len(FEATURES)), dtype=np.float32)
                            for mark in events)
        self.groups = tuple(np.asarray(group, dtype=int) for group in groups)
        self.quad = quadrature
        self.log_area = grid.qlog_area
        self.background = np.log(FLOOR / grid.area.sum())

    def loss_and_gradient(self, shared, separate):
        both = np.column_stack((shared, shared + separate)).astype(np.float32)
        linear = self.quad @ both + self.log_area[None, :, None]
        normalizer = logsumexp(linear, axis=1)
        losses, gradients = [], []
        for head, (features, rows) in enumerate(zip(self.events, self.groups, strict=True)):
            at_event = np.log1p(-FLOOR) + features @ both[:, head] - normalizer[rows, head]
            mixture = np.logaddexp(at_event, self.background)
            responsibility = np.exp(at_event - mixture)
            aggregate = np.bincount(rows, weights=responsibility, minlength=len(self.quad))
            p = np.exp(linear[:, :, head] - normalizer[:, head, None]) * aggregate[:, None]
            gradient = np.einsum("nk,nkd->d", p.astype(np.float32), self.quad, dtype=np.float32) - responsibility @ features
            losses.append(-float(mixture.sum(dtype=np.float64)))
            gradients.append(gradient)
        return np.asarray(losses), np.asarray(gradients)


def fit_auxiliary(grid_map, masks, base):
    training = {name: MarkedTraining(grid_map[name], mask) for name, mask in masks.items()}
    counts = np.array([sum(len(batch.groups[head]) for batch in training.values()) for head in (0, 1)])
    if not np.all(counts > 0):
        raise ValueError("Primary and auxiliary supervision both need donor labels")
    source_weights = np.array([1., AUX_WEIGHT]) / counts
    penalties = np.r_[np.full(17, BASE_RIDGE), np.full(len(FEATURES) - 17, CONTEXT_RIDGE)]
    dimension = len(FEATURES)

    def objective(parameters):
        shared, separate = np.split(parameters, 2)
        loss = np.zeros(2)
        gradient = np.zeros((2, dimension))
        for batch in training.values():
            values, slopes = batch.loss_and_gradient(shared, separate)
            loss += values
            gradient += slopes
        cd, ab = gradient * source_weights[:, None]
        regularization = .5 * (penalties @ shared**2 + HEAD_RIDGE * (separate @ separate))
        return (loss @ source_weights + regularization,
                np.r_[cd + ab + penalties * shared, ab + HEAD_RIDGE * separate])

    initial = np.r_[base, np.zeros(dimension)]
    result = minimize(objective, initial, jac=True, method="L-BFGS-B",
                      options={"ftol": 2e-7, "gtol": 2e-4, "maxiter": 125, "maxls": 40})
    gradient = float(np.linalg.norm(result.jac, ord=np.inf))
    if not result.success and gradient > .003:
        raise RuntimeError(f"Auxiliary fit did not converge: {result.message}; grad={gradient:g}")
    shared, separate = np.split(result.x, 2)
    labels = {key: {"cd": len(batch.groups[0]), "ab": len(batch.groups[1])} for key, batch in training.items()}
    return shared.astype(np.float32), separate, labels, {"iterations": int(result.nit), "gradient_infinity_norm": gradient}


def frozen_geometry(data):
    edges = tuple(data[key] for key in ("x_edges", "y_edges"))
    overlays = {key: data[key] for key in ("outline_segments", "road_segments", "fault_segments", "goaf_segments")}
    grid_site = SimpleNamespace(name=str(data["site"]), dates=data["dates"], edges=edges, panel_bounds=tuple(data["panel_bounds"]))
    geometry = Geometry(data["static_raster"], tuple(), {}, overlays)
    grids, rates = {}, {}
    for arm in PLAN_ARMS:
        ends = data[f"{arm}_ends"]
        state = state_packet(grid_site, ends, data[f"{arm}_advance"])
        grids[arm] = ForecastGrid(state, ends, geometry)
        rates[arm] = data[f"{arm}_mean"]
    return grid_site, geometry, grids, rates


def add_diagnostics(site, grid_site, geometry, grids, rates, csv):
    indices = pd.Index(site.dates).get_indexer(grid_site.dates)
    in_archive = indices >= 0
    actual_front = np.full_like(grids[NOMINAL].ends, np.nan)
    advance = np.full_like(grids[NOMINAL].site.advance, np.nan)
    actual_front[in_archive] = face_segments(site)[indices[in_archive]]
    advance[in_archive] = site.advance[indices[in_archive]]
    grids[FRONT] = ForecastGrid(state_packet(grid_site, actual_front, grids[NOMINAL].site.advance), actual_front, geometry)
    grids[ORACLE] = ForecastGrid(state_packet(grid_site, actual_front, advance), actual_front, geometry)
    rates[FRONT] = rates[NOMINAL]
    oracle = csv.loc[csv.arm.eq(ORACLE)].set_index("date").reindex(grid_site.dates)
    rates[ORACLE] = oracle.expected_count.to_numpy()
    return indices, actual_front


def mass_pair(grid, coefficients, row):
    values = grid.spatial_features(row, grid.full_index)
    fields = []
    for beta in coefficients:
        raw = values @ beta.astype(np.float32) + grid.log_area
        field = np.exp(raw - logsumexp(raw)).reshape(grid.area.shape)
        fields.append(((1 - FLOOR) * field + FLOOR * grid.area / grid.area.sum()).astype(np.float32))
    return fields


def fit_masks(site_map, target, protocol, original):
    masks = {name: mask for name, mask in masks_for(site_map, make_target_spec(target), protocol).items() if mask.any()}
    if set(masks) != set(original["sources"]):
        raise ValueError("Auxiliary training donors disagree with frozen cold-start manifest")
    for name, mask in masks.items():
        audit = original["sources"][name]
        dates = site_map[name].dates[mask]
        if int(mask.sum()) != audit["days"] or str(dates[0]) != audit["first"] or str(dates[-1]) != audit["last"]:
            raise ValueError(f"Auxiliary source time mask disagrees with original for {name}")
    return masks


def save_case(path, packet, geometry, grid_site, index, raw, actual_front, grids, rates, locs):
    line = grids[NOMINAL].ends[index]
    observed = packet.event_xy[(packet.event_day == raw) & primary_event_mask(packet)] if raw >= 0 and packet.eligible[raw] else np.empty((0, 2))
    payload = {"site": np.asarray(packet.name), "date": np.asarray(grid_site.dates[index]),
               "threshold_j": np.asarray(threshold_for(packet)), "x_edges": packet.edges[0], "y_edges": packet.edges[1],
               "observed_xy": observed, "observed_front_segments": actual_front[index:index+1],
               "front_segments": line[None], "face_x": np.asarray(line[:, 0].mean()),
               "face_y_bounds": np.sort(line[:, 1]), **geometry.overlays}
    for prefix, fields in zip(PREFIXES, locs, strict=True):
        for arm in (*MAIN_ARMS, *(kind for kind in DIAGNOSTIC if kind in fields)):
            label = f"{prefix}_{arm}"
            mu = rates[arm][index] if arm != MIX else float(MIX_WEIGHTS @ [rates[key][index] for key in PLAN_ARMS])
            if arm == MIX:
                probability = sum(weight * -np.expm1(-rates[key][index] * fields[key])
                                  for weight, key in zip(MIX_WEIGHTS, PLAN_ARMS, strict=True))
            else:
                probability = -np.expm1(-mu * fields[arm])
            payload.update({f"{label}_xy": fields[arm], f"{label}_expected_count": np.asarray(mu), f"{label}_prob_any_xy": probability})
    np.savez_compressed(path, **payload)


def score(out, original_folder, site, coefficients, archive):
    grid_site, geometry, grids, rates = frozen_geometry(archive)
    packet, dropped = score_packet(site, grid_site.edges)
    csv = pd.read_csv(original_folder / "forecast_daily.csv", dtype={"site": str})
    raw, front = add_diagnostics(site, grid_site, geometry, grids, rates, csv)
    eligible = (raw >= 0) & packet.eligible[raw.clip(min=0)]
    matched = eligible & np.isfinite(front).all(axis=(1, 2))
    nominal = csv.loc[csv.arm.eq(NOMINAL)].set_index("date").reindex(grid_site.dates)
    np.testing.assert_array_equal(eligible, nominal.score_eligible.to_numpy())
    np.testing.assert_array_equal(matched, nominal.match_observed_front.to_numpy())
    reference_dates = {p.stem for p in (original_folder / "cases").glob("*.npz")} | {CASES[site.name]}
    examples = set(np.flatnonzero(np.isin(grid_site.dates, list(reference_dates))))
    evaluator = Evaluator(out, threshold_for(site))
    shape_rows = []
    score_days = np.flatnonzero(eligible)
    shapes = set(score_days[np.rint(np.linspace(0, len(score_days) - 1, 25)).astype(int)])
    case_dir = out / "cases"
    case_dir.mkdir(exist_ok=True)
    for index in sorted(set(score_days) | examples):
        selected = (*PLAN_ARMS, *(DIAGNOSTIC if matched[index] else ()))
        fields = [dict(), dict()]
        for arm in selected:
            for model, mass in zip(fields, mass_pair(grids[arm], coefficients, index), strict=True):
                model[arm] = mass
        component_means = np.array([rates[key][index] for key in PLAN_ARMS])
        expected = float(MIX_WEIGHTS @ component_means)
        for prefix, arm_fields in zip(PREFIXES, fields, strict=True):
            arm_fields[MIX] = mixed_mass(arm_fields, component_means)
            for arm in (*MAIN_ARMS, *(DIAGNOSTIC if matched[index] else ())):
                key = f"{prefix}_{arm}"
                mean = expected if arm == MIX else float(rates[arm][index])
                mass = arm_fields[arm]
                if eligible[index] and arm in MAIN_ARMS:
                    evaluator.score(packet, raw[index], key, mass, mean, cohort="all_eligible")
                if matched[index]:
                    evaluator.score(packet, raw[index], key, mass, mean, cohort="matched_front")
                if index in shapes:
                    shape_rows.append({"site": site.name, "date": grid_site.dates[index], "model": key,
                                       **morphology(mass, *grid_site.edges)})
        if index in examples:
            save_case(case_dir / f"{grid_site.dates[index]}.npz", packet, geometry, grid_site, index, raw[index], front, grids, rates, fields)
    result = evaluator.finish(reference="cd_only_plan_nominal")
    pd.DataFrame(shape_rows).to_csv(out / "morphology_sample.csv", index=False)
    previous = pd.read_csv(original_folder / "summary.csv")
    matched_baseline = result[result.model.str.startswith("cd_only_")].copy()
    matched_baseline["model"] = matched_baseline.model.str.removeprefix("cd_only_")
    baseline = previous.merge(matched_baseline, on=["model", "cohort"], suffixes=("_old", "_new"))
    if len(baseline) != len(matched_baseline):
        raise ValueError("Failed to find every frozen geometry cohort in the original scoring archive")
    for metric in ("test_days", "events", "mass_nll", "hit_5", "hit_10"):
        np.testing.assert_allclose(baseline[f"{metric}_old"], baseline[f"{metric}_new"], rtol=1e-7, atol=1e-9)
    return result, dropped


def draw_effects(comparisons, output):
    plt = plot_setup()
    table = comparisons.loc[comparisons.metric.eq("mass_nll") & comparisons.cohort.eq("all_eligible")].copy()
    fig, axs = plt.subplots(1, 2, figsize=(9, 4.6), sharex=True, sharey=True, layout="constrained")
    for ax, schedule, title in zip(axs, MAIN_ARMS, ("名义计划", "多计划混合"), strict=True):
        rows = table.loc[table.schedule.eq(schedule)].reset_index(drop=True)
        position = np.arange(len(rows))
        labels = [f"{face}  {'时间前推' if protocol == 'strict_forward' else '整面留出'}"
                  for face, protocol in zip(rows.site, rows.protocol, strict=True)]
        ax.set_yticks(position, labels)
        ax.axvline(0, color="#697a82", linestyle="--", linewidth=1)
        ax.scatter(rows.delta, position, color="#167488", zorder=3)
        ax.hlines(position, rows.q025, rows.q975, color="#167488", linewidth=1.3)
        ax.set_title(title)
        ax.grid(axis="x", alpha=.23)
        ax.set_xlabel("每震位置 NLL 差（加 A+B − 仅 C+D）")
    axs[0].invert_yaxis()
    fig.suptitle("采前工程冷启动　|　A+B 辅助监督")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def draw_cases(directory):
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from report_plots import area_mask, footprint_edges, ranked_cells

    plt = plot_setup()
    fixed = (("whole_face", "6306"), ("strict_forward", "7304"))
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7), layout="constrained")
    for index, (protocol, face) in enumerate(fixed):
        date = CASES[face]
        path = directory / protocol / face / "cases" / f"{date}.npz"
        with np.load(path, allow_pickle=False) as archive:
            x, y, points = (archive[key] for key in ("x_edges", "y_edges", "observed_xy"))
            area = np.multiply.outer(np.diff(x), np.diff(y))
            fields = [archive[f"{prefix}_{NOMINAL}_xy"] for prefix in PREFIXES]
            densities = [mass / area * 1e6 for mass in fields]
            peak = max(mass.max() for mass in densities)
            common_scale = LogNorm(peak / 1000, peak)
            threshold_kj = float(archive["threshold_j"]) / 1000
            protocol_label = "整面留出" if protocol == "whole_face" else "严格时间前推"
            for ax, field, density, model in zip(axes[index], fields, densities, ("仅 C+D", "C+D 加 A+B 辅助"), strict=True):
                heat = ax.pcolormesh(x, y, density.T, cmap="magma", norm=common_scale, shading="flat")
                high = area_mask(field, area, ranked_cells(field, area))
                ax.add_collection(LineCollection(footprint_edges(high, x, y), colors="#fff0b7", linewidths=.8))
                ax.add_collection(LineCollection(archive["outline_segments"], colors="#a5bac6", linewidths=.8))
                ax.add_collection(LineCollection(archive["front_segments"], colors="#69bcef", linewidths=1.1, linestyles="--"))
                if len(points):
                    ax.scatter(*points.T, facecolor="none", edgecolor="#81ffee", s=22, lw=1.0)
                ax.set(xlim=(x[0], x[-1]), ylim=(y[0], y[-1]), aspect="equal", xlabel="本地 X（m）", ylabel="本地 Y（m）")
                ax.set_title(f"{face} {date} · {protocol_label} · {model}\n≥{threshold_kj:g} kJ，{len(points)} 条评分事件", fontsize=9, loc="left")
            fig.colorbar(heat, ax=axes[index].tolist(), shrink=.74, label="条件位置密度（km⁻²）")
    legend = (Line2D([], [], color="#fff0b7", label="最高密度 5% 面积"),
              Line2D([], [], color="#69bcef", linestyle="--", label="名义计划的 D−2 推进线"),
              Line2D([], [], color="#81ffee", marker="o", markerfacecolor="none", linestyle="none", label="当日真实评分事件"))
    fig.suptitle("同日名义计划风险图　|　A+B 仅参与训练")
    fig.legend(handles=legend, loc="outside lower center", ncols=3, fontsize=9)
    fig.savefig(directory / "auxiliary_matched_maps.png", dpi=180)
    plt.close(fig)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    if args.render_only:
        comparisons = pd.read_csv(args.output / "paired_auxiliary_14d.csv", dtype={"site": str})
        draw_effects(comparisons, args.output / "auxiliary_effects.png")
        draw_cases(args.output)
        return
    sites = load_all()
    source_grids = {name: SpatialGrid(site) for name, site in sites.items()}
    summaries, contrasts = [], []
    for protocol in ("whole_face", "strict_forward"):
        for original in sorted((args.frozen / protocol).glob("*/frozen_forecast.npz")):
            site = sites[original.parent.name]
            out = args.output / protocol / site.name
            out.mkdir(parents=True, exist_ok=True)
            metadata = json.loads((original.parent / "freeze_manifest.json").read_text(encoding="utf-8"))
            masks = fit_masks(sites, site, protocol, metadata)
            with np.load(original, allow_pickle=False) as frozen:
                base = frozen["beta"]
                beta, ab_delta, counts, diagnostics = fit_auxiliary(source_grids, masks, base)
                sources = {name: {**metadata["sources"][name], "threshold_j": threshold_for(name), **count}
                           for name, count in counts.items()}
                (out / "fit.json").write_text(json.dumps({"target": site.name, "protocol": protocol, "sources": sources,
                    "target_threshold_j": threshold_for(site), "exclusive_cutoff": metadata["exclusive_cutoff"],
                    "same_cd_spatial_capacity": len(FEATURES), "minimum_auxiliary_j": MIN_AUX_J,
                    "auxiliary_weight": AUX_WEIGHT, "auxiliary_offset_ridge": HEAD_RIDGE, "fit": diagnostics,
                    "predictors": "Frozen issue-time engineering only. Dated donor catalogue location labels used for training. No target catalogue in predictors or model selection.",
                    "model": "Same C+D head both arms; donor-only A+B score X(beta+delta), discarded at prediction; auxiliary loss averaged separately by marks.",
                    "frozen_input_archive": str(original.resolve()),
                    "cd_only_beta": base.tolist(), "ab_aux_beta": beta.tolist(), "ab_head_delta": ab_delta.tolist()}, indent=2) + "\n", encoding="utf-8")
                result, dropped = score(out, original.parent, site, (base, beta), frozen)
            summaries.append(result.assign(protocol=protocol, events_outside_fixed_grid=dropped))
            pairing = pd.read_csv(out / "paired_14d.csv", dtype={"site": str})
            for schedule in (*MAIN_ARMS, *DIAGNOSTIC):
                values = pairing.loc[
                    pairing.reference.eq(f"cd_only_{schedule}") & pairing.comparison.eq(f"ab_aux_{schedule}")]
                contrasts.append(values.assign(protocol=protocol, schedule=schedule))
            print(f"{protocol} {site.name}: donor C+D={sum(x['cd'] for x in counts.values())}, A+B={sum(x['ab'] for x in counts.values())}; tested={result.events.iloc[0]}", flush=True)
    if len(summaries) != 6:
        raise ValueError(f"Expected six matching cold-start folds; found {len(summaries)}")
    pd.concat(summaries, ignore_index=True).to_csv(args.output / "all_summary.csv", index=False)
    comparisons = pd.concat(contrasts, ignore_index=True)
    comparisons.to_csv(args.output / "paired_auxiliary_14d.csv", index=False)
    draw_effects(comparisons, args.output / "auxiliary_effects.png")
    draw_cases(args.output)


if __name__ == "__main__":
    main()
