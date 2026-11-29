"""Compare frozen 1208 XYZ with validation-selected causal historical KDE."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
import torch

import run_spatial_pilot as pilot
from catalog import read_csv, read_json, sha256
from spatial_pilot_metrics import evaluate_log_mass, paired_deltas, summarize_metrics


OUT = pilot.ROOT / "results/new6_kde_matched_ablation_v1"
PRIMARY_MODEL = "XYZ"
BASELINE = "KDE"
SPLITS = ("validation", "evaluation")
BUDGETS = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20)
BACKGROUND = 1e-4
CASE_DAY = "2023-04-01"


@dataclass(frozen=True, order=True)
class Kernel:
    group: str
    sigma_xy_m: int
    sigma_z_m: int


CANDIDATES = tuple(
    Kernel(group, xy, z)
    for group in ("AB", "CD")
    for xy in (20, 40, 80, 160)
    for z in (5, 10, 20, 40, 80)
)


def historical_xyz(data, day, group):
    points = []
    for source_day in data.days[day].history_days:
        catalog = data.catalog_days[source_day]
        high = catalog.bands >= 2
        points.append(catalog.xyz_m[high if group == "CD" else ~high])
    return np.concatenate(points, axis=0)


def kernel_axes(points, edges, kernel):
    masses = []
    for axis, sigma in zip("XYZ", (kernel.sigma_xy_m, kernel.sigma_xy_m, kernel.sigma_z_m), strict=True):
        scaled = (edges[axis][None, :] - points[:, "XYZ".index(axis), None]) / sigma
        lower, upper = scaled[:, :-1], scaled[:, 1:]
        # Use the survival-function difference in the positive tail.
        masses.append(np.where(lower > 0, ndtr(-lower) - ndtr(-upper), ndtr(upper) - ndtr(lower)))
    return tuple(reversed(masses))


def domain_mass(axes):
    return float(np.prod([axis.sum(axis=1) for axis in axes], axis=0).sum())


def event_mass(axes, indices, cells):
    if len(axes[0]) == 0:
        return np.full(len(indices), 1.0 / cells)
    inside = np.prod([axis[:, indices[:, i]] for i, axis in enumerate(axes)], axis=0).sum(axis=0)
    return (1 - BACKGROUND) * inside / domain_mass(axes) + BACKGROUND / cells


def dense_log_mass(axes, shape, device):
    cells = math.prod(shape)
    if len(axes[0]) == 0:
        return np.full(shape, -math.log(cells), dtype=np.float64)
    z, y, x = [torch.as_tensor(a, device=device) for a in axes]
    grid = torch.zeros((shape[0], shape[1] * shape[2]), device=device, dtype=torch.float64)
    for chunk in zip(z.split(32), y.split(32), x.split(32), strict=True):
        z_part, y_part, x_part = chunk
        xy = (y_part[:, :, None] * x_part[:, None, :]).flatten(1)
        grid.addmm_(z_part.T, xy)
    grid.mul_((1 - BACKGROUND) / domain_mass(axes)).add_(BACKGROUND / cells)
    return grid.log_().view(shape).cpu().numpy()


def select_kernel(data, days):
    scores = {candidate: 0.0 for candidate in CANDIDATES}
    fallback = {group: 0 for group in ("AB", "CD")}
    event_count = sum(data.days[day].n_cd for day in days)
    cell_count = math.prod(data.shape)
    cell_volume = data.config["grid"]["cell_m"] ** 3
    if event_count != 56 or any(data.days[day].split != "validation" for day in days):
        raise ValueError("KDE selection requires exactly the frozen 56 validation events")
    for day in days:
        histories = {group: historical_xyz(data, day, group) for group in fallback}
        for group, points in histories.items():
            fallback[group] += len(points) == 0
        for candidate in CANDIDATES:
            axes = kernel_axes(histories[candidate.group], data.edges, candidate)
            mass = event_mass(axes, data.days[day].cd_zyx, cell_count)
            scores[candidate] -= float(np.log(mass / cell_volume).sum())
    ordered = sorted(scores, key=lambda candidate: (scores[candidate], candidate))
    selected = ordered[0]
    pilot.write_csv(OUT / "validation_candidates.csv", [
        {
            **asdict(candidate), "validation_events": event_count,
            "fallback_days": fallback[candidate.group],
            "xyz_density_nll": scores[candidate] / event_count,
            "selected": candidate == selected,
        }
        for candidate in ordered
    ])
    pilot.write_json(OUT / "selection.json", {
        "split": "validation", "events": event_count, "event_days": len(days),
        "criterion": "minimum event-weighted XYZ density NLL; ties by group, sigma_xy_m, sigma_z_m",
        "candidate_count": len(ordered), "selected": asdict(selected),
        "xyz_density_nll": scores[selected] / event_count, "evaluation_used_for_selection": False,
    })
    print(f"KDE selection frozen: {selected}; validation density NLL {scores[selected] / event_count:.6f}", flush=True)
    return selected


def save_case(log_mass, data):
    destination = OUT / f"frozen_case_{CASE_DAY}_XYZ_seed42.npz"
    if destination.exists():
        with np.load(destination) as stored:
            if not np.array_equal(stored["log_mass"], log_mass):
                raise ValueError("Previously exported software case differs from frozen replay")
            for axis in "XYZ":
                if not np.array_equal(stored[f"{axis.lower()}_edges"], data.edges[axis]):
                    raise ValueError("Previously exported software case has different axes")
        return
    with destination.with_suffix(".npz.tmp").open("wb") as output:
        np.savez(output, log_mass=log_mass, **{f"{axis.lower()}_edges": data.edges[axis] for axis in "XYZ"})
    destination.with_suffix(".npz.tmp").replace(destination)


def score_field(log_mass, data, day, arm, seed):
    target = data.days[day]
    origin = tuple(float(data.edges[axis][0]) for axis in "XYZ")
    source_rows = dict(zip(target.cd_event_ids, target.cd_source_rows, strict=True))
    return [
        {"arm": arm, "seed": seed, "split": target.split, "date": day,
         "source_row": int(source_rows[score["event_id"]]), **score}
        for score in evaluate_log_mass(
            log_mass, target.cd_xyz_m, target.cd_zyx, target.cd_event_ids,
            origin_xyz=origin, cell_m=data.config["grid"]["cell_m"], budgets=BUDGETS,
        )
    ]


def reference_rows():
    source = pilot.OUT / "evaluation/event_metrics.csv"
    return {
        (row["split"], row["date"], row["event_id"], row["view"], int(row["seed"])): row
        for row in read_csv(source) if row["arm"] == PRIMARY_MODEL
    }


def check_replay(rows):
    references = reference_rows()
    largest = {"density_nll": 0.0, "distance_5_m": 0.0, "distance_10_m": 0.0}
    count = 0
    for row in rows:
        if row["arm"] != PRIMARY_MODEL:
            continue
        key = tuple(row[field] for field in ("split", "date", "event_id", "view", "seed"))
        reference = references.pop(key)
        if any(value != (reference[key] == "True") for key, value in row.items() if key in ("hit_5", "hit_10")):
            raise ValueError(f"Replay changed 5% or 10% hit for {key}")
        for field in largest:
            largest[field] = max(largest[field], abs(row[field] - float(reference[field])))
        count += 1
    if references or count != (56 + 105) * 4 * len(pilot.SEEDS) or max(largest.values()) > 5e-6:
        raise ValueError(f"Replay disagrees with frozen reference: {len(references)=}, {count=}, {largest=}")
    return {"matched_event_view_seed_rows": count, "maximum_absolute_difference": largest}


def replay(data, positives, candidate, models, inputs, device):
    rows = []
    max_dense_error = 0.0
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = []
        for split in SPLITS:
            for number, day in enumerate(positives[split], start=1):
                for seed, model in models.items():
                    log_mass = inputs.predict(model, PRIMARY_MODEL, day)
                    if day == CASE_DAY and seed == 42:
                        save_case(log_mass, data)
                    pending.append(executor.submit(score_field, log_mass, data, day, PRIMARY_MODEL, seed))
                    if len(pending) >= 3:
                        rows.extend(pending.pop(0).result())
                axes = kernel_axes(historical_xyz(data, day, candidate.group), data.edges, candidate)
                log_mass = dense_log_mass(axes, data.shape, device)
                points = data.days[day].cd_zyx
                sparse = event_mass(axes, points, math.prod(data.shape))
                max_dense_error = max(max_dense_error, float(np.max(np.abs(np.exp(log_mass[tuple(points.T)]) - sparse))))
                pending.append(executor.submit(score_field, log_mass, data, day, BASELINE, "baseline"))
                if len(pending) >= 3:
                    rows.extend(pending.pop(0).result())
                if number == 1 or number % 10 == 0 or number == len(positives[split]):
                    print(f"{split}: {number}/{len(positives[split])} event days submitted", flush=True)
        for result in pending:
            rows.extend(result.result())
    if max_dense_error > 1e-12:
        raise ValueError(f"KDE analytic and dense cell masses differ by {max_dense_error}")
    expected_rows = (56 + 105) * 4 * (len(pilot.SEEDS) + 1)
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(rows)}")
    return rows, max_dense_error


def plot_budget(summary, candidate, *, output=OUT, mix_label=None):
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    figure, panels = plt.subplots(1, 2, figsize=(7.7, 3.35), layout="constrained")
    styles = {
        PRIMARY_MODEL: ("三视图模型（3种子平均）", "#096d77", "o", "-"),
        BASELINE: (f"历史{candidate.group[0]}+{candidate.group[1]}三维KDE", "#b45c2b", "s", "--"),
    }
    if mix_label:
        styles[mix_label] = ("固定权重融合（3种子平均）", "#65548c", "D", "-.")
    x = [round(budget * 100, 3) for budget in BUDGETS]
    for a, metric, title, ylabel, scale in (
        (panels[0], "hit", "(a) 三维事件覆盖", "事件覆盖率（%）", 100),
        (panels[1], "distance", "(b) 三维定位距离", "全事件平均距离（m）", 1),
    ):
        for model, (label, color, marker, style) in styles.items():
            row, = [r for r in summary if r["split"] == "evaluation" and r["view"] == "XYZ" and r["arm"] == model]
            keys = [format(b * 100, ".12g").replace(".", "_") for b in BUDGETS]
            values = [row[f"hit_{k}" if metric == "hit" else f"distance_{k}_m"] * scale for k in keys]
            a.plot(x, values, marker=marker, color=color, linestyle=style, label=label,
                   linewidth=1.85, markersize=4)
        a.set_xticks(x, labels=[f"{b:g}" for b in x])
        a.set_xlabel("名义体积预算（%）")
        a.set_title(title, loc="left")
        a.set_ylabel(ylabel)
        a.grid(axis="y", color="#dae4ed", linewidth=0.8)
        a.spines[["right", "top"]].set_visible(False)
    panels[0].set_ylim(0, 105)
    panels[1].set_ylim(bottom=0)
    panels[1].legend(frameon=False, fontsize=8)
    figure.savefig(output / "budget_xyz.png", dpi=270)
    figure.savefig(output / "budget_xyz.pdf")
    plt.close(figure)


def write_report(summary, pairs, candidate):
    rows = [r for r in summary if r["split"] == "evaluation" and r["view"] == "XYZ"]
    pair, = [r for r in pairs if r["split"] == "evaluation" and r["view"] == "XYZ"]
    report = [
        "# 石拉乌素1208 三视图模型与历史三维KDE", "",
        f"验证期56条目标事件选定{candidate.group[0]}+{candidate.group[1]}历史组，水平带宽{candidate.sigma_xy_m} m，垂向带宽{candidate.sigma_z_m} m。",
        "候选仅使用目标日前9个自然日，以真实5 m网格的高斯CDF积分分配概率质量。核密度在域内归一，叠加0.01%均匀背景。",
        "2023年4至7月留后120个合格日共105个定位事件，均为C级。三视图为1208本地训练的独立冻结模型，报告3个种子的指标均值。", "",
        "| 方案 | 密度NLL | 1%覆盖 | 2.5%覆盖 | 5%覆盖 | 10%覆盖 | 15%覆盖 | 20%覆盖 | 5%均距（m） |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        label = {PRIMARY_MODEL: "三视图", BASELINE: "历史KDE"}[row["arm"]]
        coverage = " | ".join(f"{row[k]:.2%}" for k in ("hit_1", "hit_2_5", "hit_5", "hit_10", "hit_15", "hit_20"))
        report.append(f"| {label} | {row['density_nll']:.4f} | {coverage} | {row['distance_5_m']:.3f} |")
    report += [
        "", f"三视图相对KDE的三维密度NLL配对差为{pair['delta_density_nll']:+.4f}，"
        f"按4个月整块重抽的95%区间为[{pair['delta_density_nll_ci95_low']:+.4f}，{pair['delta_density_nll_ci95_high']:+.4f}]。",
        "月块区间只反映该留后时段的波动。5%和10%的冻结三视图命中、距离已逐事件与原试验复核。",
        "使用1208描述性长方体域，K47与SOS垂向联测仍待核。预算为同一等体积网格内名义比例，距离为实测点到选中单元并集的最短距离。",
    ]
    (OUT / "阶段小结.md").write_text("\n".join(report) + "\n", encoding="utf-8")


def frozen_models(checkpoint_paths, protocol_hash, device):
    models = {}
    for seed, path in checkpoint_paths.items():
        weights = torch.load(path, map_location="cpu", weights_only=True)
        if (weights["arm"], weights["seed"], weights["protocol_hash"]) != (PRIMARY_MODEL, seed, protocol_hash):
            raise ValueError(f"Checkpoint metadata disagrees with source protocol: {path}")
        model, _ = pilot.initialize(PRIMARY_MODEL, seed, device)
        model.load_state_dict(weights["model"])
        models[seed] = model.eval()
    return models


def main():
    started = time.perf_counter()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Replay requires the original BF16 CUDA inference path")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    data = pilot.load_spatial_pilot(pilot.ROOT)
    positives, sizes = pilot.cohorts(data)
    original_protocol = read_json(pilot.OUT / "protocol.json")
    if sizes != original_protocol["split_sizes"]:
        raise ValueError(f"Frozen source cohort changed: {sizes}")
    checkpoint_paths = {seed: pilot.checkpoint(pilot.OUT, f"XYZ_seed{seed}", "best") for seed in pilot.SEEDS}
    device = torch.device("cuda")
    with pilot.exclusive_run(OUT):
        pilot.write_json(OUT / "protocol.json", {
            "source_pilot_protocol_sha256": original_protocol["sha256"],
            "source_hashes": original_protocol["source_hashes"],
            "checkpoints_sha256": {str(seed): sha256(path) for seed, path in checkpoint_paths.items()},
            "split_sizes": sizes, "budgets": BUDGETS, "kde_candidates": [asdict(k) for k in CANDIDATES],
            "uniform_background": BACKGROUND, "history_offsets_days": list(range(-9, 0)),
            "kde_selection": "min validation XYZ density NLL, no fitting on evaluation",
            "budget_ties": "equal 5 m cubes; floor(number of cells × budget), ties resolved by index",
            "seed_summary": "arithmetic mean of metrics from each frozen model, not ensemble field",
        })
        candidate = select_kernel(data, positives["validation"])
        models = frozen_models(checkpoint_paths, original_protocol["sha256"], device)
        rows, dense_error = replay(data, positives, candidate, models, pilot.ModelInputs(data, device), device)
        replay_check = check_replay(rows)
        summary = summarize_metrics(rows, group_by=("split", "arm", "view"))
        for row in summary:
            row["events"] //= len(pilot.SEEDS) if row["arm"] == PRIMARY_MODEL else 1
        paired_input = [r for r in rows if r["arm"] == PRIMARY_MODEL]
        paired_input.extend({**row, "seed": seed} for row in rows if row["arm"] == BASELINE for seed in pilot.SEEDS)
        pairs = paired_deltas(paired_input, PRIMARY_MODEL, BASELINE, bootstrap_reps=2000)
        pilot.write_csv(OUT / "event_metrics.csv", rows)
        pilot.write_csv(OUT / "metrics_by_seed.csv", summarize_metrics(rows))
        pilot.write_csv(OUT / "metrics.csv", summary)
        pilot.write_csv(OUT / "paired_deltas.csv", pairs)
        plot_budget(summary, candidate)
        write_report(summary, pairs, candidate)
        pilot.write_json(OUT / "completion.json", {
            "status": "completed", "models_trained": 0, "rows": len(rows),
            "dense_and_analytic_max_abs_error": dense_error, "replay_check": replay_check,
            "elapsed_seconds": time.perf_counter() - started,
        })


if __name__ == "__main__":
    main()
