"""Explore one validation-selected probability mixture of 1208 KDE and XYZ."""

from concurrent.futures import ThreadPoolExecutor
import time

import numpy as np
import torch

import run_kde_matched_ablation as comparison
from run_kde_matched_ablation import pilot
from catalog import read_csv, read_json, sha256
from spatial_pilot_metrics import paired_deltas, summarize_metrics


OUT = pilot.ROOT / "results/new6_kde_xyz_fusion_v1"
SOURCE = comparison.OUT / "event_metrics.csv"
LABEL = "KDE_XYZ_mix"
WEIGHTS = tuple(i / 20 for i in range(21))


def score_candidates(source_rows):
    val = [row for row in source_rows if row["split"] == "validation" and row["view"] == "XYZ"]
    kde = {row["event_id"]: float(row["density_nll"]) for row in val if row["arm"] == comparison.BASELINE}
    model = [row for row in val if row["arm"] == comparison.PRIMARY_MODEL]
    if len(kde) != 56 or len(model) != 56 * len(pilot.SEEDS):
        raise ValueError("Fusion selection requires the frozen validation event set")
    q_kde = np.exp([-kde[row["event_id"]] for row in model])
    q_xyz = np.exp([-float(row["density_nll"]) for row in model])
    candidates = [{"xyz_weight": w, "xyz_density_nll": float(-np.log((1 - w) * q_kde + w * q_xyz).mean())}
                  for w in WEIGHTS]
    picked = min(candidates, key=lambda row: (row["xyz_density_nll"], row["xyz_weight"]))
    pilot.write_csv(OUT / "validation_candidates.csv", candidates)
    pilot.write_json(OUT / "selection.json", {
        **picked, "selection_split": "validation", "validation_events": 56, "seed_runs": len(pilot.SEEDS),
        "objective": "min XYZ density NLL, event-weighted then averaged over three seeds",
        "evaluation_used_for_selection": False, "scope": "exploratory mixture after matched KDE comparison",
        "source_event_metrics_sha256": sha256(SOURCE),
    })
    return picked


def evaluate_mix(data, days, kernel, weight, models, inputs, device):
    scores = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        pending = []
        for number, day in enumerate(days, start=1):
            axes = comparison.kernel_axes(comparison.historical_xyz(data, day, kernel.group), data.edges, kernel)
            kde = comparison.dense_log_mass(axes, data.shape, device)
            np.exp(kde, out=kde)
            kde *= 1 - weight
            for seed, model in models.items():
                xyz = np.exp(inputs.predict(model, comparison.PRIMARY_MODEL, day), dtype=np.float64)
                xyz *= weight
                xyz += kde
                np.log(xyz, out=xyz)
                pending.append(executor.submit(comparison.score_field, xyz, data, day, LABEL, seed))
                if len(pending) >= 3:
                    scores.extend(pending.pop(0).result())
            if number == 1 or number % 10 == 0 or number == len(days):
                print(f"{number}/{len(days)} evaluation event days submitted", flush=True)
        for future in pending:
            scores.extend(future.result())
    return scores


def parse_stored_metrics(row):
    return {
        key: (value == "True") if key.startswith("hit_") else
        float(value) if key.startswith("distance_") or key == "density_nll" else
        int(value) if key in ("source_row", "seed") and value.isdecimal() else value
        for key, value in row.items()
    }


def check_density_identity(mixed, original, weight):
    scores = {(row["arm"], row["event_id"], row["view"], row["seed"]): row["density_nll"] for row in original}
    errors = []
    for row in mixed:
        event_id, view, seed = row["event_id"], row["view"], row["seed"]
        kde = scores[(comparison.BASELINE, event_id, view, "baseline")]
        xyz = scores[(comparison.PRIMARY_MODEL, event_id, view, seed)]
        expected = -np.logaddexp(np.log1p(-weight) - kde, np.log(weight) - xyz)
        errors.append(abs(row["density_nll"] - expected))
    error = float(max(errors))
    if error > 1e-5:
        raise ValueError(f"Dense fusion violates the probability mixture identity: {error}")
    return error


def main():
    started = time.perf_counter()
    with pilot.exclusive_run(OUT):
        source_rows = list(read_csv(SOURCE))
        picked = score_candidates(source_rows)
        weight = picked["xyz_weight"]
        print(f"Frozen validation XYZ weight {weight:.2f}, NLL {picked['xyz_density_nll']:.6f}", flush=True)
        if weight in (0, 1):
            pilot.write_json(OUT / "completion.json", {"status": "endpoint_selected", "new_candidate": False})
            return
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        device = torch.device("cuda")
        data = pilot.load_spatial_pilot(pilot.ROOT)
        positives, _ = pilot.cohorts(data)
        protocol_hash = read_json(pilot.OUT / "protocol.json")["sha256"]
        checkpoint_paths = {seed: pilot.checkpoint(pilot.OUT, f"XYZ_seed{seed}", "best") for seed in pilot.SEEDS}
        models = comparison.frozen_models(checkpoint_paths, protocol_hash, device)
        kernel = comparison.Kernel(**read_json(comparison.OUT / "selection.json")["selected"])
        mixed = evaluate_mix(data, positives["evaluation"], kernel, weight, models, pilot.ModelInputs(data, device), device)
        if len(mixed) != 105 * len(pilot.SEEDS) * 4:
            raise ValueError(f"Expected 1260 mixed evaluation records, got {len(mixed)}")
        pilot.write_csv(OUT / "event_metrics.csv", mixed)
        original = [parse_stored_metrics(row) for row in source_rows if row["split"] == "evaluation"]
        density_error = check_density_identity(mixed, original, weight)
        summary = summarize_metrics([*original, *mixed], group_by=("split", "arm", "view"))
        for row in summary:
            row["events"] //= 1 if row["arm"] == comparison.BASELINE else len(pilot.SEEDS)
        pilot.write_csv(OUT / "metrics.csv", summary)
        pairing_rows = [row for row in [*original, *mixed] if row["arm"] != comparison.BASELINE]
        pairing_rows.extend({**row, "seed": seed} for row in original if row["arm"] == comparison.BASELINE for seed in pilot.SEEDS)
        pairs = paired_deltas(pairing_rows, LABEL, comparison.BASELINE, bootstrap_reps=2000)
        pairs.extend(paired_deltas(pairing_rows, LABEL, comparison.PRIMARY_MODEL, bootstrap_reps=2000))
        pilot.write_csv(OUT / "paired_deltas.csv", pairs)
        comparison.plot_budget(summary, kernel, output=OUT, mix_label=LABEL)
        xyz = {row["arm"]: row for row in summary if row["view"] == "XYZ"}
        pair, = [row for row in pairs if row["view"] == "XYZ" and row["right_arm"] == comparison.BASELINE]
        result = [
            "# 石拉乌素1208 概率场融合探索", "",
            f"按3月56个验证事件冻结三视图权重{weight:.2f}，KDE权重{1 - weight:.2f}。"
            "各随机种子的三视图概率场分别混合，同一KDE场由该工作面验证期挑选带宽。", "",
            "| 方案 | 三维密度NLL | 1%体积覆盖 | 5%体积覆盖 | 5%平均距离（m） |",
            "|---|---:|---:|---:|---:|",
        ]
        for arm, name in ((comparison.BASELINE, "历史KDE"), (comparison.PRIMARY_MODEL, "三视图"), (LABEL, "固定权重融合")):
            row = xyz[arm]
            result.append(f"| {name} | {row['density_nll']:.4f} | {row['hit_1']:.2%} | {row['hit_5']:.2%} | {row['distance_5_m']:.3f} |")
        result.extend(["", f"混合相对KDE的配对密度NLL差为{pair['delta_density_nll']:+.4f}。"
                       f"四个月月块重抽95%区间[{pair['delta_density_nll_ci95_low']:+.4f}，{pair['delta_density_nll_ci95_high']:+.4f}]。",
                       "本试验作为强基线对照后的探索性补充。模型权重保持冻结，混合比例和带宽均由验证期选定。"])
        (OUT / "阶段小结.md").write_text("\n".join(result) + "\n", encoding="utf-8")
        pilot.write_json(OUT / "completion.json", {
            "status": "completed", "models_trained": 0, "rows": len(mixed), "evaluation_events": 105,
            "dense_and_analytic_max_abs_nll_error": density_error,
            "elapsed_seconds": time.perf_counter() - started,
        })


if __name__ == "__main__":
    main()
