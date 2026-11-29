"""比较致密卷积、支持度归一化部分卷积和20 m聚合格网。"""
import copy
import csv
import json
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset import CATALOG, GRID, START, chronological_split, daily_counts
from train_e2e import (load_advance, make_loader, metrics, seed_all, train_one,
                       write_csv)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "sparse_results"


def aggregate_grid(daily, factor=4):
    """按边界内相邻格求和；末端不足 factor 个格时保留，不向域外补事件。"""
    y_starts = np.arange(0, daily.shape[1], factor)
    x_starts = np.arange(0, daily.shape[2], factor)
    return np.add.reduceat(np.add.reduceat(daily, y_starts, axis=1), x_starts, axis=2)


def infer_spatial(model, daily, indices, advance, seed, batch, device):
    loader = make_loader(daily, indices, False, seed, batch)
    rows, observed_grids, expected_grids = [], [], []
    model.eval()
    with torch.no_grad():
        for sequence, observed, days in loader:
            sequence, observed = sequence.to(device), observed.to(device)
            condition = torch.as_tensor(advance[days], device=device)
            rate, log_position = model(sequence, condition if model.use_advance else None)
            probability = log_position.exp()
            expected = rate[:, None, None, None] * probability
            count = observed.flatten(1).sum(1)
            position_nll = -(observed * log_position).flatten(1).sum(1)
            count_nll = rate - count * rate.log()
            for j, day_index in enumerate(days.tolist()):
                rows.append(dict(day_index=day_index, observed=float(count[j]),
                                 predicted=float(rate[j]), count_nll=float(count_nll[j]),
                                 position_nll=float(position_nll[j])))
                observed_grids.append(observed[j, 0].cpu().numpy())
                expected_grids.append(expected[j, 0].cpu().numpy())
    order = np.argsort([r["day_index"] for r in rows])
    return ([rows[i] for i in order], np.asarray(observed_grids)[order],
            np.asarray(expected_grids)[order])


def sparsity_audit(daily):
    splits = chronological_split()
    audit = {"grid_shape_5m": list(daily.shape[1:]), "total_cells_5m": int(np.prod(daily.shape[1:]))}
    for split, indices in splits.items():
        frames = []
        for day in indices:
            for start in range(day-9, day-2):
                frames.append(daily[start:start+3].sum(0))
        frames = np.asarray(frames)
        positive = (frames > 0).sum((1, 2))
        targets = daily[indices]
        audit[split] = {
            "frame_nonzero_fraction_mean": float((positive/np.prod(daily.shape[1:])).mean()),
            "frame_nonzero_cells_median": float(np.median(positive)),
            "frame_nonzero_cells_max": int(positive.max()),
            "zero_frames": int((positive == 0).sum()),
            "frames": int(len(frames)),
            "target_nonzero_fraction": float((targets > 0).mean()),
        }
    return audit


def plot_comparison(path, model_name, variant, records, observed, expected, extent):
    dates = [START + timedelta(days=r["day_index"]) for r in records]
    actual_map, predicted_map = observed.sum(0), expected.sum(0)
    fig = plt.figure(figsize=(13.5, 7.6), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.25))
    curve = fig.add_subplot(grid[0, :])
    truth = fig.add_subplot(grid[1, 0]); prediction = fig.add_subplot(grid[1, 1])
    curve.plot(dates, [r["observed"] for r in records], "ko-", lw=1, ms=3, label="Observed label")
    curve.plot(dates, [r["predicted"] for r in records], color="#d26927", lw=2, label="Predicted count")
    curve.set(ylabel="Events / day", title=f"{model_name} | {variant} | seed 42")
    curve.xaxis.set_major_locator(mdates.DayLocator(interval=4)); curve.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    curve.grid(alpha=.2); curve.legend(frameon=False)
    vmax = max(float(actual_map.max()), float(predicted_map.max()), 1e-6)
    image1 = truth.imshow(actual_map, origin="lower", extent=extent, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
    prediction.imshow(predicted_map, origin="lower", extent=extent, aspect="auto", cmap="magma", vmin=0, vmax=vmax)
    truth.set(title=f"Observed cumulative label (total={actual_map.sum():.0f})", xlabel="X (m)", ylabel="Y (m)")
    prediction.set(title=f"Predicted cumulative expectation (total={predicted_map.sum():.1f})", xlabel="X (m)", ylabel="Y (m)")
    fig.colorbar(image1, ax=[truth, prediction], label="Cumulative events / cell")
    fig.savefig(path, dpi=180); plt.close(fig)


def run(seeds=(42, 43, 44), epochs=20, hidden=4, batch=4):
    OUT.mkdir(exist_ok=True)
    daily5, x_edges, y_edges, _, _ = daily_counts(CATALOG, GRID)
    daily20 = aggregate_grid(daily5, 4)
    if int(daily20.sum()) != int(daily5.sum()):
        raise AssertionError("粗格网聚合必须严格守恒事件数")
    advance, _ = load_advance(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    configs = {
        "dense_5m": (daily5, "dense"),
        "partial_5m": (daily5, "partial"),
        "dense_20m": (daily20, "dense"),
    }
    metric_rows, daily_rows, selection = [], [], {}
    for model_name, (daily, spatial_mode) in configs.items():
        for conditioned in (False, True):
            variant = "with_advance" if conditioned else "without_advance"
            for seed in seeds:
                model, history, selected_epoch = train_one(
                    daily, advance, seed, conditioned, device, epochs, hidden, batch,
                    spatial_weight=.1, spatial_mode=spatial_mode)
                key = f"{model_name}__{variant}__seed{seed}"
                selection[key] = {"selected_epoch": selected_epoch, "history": history}
                torch.save({"state_dict": model.state_dict(), "model_name": model_name,
                            "variant": variant, "seed": seed, "hidden": hidden}, OUT/f"{key}.pt")
                for split, indices in chronological_split().items():
                    records, observed, expected = infer_spatial(
                        model, daily, indices, advance, seed, batch, device)
                    row = metrics(records, "D_original_May01_0m", variant, seed, split)
                    row = {"model": model_name, **row}; metric_rows.append(row)
                    if split == "test":
                        for record in records:
                            daily_rows.append({"model": model_name, "variant": variant,
                                               "seed": seed, **record})
                        if seed == 42:
                            extent = [float(x_edges[0]), float(x_edges[-1]),
                                      float(y_edges[0]), float(y_edges[-1])]
                            plot_comparison(OUT/f"{model_name}__{variant}.png", model_name,
                                            variant, records, observed, expected, extent)
                print(key, "selected_epoch", selected_epoch, flush=True)
    write_csv(OUT/"metrics.csv", metric_rows); write_csv(OUT/"test_daily.csv", daily_rows)
    (OUT/"selection.json").write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8")
    audit = sparsity_audit(daily5)
    audit.update({"grid_shape_20m": list(daily20.shape[1:]),
                  "aggregation_factor": 4, "event_count_preserved": int(daily20.sum())})
    (OUT/"sparsity_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()