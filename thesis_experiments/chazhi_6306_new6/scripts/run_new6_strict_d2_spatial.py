"""Train paired spatial models from scratch, using only data through D−2."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from run_new6_t_gap_training import (
    GapDecoder, ROOT, atomic_csv, atomic_json, atomic_torch, selected_row, sha,
    targets,
)

from mining_features import build as mining_history
from migrated_runtime import MigratedTriViewModel, static
from run_new6_kde_matched_ablation import (
    CANDIDATES, CANONICAL, EVENTS, catalog_by_date, cell_mass_at_events, dense_mass,
    kernel_axes, read_csv,
)
from run_new6_t_gap_evaluation import evaluation_days
from triview_joint_field import GridGeometry, event_loss_terms
from vertical_mining_ablation import borehole170_proxy, load_borehole170_layers
from vertical_projection_baseline import VerticalProjectionModel, load_projection_data
from xy_clean_legacy_protocol import XYModel, load_history_data


OUT = ROOT / "results" / "strict_d2_spatial_20261204"
REFERENCE = ROOT / "data" / "reference" / "production_daily.csv"
CALIBRATION = ROOT.parent / "chazhi_6306_new4/data/reference/mining_monthly_calibration.csv"
OUTLINES = ROOT.parent / "chazhi_6306_new2/stage05_domain/outputs/engineering_reference_polygons.geojson"
VIEW_SELECTION = ROOT / "results/new6_t_gap_ablation_v1/metrics_by_seed.csv"
PROFILE = ROOT / "stratified_count_reconstruction/profile_excerpt.csv"
ARMS = {"three_view": ("xy", "xz", "yz"), "xy_yz": ("xy", "yz")}
VIEWS = ("xy", "xz", "yz")
SEEDS = (42, 43, 44)
BUDGETS = (0.01, 0.05)
MAX_EPOCHS = 36
PATIENCE = 8
EFFECTIVE_DAYS = 8
CHUNK = 15
MIN_DELTA = 1e-7


def normalize_history(data):
    raw = np.stack(
        [np.log1p(data.counts[:, :2].sum(1)), np.log1p(data.counts[:, 2:].sum(1))],
        axis=1,
    ).astype(np.float32)
    training = raw[data.splits["train"]]
    mean = training.mean(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    scale = training.std(axis=(0, 2, 3), dtype=np.float64).astype(np.float32)
    assert np.all(scale > 0)
    raw -= mean[None, :, None, None]
    raw /= scale[None, :, None, None]
    return raw.astype(np.float16), {"mean": mean.tolist(), "std": scale.tolist()}


def make_context():
    frames, audit = {}, {}
    xy = load_history_data()
    vertical = {}
    for name in VIEWS:
        data = xy if name == "xy" else load_projection_data(name.upper())
        np.testing.assert_array_equal(xy.days, data.days)
        frames[name], audit[name] = normalize_history(data)
        if name == "xz":
            vertical["z"] = data.z_edges
    geometry = GridGeometry(xy.x_edges, xy.y_edges, vertical["z"])
    geology = borehole170_proxy(geometry.z_edges, np.array([0., 1.]), load_borehole170_layers())[:, :, 0]
    summaries, trace, meta = mining_history(xy.days, xy.splits["train"], REFERENCE)
    production = {row["source_day"]: row for row in read_csv(REFERENCE)}
    calibration = [row for row in read_csv(CALIBRATION) if row["source_day"] <= "2021-12-31"]
    assert len(calibration) and max(row["source_day"] for row in calibration) <= "2021-12-31"
    offset = float(np.median([float(row["offset_m"]) for row in calibration]))
    outlines = json.loads(OUTLINES.read_text(encoding="utf-8"))
    polygon = next(p for p in outlines["features"] if p["properties"]["id"] == "6306_reference")
    ys = np.array(polygon["geometry"]["coordinates"][0])[:, 1]
    middle = float((ys.min() + ys.max()) / 2)
    return {
        "xy": xy, "frames": frames, "geo": geometry, "gz": geology,
        "production": production, "summaries": summaries, "trace": trace,
        "q95": meta["q95_train_advance_m"], "offset": offset, "middle": middle,
    }, {"normalization": audit, "offset_m": offset, "offset_anchor_days": [r["source_day"] for r in calibration],
        "fixed_transverse_midpoint_m": middle, "mining": meta}


def input_days(day):
    assert day >= 10
    return slice(day - 10, day - 1), day - 2


def mining_image(context, day, report):
    geometry = context["geo"]
    x = (geometry.x_edges[1:] + geometry.x_edges[:-1]) / 2
    y = (geometry.y_edges[1:] + geometry.y_edges[:-1]) / 2
    y, x = np.meshgrid(y, x, indexing="ij")
    condition = np.zeros((20, *x.shape), np.float16)
    if report.get("chainage_valid") == "1":
        front = float(report["cumulative_m"]) + context["offset"]
        along = (x - front) / 80
        cross = (y - context["middle"]) / 80
        condition[:5] = (along, abs(along), cross, abs(cross), np.ones_like(x))
    if report.get("advance_valid") == "1":
        condition[5] = math.log1p(float(report["advance_m"])) / math.log1p(context["q95"])
        condition[6] = 1
    if report.get("opinion_valid") == "1":
        normal = report["production_opinion"] == "正常生产"
        condition[7:10] = np.array([normal, not normal, True]).reshape(3, 1, 1)
    condition[10:] = context["summaries"][day, :, None, None]
    return condition


def model_inputs(context, day, views, device):
    window, report_i = input_days(day)
    report_day = str(context["xy"].days[report_i])
    field = mining_image(context, day, context["production"].get(report_day, {}))
    nz = context["geo"].shape[0]
    batch = {}
    for view in views:
        condition = field
        if view != "xy":
            axes = {"xz": 1, "yz": 2}
            reduced = field.mean(axis=axes[view], dtype=np.float32).astype(np.float16)
            condition = np.broadcast_to(reduced[:, None, :], (20, nz, reduced.shape[-1])).copy()
        history = context["frames"][view][window][None]
        assert len(history[0]) == 9
        batch[view] = (torch.as_tensor(history, device=device), torch.as_tensor(condition[None], device=device))
    return batch


class SpatialModel(nn.Module):
    features = MigratedTriViewModel.features

    def __init__(self, arm, seed):
        super().__init__()
        self.uses = ARMS[arm]
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.decoder = GapDecoder(tuple(view in self.uses for view in VIEWS))
            self.views = nn.ModuleDict()
            for i, view in enumerate(VIEWS):
                if view in self.uses:
                    torch.manual_seed(seed * 10 + i)
                    self.views[view] = XYModel(mining=True) if view == "xy" else VerticalProjectionModel()

    def forward(self, batch, values):
        return self.decoder.log_mass(self.features(batch), *values, chunk=CHUNK, use_checkpoint=False)


def forward(model, context, day, values, device):
    batch = model_inputs(context, day, model.uses, device)
    with torch.autocast("cuda", dtype=torch.float16):
        return model(batch, values)


@torch.inference_mode()
def validation_loss(model, context, days, targets_by_day, values, device):
    model.eval()
    losses = []
    for day in days:
        mass = forward(model, context, day, values, device)
        loss, _ = event_loss_terms(mass, targets_by_day[day], context["geo"])
        losses.append(float(loss))
    return sum(losses) / sum(len(targets_by_day[i]) for i in days)


def train(arm, seed, context, ids, counts, event_tensors, values, device, protocol_hash):
    name = f"{arm}_seed{seed}"
    best_path = OUT / "checkpoints" / f"{name}.pt"
    last_path = OUT / "checkpoints" / f"{name}_last.pt"
    history_path = OUT / "training" / f"{name}.csv"
    model = SpatialModel(arm, seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.0001)
    scaler = torch.cuda.amp.GradScaler()
    if last_path.exists():
        start = torch.load(last_path, map_location=device, weights_only=False)
        assert start["protocol_sha256"] == protocol_hash
        model.load_state_dict(start["model"])
        optimizer.load_state_dict(start["optimizer"])
        scaler.load_state_dict(start["scaler"])
        history = start["history"]
        if start["complete"]:
            check_selection(best_path, history, protocol_hash)
            return
    else:
        initial = validation_loss(model, context, ids["validation"], event_tensors, values, device)
        history = [{"epoch": 0, "train_nll": "NA", "validation_nll": initial, "amp_skips": 0}]
        save_best(best_path, model, history[0], protocol_hash)
    best = selected_row(history)
    for epoch in range(len(history), MAX_EPOCHS + 1):
        started = time.perf_counter()
        ordered = np.random.default_rng(seed + epoch).permutation(ids["train"])
        model.train()
        numerator = 0.0
        amp_skips = 0
        for offset in range(0, len(ordered), EFFECTIVE_DAYS):
            group = ordered[offset:offset + EFFECTIVE_DAYS]
            denominator = sum(counts[day] for day in group)
            optimizer.zero_grad(set_to_none=True)
            for day in group:
                log_mass = forward(model, context, day, values, device)
                loss, _ = event_loss_terms(log_mass, event_tensors[day], context["geo"])
                scaler.scale(loss / denominator).backward()
                numerator += float(loss.detach())
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            amp_skips += int(scaler.get_scale() < before)
        value = validation_loss(model, context, ids["validation"], event_tensors, values, device)
        loss = numerator / sum(counts[day] for day in ordered)
        assert math.isfinite(value) and math.isfinite(loss)
        row = {"epoch": epoch, "train_nll": loss, "validation_nll": value, "amp_skips": amp_skips}
        history.append(row)
        if value < best["validation_nll"] - MIN_DELTA:
            best = row
            save_best(best_path, model, best, protocol_hash)
        complete = epoch - best["epoch"] >= PATIENCE or epoch == MAX_EPOCHS
        atomic_csv(history_path, history)
        atomic_torch(last_path, {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                 "scaler": scaler.state_dict(), "complete": complete, "history": history,
                                 "protocol_sha256": protocol_hash})
        print(json.dumps({"arm": arm, "seed": seed, **row, "best_epoch": best["epoch"],
                          "elapsed_seconds": round(time.perf_counter() - started, 2)}), flush=True)
        if complete:
            check_selection(best_path, history, protocol_hash)
            return


def save_best(path, model, row, protocol_hash):
    atomic_torch(path, {"model": model.state_dict(), "epoch": row["epoch"],
                        "validation_nll": row["validation_nll"], "protocol_sha256": protocol_hash})


def check_selection(path, history, protocol_hash):
    best = torch.load(path, map_location="cpu", weights_only=False)
    assert best["protocol_sha256"] == protocol_hash
    winner = selected_row(history)
    assert (best["epoch"], best["validation_nll"]) == (winner["epoch"], winner["validation_nll"])


def kde_terms(day, catalog, axes, candidate):
    target = np.datetime64(day)
    points = [point for lag in range(2, 11)
              for point in catalog.get((target - np.timedelta64(lag, "D"), candidate.source), ())]
    return kernel_axes(np.asarray(points, dtype=np.float64).reshape(-1, 3), axes, candidate)


def select_kde(target_days, catalog, edges, volume):
    rows = []
    for candidate in CANDIDATES:
        total = 0
        for (split, day), events in target_days.items():
            if split != "validation":
                continue
            indices = np.asarray([e[2] for e in events])
            mass = cell_mass_at_events(kde_terms(day, catalog, edges, candidate), indices, volume)
            total -= float(np.log(mass / volume[tuple(indices.T)]).sum())
        rows.append((total / 36, candidate))
    rows.sort()
    atomic_csv(OUT / "kde_validation.csv", [
        {"source": c.source, "horizontal_m": c.sigma_xy_m, "vertical_m": c.sigma_z_m, "xyz_nll": v,
         "selected": i == 0} for i, (v, c) in enumerate(rows)
    ])
    return rows[0][1]


def score(probability, events, volume):
    p = probability.to(torch.float64)
    assert bool(torch.isfinite(p).all()) and abs(float(p.sum()) - 1.0) < 2e-5 and float(p.min()) >= 0
    density = (p / p.sum()) / volume
    indices = tuple(torch.as_tensor([e[2][axis] for e in events], device=p.device) for axis in range(3))
    order = density.flatten().argsort(descending=True, stable=True)
    cumulative = volume.flatten()[order].cumsum(0)
    region_sizes = torch.searchsorted(cumulative, cumulative[-1] * p.new_tensor(BUDGETS), right=True)
    flat = (indices[0] * volume.shape[1] + indices[1]) * volume.shape[2] + indices[2]
    rank = torch.empty_like(order)
    rank[order] = torch.arange(order.nelement(), device=p.device)
    nll = -density[indices].clamp_min(1e-300).log()
    return torch.column_stack((nll, rank[flat, None] < region_sizes)).cpu().numpy()


def evaluate(context, values, device, protocol_hash):
    geometry = context["geo"]
    edges = (geometry.x_edges, geometry.y_edges, geometry.z_edges)
    cases = evaluation_days(edges)
    physical_volume = (np.diff(edges[2])[:, None, None] * np.diff(edges[1])[None, :, None]
                      * np.diff(edges[0])[None, None, :])
    volume = torch.as_tensor(physical_volume, device=device)
    catalog = catalog_by_date(edges[::-1])
    kde = select_kde(cases, catalog, edges[::-1], physical_volume)
    models = {}
    for arm in ARMS:
        models[arm] = []
        for seed in SEEDS:
            model = SpatialModel(arm, seed).to(device).eval()
            checkpoint = torch.load(OUT / "checkpoints" / f"{arm}_seed{seed}.pt", map_location=device, weights_only=False)
            assert checkpoint["protocol_sha256"] == protocol_hash
            model.load_state_dict(checkpoint["model"])
            models[arm].append(model)
    ids = {str(day): i for i, day in enumerate(context["xy"].days)}
    rows = []
    for (split, day), events in cases.items():
        baseline = dense_mass(kde_terms(day, catalog, edges[::-1], kde), physical_volume)
        predictions = {"KDE": torch.as_tensor(baseline, device=device)}
        with torch.inference_mode():
            for arm, group in models.items():
                batch = model_inputs(context, ids[day], ARMS[arm], device)
                individual = []
                for seed, model in zip(SEEDS, group, strict=True):
                    with torch.autocast("cuda", dtype=torch.float16):
                        p = model(batch, values)[0].exp()
                    individual.append(p)
                    predictions[f"{arm}_seed{seed}"] = p
                predictions[arm] = torch.stack(individual).mean(0)
            for method, p in predictions.items():
                for (key, band, _, _), (nll, hit1, hit5) in zip(events, score(p, events, volume), strict=True):
                    rows.append({"split": split, "date": day, "source_row": key[0], "event_id": key[1],
                                 "band": band, "model": method, "xyz_density_nll": nll,
                                 "hit_1pct": int(hit1), "hit_5pct": int(hit5)})
    atomic_csv(OUT / "event_scores.csv", rows)
    report_scores(rows)


def report_scores(rows):
    groups = defaultdict(list)
    keys = {}
    for row in rows:
        keys[(row["split"], row["event_id"], row["model"])] = row
        for band in ("C+D", "D" if row["band"] == 3 else "C"):
            groups[row["split"], row["model"], band].append(row)
    summary = []
    for (split, model, band), values in sorted(groups.items()):
        summary.append({"split": split, "model": model, "energy_group": band, "events": len(values),
                        "xyz_density_nll": float(np.mean([r["xyz_density_nll"] for r in values])),
                        "hits_1pct": sum(r["hit_1pct"] for r in values),
                        "hits_5pct": sum(r["hit_5pct"] for r in values)})
    atomic_csv(OUT / "summary.csv", summary)
    paired = []
    for split in ("validation", "evaluation"):
        for band in ("C+D", "C", "D"):
            compared = groups[split, "three_view", band]
            for control in ("KDE", "xy_yz"):
                contrasts = defaultdict(list)
                for item in compared:
                    other = keys[split, item["event_id"], control]
                    contrasts[item["date"][:7]].append(item["xyz_density_nll"] - other["xyz_density_nll"])
                groups_month = list(contrasts.values())
                rng = np.random.default_rng(20261204)
                draws = rng.integers(len(groups_month), size=(3000, len(groups_month)))
                sums = np.asarray([sum(values) for values in groups_month])
                counts = np.asarray([len(values) for values in groups_month])
                boot = sums[draws].sum(1) / counts[draws].sum(1)
                paired.append({"split": split, "energy_group": band, "candidate": "three_view",
                               "baseline": control, "events": len(compared), "event_months": len(groups_month),
                               "delta_xyz_density_nll": float(sums.sum() / counts.sum()),
                               "q025": float(np.quantile(boot, 0.025)), "q975": float(np.quantile(boot, 0.975))})
    atomic_csv(OUT / "paired_nll_month_blocks.csv", paired)


def preflight(context, ids, targets_by_day, values, device):
    day = ids["validation"][0]
    window, report_index = input_days(day)
    assert (window.start, window.stop, report_index) == (day - 10, day - 1, day - 2)
    report_day = str(context["xy"].days[report_index])
    target_day = str(context["xy"].days[day])
    last_allowed = np.datetime64(target_day) - np.timedelta64(2, "D")
    assert np.datetime64(report_day) == last_allowed
    assert max(context["trace"][day]["source_days"].split("|")) == report_day
    before = model_inputs(context, day, VIEWS, device)
    for history in context["frames"].values():
        history[day - 1:day + 1] += 100
    original = context["production"].get(target_day)
    context["production"][target_day] = {"chainage_valid": "1", "cumulative_m": "9999", "advance_valid": "1", "advance_m": "9999"}
    after = model_inputs(context, day, VIEWS, device)
    for name in VIEWS:
        assert all(torch.equal(a, b) for a, b in zip(before[name], after[name], strict=True))
        assert before[name][0].shape[1] == 9
    if original is None:
        context["production"].pop(target_day)
    else:
        context["production"][target_day] = original
    triple, double = (SpatialModel(arm, SEEDS[0]) for arm in ARMS)
    for k, v in double.state_dict().items():
        assert torch.equal(v, triple.state_dict()[k])
    model = triple.to(device).train()
    mass = model_with_amp(model, before, values)
    loss, _ = event_loss_terms(mass, targets_by_day[day], context["geo"])
    loss.backward()
    assert abs(float(mass.detach().exp().sum()) - 1.0) < 2e-5
    assert all(any(p.grad is not None for p in encoder.parameters()) for encoder in model.views.values())
    return {"probability_normalized": True, "future_mutation_invariant": True,
            "shared_random_initialization": True, "first_check_day": target_day,
            "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 2**20}


def model_with_amp(model, inputs, values):
    with torch.autocast("cuda", dtype=torch.float16):
        return model(inputs, values)


def validation_choice():
    old = [r for r in read_csv(VIEW_SELECTION) if r["split"] == "validation" and
           r["seed"] == "mean" and r["subset"] == "CD" and r["view"] == "XYZ" and r["arm"].startswith("D_")]
    assert len(old) == 3 and min(old, key=lambda row: float(row["density_nll"]))["arm"] == "D_xy_yz"
    return {r["arm"]: float(r["density_nll"]) for r in old}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("preflight", "train", "evaluate", "all"), default="all")
    options = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    torch.backends.cudnn.allow_tf32 = True
    context, setup = make_context()
    values = static(context, device)
    ids, counts, event_tensors = targets(context, device)
    paths = [EVENTS, CANONICAL, ROOT / "config/domain.json", REFERENCE, CALIBRATION, OUTLINES, VIEW_SELECTION,
             PROFILE, Path(__file__), ROOT / "src/triview_joint_field.py", ROOT / "src/mining_features.py",
             ROOT / "src/xy_clean_legacy_protocol.py", ROOT / "src/vertical_projection_baseline.py"]
    protocol = {
        "task": OUT.name, "arms": {key: list(values) for key, values in ARMS.items()},
        "two_view_choice": validation_choice(), "seeds": list(SEEDS), "device": torch.cuda.get_device_name(),
        "use_pretrained_weights": False, "time_rule": "Catalog D−10…D−2, reports D−8…D−2",
        "front_rule": "Use D−2 cumulative chainage and valid flags, paired CAD control offset fitted on 2020–2021 only.",
        "report_issue_time_verified": False, "source": "Retrospective historical rolling comparison.",
        "training_setup": setup, "optimizer": "AdamW, CUDA fp16 AMP, effective 8 days",
        "maximum_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "checkpoint_selection": "2022 validation mean composite XYZ+mean marginalized density NLL; min delta 1e-7",
        "primary_evaluation": "Canonical 6306 evaluation events, XYZ density NLL and 1%, 5% true volume hits.",
        "KDE_selection": "Minimum 2022 XYZ density NLL after shifting baseline history to the common D−2 cutoff.",
        "input_sha256": {str(p.resolve()): sha(p) for p in paths},
    }
    spec = OUT / "protocol.json"
    if spec.exists():
        assert json.loads(spec.read_text(encoding="utf-8")) == protocol
    else:
        atomic_json(spec, protocol)
    protocol_hash = sha(spec)
    if options.stage != "evaluate":
        save_frames = {name: frame[ids["validation"][0] - 1:ids["validation"][0] + 1].copy()
                       for name, frame in context["frames"].items()}
        try:
            audit = preflight(context, ids, event_tensors, values, device)
        finally:
            for name, saved in save_frames.items():
                day = ids["validation"][0]
                context["frames"][name][day - 1:day + 1] = saved
        atomic_json(OUT / "preflight.json", audit)
        print(json.dumps({"stage": "preflight", **audit}), flush=True)
    if options.stage in ("all", "train"):
        for seed in SEEDS:
            for arm in ARMS:
                train(arm, seed, context, ids, counts, event_tensors, values, device, protocol_hash)
        assert all(
            torch.load(OUT / "checkpoints" / f"{arm}_seed{seed}_last.pt",
                       map_location="cpu", weights_only=False)["complete"]
            for arm in ARMS for seed in SEEDS
        )
        atomic_json(OUT / "training_complete.json", {"completed_fits": len(ARMS) * len(SEEDS),
                                                     "protocol_sha256": protocol_hash})
    if options.stage in ("all", "evaluate"):
        assert (OUT / "training_complete.json").is_file()
        evaluate(context, values, device, protocol_hash)
        assert protocol["input_sha256"] == {str(p.resolve()): sha(p) for p in paths}
        print(json.dumps({"stage": "complete", "output": str(OUT)}), flush=True)


if __name__ == "__main__":
    main()
