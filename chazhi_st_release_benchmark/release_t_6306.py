"""Refit the 6306 three-view T with D-2 mining inputs in the sibling benchmark."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from release_hm_6306 import read_rows, sha, write_json, write_rows

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "chazhi_6306_new6"
OUT = ROOT / "t_6306"
HM = ROOT / "hm_6306/daily.csv"
MOVING = ROOT.parent / "chazhi_spatiotemporal_exploration/results/kde_coordinate_ablation_v3/event_metrics.csv"
FROZEN = SOURCE / "results/new6_t_lagged_mining_replay_v1/event_metrics.csv"
RECENT = ROOT.parent / "chazhi_st_event_process/results/v2_recent_rate/daily_replay.csv"
SEEDS = (42, 43, 44)
ARM = "T"
BUDGETS = (0.01, 0.025, 0.05, 0.10)
MODEL_METHOD = "T_D2_refit"

sys.path[:0] = [str(SOURCE / "scripts"), str(SOURCE / "src")]
import run_new6_t_gap_training as train
import run_new6_t_lagged_mining_replay as replay
import plot_aligned_budget_coverage as scoring
import run_new6_kde_matched_ablation as kde

ORIGINAL_INPUTS = train.prediction_inputs


def input_hashes():
    return {"source_trainer_inputs": train.input_hashes(),
            "benchmark_inputs": {str(path): sha(path) for path in
                                 (Path(__file__), HM, MOVING, FROZEN, RECENT,
                                  SOURCE / "scripts/run_new6_t_gap_training.py",
                                  SOURCE / "scripts/run_new6_t_lagged_mining_replay.py")}}


def raw_batch(ctx, day, device):
    days = ctx["xy"].days
    lag = day - 2
    assert day >= 9 and date.fromisoformat(str(days[day])) - timedelta(days=2) == date.fromisoformat(str(days[lag]))
    arrays = {"xy": (ctx["xf"], ctx["mine"])}
    arrays.update({view: (ctx["vf"][view], ctx["pm"][view]) for view in ("xz", "yz")})
    return {view: (torch.as_tensor(frames[day - 9:day][None], device=device),
                   torch.as_tensor(np.concatenate((mining[lag, :10], mining[day, 10:]))[None], device=device))
            for view, (frames, mining) in arrays.items()}


def prediction_inputs(ctx, arm, day, device):
    assert arm == ARM
    cache = ctx.setdefault("_gap_static", {})
    device_key = str(device)
    if device_key not in cache:
        cache[device_key] = train.static(ctx, device)
    return raw_batch(ctx, int(day), device), cache[device_key]


def check_batch(ctx, day, device):
    reference = replay.lagged_batches(ctx, day, device)[replay.LAGGED]
    ours = raw_batch(ctx, day, device)
    for view in reference:
        for a, b in zip(reference[view], ours[view], strict=True):
            assert torch.equal(a, b)


def target_key(row):
    return row["date"], row["source_row"], row["event_id"]


def targets_for_score():
    axes = kde.domain_axes(kde.DOMAIN)
    targets = {split: kde.target_events(split, axes[::-1]) for split in train.EXPECTED if split != "train"}
    volume = kde.measures(*axes)["XYZ"]
    assert volume.shape == (75, 107, 304) and float(np.diff(axes[2])[-1]) != 5
    return axes, targets, volume


def verify_cpu():
    axes, targets, volume = targets_for_score()
    synthetic_days = np.arange(np.datetime64("2022-01-01"), np.datetime64("2022-01-14")).astype(str)
    seq = np.arange(len(synthetic_days) * 2).reshape(-1, 2, 1, 1).astype(np.float16)
    mining = np.arange(len(synthetic_days) * 20).reshape(-1, 20, 1, 1).astype(np.float16)
    inp = {"xy": SimpleNamespace(days=synthetic_days), "xf": seq, "mine": mining,
           "vf": {"xz": seq + 1, "yz": seq + 2}, "pm": {"xz": mining + 1, "yz": mining + 2}}
    check_batch(inp, 10, torch.device("cpu"))
    expected = raw_batch(inp, 10, torch.device("cpu"))
    inp["mine"][10, :10] += 500
    inp["xf"][10] += 500
    actual = raw_batch(inp, 10, torch.device("cpu"))
    assert all(torch.equal(left, right) for a, b in zip(expected.values(), actual.values(), strict=True)
               for left, right in zip(a, b, strict=True))

    # Mechanical parity on a saved frozen field, not a model selection step.
    day = "2023-04-17"
    archived = kde.frozen_t(kde.load_t_manifests()["evaluation", day], volume.shape)
    fixed = score_field(archived, targets["evaluation"][day], "T", "mean_p", axes, volume)
    known = {(*target_key(row), float(row["budget"])): row for row in read_rows(FROZEN)
             if row["date"] == day and row["method"] == "T"}
    for row in fixed:
        ref = known[(*target_key(row), row["budget"])]
        assert abs(float(ref["density_nll"]) - row["density_nll"]) < 1e-9
        assert int(ref["hit"]) == row["hit"]
        assert abs(float(ref["distance_m"]) - row["distance_m"]) < 1e-9
    print(f"CPU preflight: {sum(len(events) for split in targets.values() for events in split.values())} event keys, "
          f"exact lag-slot parity and {len(fixed)} frozen-budget score checks", flush=True)
    return axes, targets, volume


def score_field(field, events, method, seed, axes, volume):
    assert field.shape == volume.shape and abs(float(field.sum()) - 1) < 2e-5
    measures = {"XYZ": volume}
    # Upstream scorer handles true-volume ties and continuous distance to selected cells.
    result = []
    for row in scoring.score_field(field, events, method, axes, measures):
        source = next(event for event in events if target_key(event) == target_key(row))
        indices = kde.event_index(source, "XYZ")
        mass = float(field[indices])
        result.append({**row, "seed": seed, "iz": indices[0], "iy": indices[1], "ix": indices[2],
                       "mass": mass, "mass_nll": -math.log(max(mass, 1e-300))})
    return result


def score_scope():
    scoring.kde.VIEWS = ("XYZ",)
    scoring.BUDGETS = np.array(BUDGETS)


def set_writer():
    train.TASK = "release_t_6306_v1"
    train.OUT = OUT / "training"
    train.CK = train.OUT / "checkpoints"
    train.ARMS = (ARM,)
    train.relative = lambda path: path.relative_to(SOURCE).as_posix() if path.is_relative_to(SOURCE) else str(path)


def spatial_predictions(ctx, device, axes, targets, volume, protocol_hash):
    models = {}
    for seed in SEEDS:
        checkpoint = torch.load(train.CK / f"{ARM}_seed{seed}_best.pt", map_location="cpu", weights_only=False)
        assert checkpoint["protocol_hash"] == protocol_hash and checkpoint["seed"] == seed
        model = train.build_model(ARM, seed, device)
        model.load_state_dict(checkpoint["model"])
        models[seed] = model.eval()

    dates = {str(day): i for i, day in enumerate(ctx["xy"].days)}
    rows = []
    for split, group in targets.items():
        for step, (day, events) in enumerate(sorted(group.items()), start=1):
            batch, static = prediction_inputs(ctx, ARM, dates[day], device)
            combined = np.zeros(volume.shape, dtype=np.float64)
            for seed, model in models.items():
                field = replay.predict(model, batch, static).astype(np.float64)
                field /= field.sum()
                combined += field / len(SEEDS)
                rows.extend(score_field(field, events, MODEL_METHOD, seed, axes, volume))
            combined /= combined.sum()
            rows.extend(score_field(combined, events, MODEL_METHOD, "mean_p", axes, volume))
            if step == 1 or step == len(group) or step % 10 == 0:
                print(f"Scored {split}: {step}/{len(group)} event days", flush=True)
    assert len(rows) == 175 * (len(SEEDS) + 1) * len(BUDGETS)
    return rows


def previous_scores(rows, volume):
    canonical = {target_key(row): row for row in rows if row["seed"] == "mean_p" and row["budget"] == BUDGETS[0]}
    bounds = None
    for source, method in ((MOVING, "face_mix"), (FROZEN, replay.LAGGED)):
        found = []
        for row in read_rows(source):
            if (row.get("site", "6306") != "6306" or row["method"] != method
                    or float(row["budget"]) not in BUDGETS):
                continue
            event = canonical[target_key(row)]
            idx = tuple(event[axis] for axis in ("iz", "iy", "ix"))
            density_nll = float(row["density_nll"])
            mass = math.exp(-density_nll) * float(volume[idx])
            found.append({"split": row["split"], "date": row["date"], "source_row": row["source_row"],
                          "event_id": row["event_id"], "energy_band": int(row["energy_band"]),
                          "method": method, "view": "XYZ", "budget": float(row["budget"]),
                          "realized_budget": float(row["realized_budget"]), "density_nll": density_nll,
                          "hit": int(row["hit"]), "distance_m": float(row["distance_m"]), "seed": "mean_p",
                          "iz": idx[0], "iy": idx[1], "ix": idx[2], "mass": mass,
                          "mass_nll": density_nll - math.log(float(volume[idx]))})
        keys = {(target_key(row), row["budget"]) for row in found}
        assert len(found) == len(keys) == 175 * len(BUDGETS)
        if bounds is not None:
            assert bounds == keys
        bounds = keys
        rows.extend(found)
    return rows


def spatial_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"], row["method"], row["seed"], row["budget"]].append(row)
    return [{"split": split, "method": method, "seed": seed, "budget": budget, "events": len(group),
             "density_nll": float(np.mean([row["density_nll"] for row in group])),
             "hits": sum(row["hit"] for row in group),
             "mean_distance_m": float(np.mean([row["distance_m"] for row in group]))}
            for (split, method, seed, budget), group in groups.items()]


def daily_joint(rows):
    source = {(row["date"], row["seed"]): row for row in read_rows(HM)
              if row["arm"] == "hm_d2_refit" and row["form"] == "calibrated"
              and row["split"] == "evaluation" and row["strict_254"] == "1"}
    recent = {row["date"]: row for row in read_rows(RECENT) if row["site"] == "6306"
              and row["cohort"] == "strict" and row["method"] == "mining_recent_day"}
    assert {day for day, seed in source if seed == "mean_mu"} == set(recent) and len(recent) == 254
    assert len(source) == len(recent) * (len(SEEDS) + 1)
    events = defaultdict(list)
    for row in rows:
        if row["split"] == "evaluation" and row["budget"] == BUDGETS[0]:
            events[row["date"], row["method"], str(row["seed"])].append(row)

    arms = [(MODEL_METHOD, str(seed), "hm_d2_refit", str(seed)) for seed in SEEDS]
    arms.extend((method, "mean_p", "hm_d2_refit", "mean_mu")
                for method in (MODEL_METHOD, "face_mix", replay.LAGGED))
    arms.append(("face_mix", "mean_p", "mining_recent_day", "mean_mu"))
    output = []
    for (spatial, spatial_seed, counts, count_seed) in arms:
        for day in sorted(recent):
            h = source[(day, count_seed)]
            c = recent[day]
            observed = int(h["observed_cd"])
            assert observed == int(c["n_cd"])
            spatial_events = events[day, spatial, spatial_seed]
            assert len(spatial_events) == observed
            mu = float(c["mu_cd"] if counts == "mining_recent_day" else h["mu"])
            mass_nll = math.fsum(row["mass_nll"] for row in spatial_events)
            cells = Counter(tuple(row[axis] for axis in ("iz", "iy", "ix")) for row in spatial_events)
            constant = math.fsum(math.lgamma(count + 1) for count in cells.values())
            count_nll = mu - observed * math.log(mu) + math.lgamma(observed + 1)
            out = {"date": day, "observed_cd": observed, "count_method": counts, "count_seed": count_seed,
                   "spatial_method": spatial, "spatial_seed": spatial_seed, "mu": mu, "count_nll": count_nll,
                   "spatial_mass_nll": mass_nll, "joint_nll": mu - observed * math.log(mu) + mass_nll + constant}
            assert observed or out["joint_nll"] == mu
            output.append(out)
    return output


def joint_summary(daily):
    groups = defaultdict(dict)
    for row in daily:
        groups[row["count_method"], row["count_seed"], row["spatial_method"], row["spatial_seed"]][row["date"]] = row
    summary, paired = [], []
    columns = ("count_nll", "spatial_mass_nll", "joint_nll")
    reference = groups["hm_d2_refit", "mean_mu", MODEL_METHOD, "mean_p"]
    dates = sorted(reference)
    labels = np.array([day[:7] for day in dates])
    months = np.unique(labels)
    sizes = np.array([np.sum(labels == month) for month in months])
    draw = np.random.default_rng(6306).integers(len(months), size=(10000, len(months)))
    for (count, cseed, space, sseed), source in groups.items():
        assert set(source) == set(reference)
        row = {"count_method": count, "count_seed": cseed, "spatial_method": space, "spatial_seed": sseed,
               "days": len(source), "events": sum(record["observed_cd"] for record in source.values())}
        summary.append({**row, **{key: float(np.mean([source[day][key] for day in dates])) for key in columns}})
        if sseed != "mean_p" or source is reference:
            continue
        for key in columns:
            delta = np.array([source[day][key] - reference[day][key] for day in dates])
            totals = np.array([delta[labels == month].sum() for month in months])
            samples = totals[draw].sum(axis=1) / sizes[draw].sum(axis=1)
            paired.append({**row, "reference": "D-2 HM mean_mu x D-2 T refit mean_p", "metric": key,
                           "delta": float(delta.mean()), "lo95": float(np.quantile(samples, .025)),
                           "hi95": float(np.quantile(samples, .975))})
    return summary, paired


def publish_scores(ctx, device, geometry, digest, hashes, reports):
    axes, targets, volume = geometry
    rows = previous_scores(spatial_predictions(ctx, device, axes, targets, volume, digest), volume)
    joined = daily_joint(rows)
    summary, paired = joint_summary(joined)
    assert input_hashes() == hashes
    write_rows(OUT / "event_scores.csv", rows)
    write_rows(OUT / "spatial_summary.csv", spatial_summary(rows))
    write_rows(OUT / "joint_daily.csv", joined)
    write_rows(OUT / "joint_summary.csv", summary)
    write_rows(OUT / "joint_paired_month_bootstrap.csv", paired)
    write_json(OUT / "completion.json", {"completed": True, "runs": len(reports), "event_score_rows": len(rows),
                                         "strict_joint_rows": len(joined), "source_hashes_unchanged": True})


def score_saved(geometry, hashes):
    """Score the existing completed fits, preserving original protocol and selected weights."""
    assert torch.cuda.is_available() and "4080 SUPER" in torch.cuda.get_device_name(0)
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    set_writer()
    with train.single_writer():
        protocol = OUT / "protocol.json"
        old = json.loads(protocol.read_text(encoding="utf-8"))
        archived = old["inputs_sha256"]
        own_path = str(Path(__file__))
        assert archived["source_trainer_inputs"] == hashes["source_trainer_inputs"]
        assert ({key: value for key, value in archived["benchmark_inputs"].items() if key != own_path}
                == {key: value for key, value in hashes["benchmark_inputs"].items() if key != own_path})
        assert old["lag"]["applied_during"] == ["epoch zero", "train", "validation", "evaluation"]
        digest = sha(protocol)
        reports = read_rows(train.OUT / "runs.csv")
        assert len(reports) == len(SEEDS) and {int(row["seed"]) for row in reports} == set(SEEDS)
        for report in reports:
            assert report["complete"] == "True"
            seed = int(report["seed"])
            best_path = train.CK / f"{ARM}_seed{seed}_best.pt"
            state = torch.load(train.CK / f"{ARM}_seed{seed}_last.pt", map_location="cpu", weights_only=False)
            assert state["complete"]
            identity = {"task_id": train.TASK, "arm": ARM, "seed": seed, "protocol_hash": digest}
            train.ensure_selected(best_path, state["history"], state["report"], identity)
        write_json(OUT / "evaluation_resume.json", {
            "reason": "Original end-of-run guard used a different path-label formatter before and after the fit. All protected input content hashes independently match the original protocol.",
            "original_training_protocol_sha256": digest,
            "original_launcher_sha256": archived["benchmark_inputs"][own_path],
            "evaluation_launcher_sha256": hashes["benchmark_inputs"][own_path],
            "new_training_runs": 0, "validated_original_checkpoints": len(reports),
        })
        ctx = train.context()
        publish_scores(ctx, device, geometry, digest, hashes, reports)


def run_cuda(geometry, hashes):
    assert torch.cuda.is_available() and "4080 SUPER" in torch.cuda.get_device_name(0)
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    set_writer()
    with train.single_writer():
        manifest = {"training": train.protocol(hashes["source_trainer_inputs"]),
                    "inputs_sha256": hashes, "output": str(OUT), "budgets": BUDGETS,
                    "scope": "one spatial T configuration x 3 seeds, matched 5 m historical hold-out",
                    "lag": {"history": "D-9..D-1", "mining_channels_0_9_source": "D-2",
                            "mining_channels_10_19_source": "D's verified code-only D-8..D-2 summary",
                            "applied_during": ["epoch zero", "train", "validation", "evaluation"],
                            "target_actuals_in_forward": False, "clock_actual_delivery_verified": False},
                    "initialization": "legacy supervised XY/XZ/YZ warm starts; original seeded joint decoder",
                    "joint": "strict 254 former route3 days; factorized mean_mu x mean_p; seed pairs also stored"}
        protocol = OUT / "protocol.json"
        if not protocol.exists():
            write_json(protocol, manifest)
        else:
            assert json.loads(protocol.read_text(encoding="utf-8")) == json.loads(json.dumps(manifest))
        digest = sha(protocol)
        ctx = train.context()
        axes, targets, volume = geometry
        for source, expected in zip((ctx["geo"].x_edges, ctx["geo"].y_edges, ctx["geo"].z_edges), axes, strict=True):
            np.testing.assert_array_equal(source, expected)
        ids, counts, events = train.targets(ctx, device)
        train.prediction_inputs = ORIGINAL_INPUTS
        checks = train.preflight(ctx, device, ids["validation"][0], events)
        for split, days in ids.items():
            check_batch(ctx, days[0], device)
            check_batch(ctx, days[-1], device)
        train.prediction_inputs = prediction_inputs
        write_json(OUT / "preflight.json", {**checks, "lagged_input_parity_in_all_splits": True,
                                            "legacy_probe_used_unswapped_input_only": True})
        reports = []
        for seed in SEEDS:
            reports.append(train.train(ARM, seed, ctx, device, ids, counts, events, digest))
            train.atomic_csv(OUT / "training/runs.csv", reports)
        publish_scores(ctx, device, geometry, digest, hashes, reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run-cuda", action="store_true", help="Train and evaluate only the configured three seeds.")
    mode.add_argument("--score-cuda", action="store_true", help="Verify and score the completed checkpoints without training.")
    args = parser.parse_args()
    score_scope()
    with torch.inference_mode():
        geometry = verify_cpu()
    hashes = input_hashes()
    if args.score_cuda:
        score_saved(geometry, hashes)
    elif args.run_cuda:
        run_cuda(geometry, hashes)
