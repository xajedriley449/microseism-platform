"""Evaluate source-only planar priors as a correction of a frozen 6306 XYZ forecast."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from hashlib import file_digest
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from filelock import FileLock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "chazhi_6306_new6"
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]

import run_new6_strict_d2_spatial as spatial
import run_new6_strict_d2_threshold_100j as threshold
import run_new6_strict_d2_extension as extension

ALPHAS = (0., 0.125, 0.25, 0.5, 1.)
GROUP_MODELS = {
    "C+D": ("direct_d", "direct_cd", "multilevel_cd"),
    "D": ("direct_d", "multilevel_d"),
}
REFERENCE = threshold.OUT
DONOR = HERE.parent / "donor" / "results" / "prior_6306.npz"
COHORTS = {"validation": (29, 36, 6), "evaluation": (107, 139, 10), "extension": (8, 10, 1)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cache_digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


@contextmanager
def staged_outputs(out, receipt_name):
    out.mkdir(parents=True, exist_ok=True)
    receipt = out / receipt_name
    with FileLock(out / ".write.lock", timeout=0):
        if receipt.exists():
            raise FileExistsError(f"A completed run already has {receipt}; choose a new --out directory")
        with TemporaryDirectory(prefix=".pending-", dir=out) as temporary:
            pending = Path(temporary)
            yield pending
            pending_receipt = pending / receipt_name
            if not pending_receipt.is_file():
                raise RuntimeError(f"Cannot publish outputs without {receipt_name}")
            for path in pending.iterdir():
                if path != pending_receipt:
                    path.replace(out / path.name)
            pending_receipt.replace(receipt)


def make_context():
    rows = spatial.read_csv(spatial.EVENTS)
    _, *edges = threshold.domain_edges()
    weak = list(threshold.rows_with_indices([
        row for row in rows if 0 < float(row["energy_j"]) < threshold.MIN_ENERGY_J
    ], edges[::-1]))
    assert len(weak) == 107 and all(int(row["energy_band"]) == 0 for row, _, _ in weak)
    load_xy, load_projection = spatial.load_history_data, spatial.load_projection_data
    with ExitStack() as stack:
        stack.enter_context(patch.object(spatial, "load_history_data", lambda: threshold.without_weak_counts(
            load_xy(), weak, threshold.VIEW_AXES["xy"])))
        stack.enter_context(patch.object(spatial, "load_projection_data", lambda plane: threshold.without_weak_counts(
            load_projection(plane), weak, threshold.VIEW_AXES[plane.lower()])))
        context, setup = spatial.make_context()
    archive = read_json(REFERENCE / "protocol.json")["training_setup"]
    assert json.loads(json.dumps(setup["normalization"])) == archive["normalization"]
    assert setup["offset_m"] == archive["offset_m"]
    return context


def attach_extension(context, edges):
    source = extension.EXTENSION / "extension_events_local.csv"
    assert all(float(row["energy_j"]) >= threshold.MIN_ENERGY_J for row in spatial.read_csv(source))
    rows = spatial.read_csv(spatial.EVENTS)
    with patch.object(spatial, "OUT", REFERENCE), patch.object(
        spatial, "catalog_by_date", lambda axes: threshold.filtered_catalogue(rows, axes),
    ):
        cases, _ = extension.attach_extension(context, edges)
    return cases


def read_ensemble(requested, device):
    if requested == "convgru":
        protocol = REFERENCE / "protocol.json"
        identity = spatial.sha(protocol)
        paths, models = [], []
        for seed in spatial.SEEDS:
            path = REFERENCE / "checkpoints" / f"three_view_seed{seed}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            assert checkpoint["protocol_sha256"] == identity
            model = spatial.SpatialModel("three_view", seed)
            model.load_state_dict(checkpoint["model"])
            models.append(model.eval().to(device))
            paths.append(path)

        def predict(context, day_index, values):
            batch = spatial.model_inputs(context, day_index, spatial.ARMS["three_view"], device)
            if device.type == "cpu":
                batch = {key: tuple(value.float() for value in pair) for key, pair in batch.items()}
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                return torch.stack([model(batch, values)[0].exp() for model in models]).mean(0)

        return "convgru", predict, {str(path): spatial.sha(path) for path in [protocol, *paths]}

    import run_new6_d2_encoder_ablation as encoder

    selection_path = ROOT / "results" / "d2_encoder_ablation" / "selected_encoder.json"
    selection = read_json(selection_path)
    actual = selection["selected_encoder"]
    if actual == "convgru":
        _, predict, digests = read_ensemble(actual, device)
        return actual, predict, {str(selection_path): spatial.sha(selection_path), **digests}
    models = encoder.load_ensemble(actual, device)

    def predict(context, day_index, values):
        return encoder.predict_mass(models, context, day_index, values, device)

    manifest = {str(selection_path): spatial.sha(selection_path),
                str(Path(encoder.__file__)): spatial.sha(Path(encoder.__file__))}
    results = selection_path.parent
    if (results / "protocol.json").exists():
        manifest[str(results / "protocol.json")] = spatial.sha(results / "protocol.json")
    for path in sorted((results / "checkpoints").glob(f"*{actual}*.pt")):
        if "_last" not in path.stem:
            manifest[str(path)] = spatial.sha(path)
    return actual, predict, manifest


def serialize_cases(cases):
    manifest = []
    for (split, date), events in sorted(cases.items(), key=lambda item: (tuple(COHORTS).index(item[0][0]), item[0][1])):
        manifest.append({"split": split, "date": date, "events": [
            {"source_row": str(key[0]), "event_id": key[1], "band": int(band),
             "cell": [int(i) for i in cell], "position_zyx": [float(v) for v in point]}
            for key, band, cell, point in events
        ]})
    for split, expected in COHORTS.items():
        days = [day for day in manifest if day["split"] == split]
        events = [event for day in days for event in day["events"]]
        assert (len(days), len(events), sum(e["band"] == 3 for e in events)) == expected
        assert len(events) == len({e["event_id"] for e in events})
    return manifest


def forecast(out, requested, device):
    with staged_outputs(out, "inference_receipt.json") as pending:
        write_forecast(pending, requested, device)


def write_forecast(out, requested, device):
    torch.set_num_threads(4 if device.type == "cpu" else 1)
    context = make_context()
    geometry = context["geo"]
    edges = geometry.x_edges, geometry.y_edges, geometry.z_edges
    cases = spatial.evaluation_days(edges)
    cases.update({("extension", day): rows for day, rows in attach_extension(context, edges).items()})
    dates = serialize_cases(cases)
    spatial.atomic_json(out / "cohort.json", dates)
    np.savez(out / "axes.npz", x_edges=edges[0], y_edges=edges[1], z_edges=edges[2])
    index = {str(day): i for i, day in enumerate(context["xy"].days)}
    actual, predict, digests = read_ensemble(requested, device)
    values = spatial.static(context, device)
    cache_path = out / "mass_cache.npy"
    cache = np.lib.format.open_memmap(cache_path, "w+", dtype=np.float32, shape=(len(dates), *geometry.shape))
    try:
        with torch.inference_mode():
            for i, key in enumerate(dates):
                result = predict(context, index[key["date"]], values)
                p = result.cpu().numpy() if isinstance(result, torch.Tensor) else np.asarray(result)
                if (p.shape != tuple(geometry.shape) or not p.min() > 0
                        or not abs(float(p.sum(dtype=np.float64)) - 1) < 2e-5):
                    raise ValueError(f"Invalid inferred probability field on {key['date']}")
                cache[i] = p
                if (i + 1) % 20 == 0 or i + 1 == len(dates):
                    cache.flush()
                    print(f"{actual}: {i + 1}/{len(dates)}  {key['date']}", flush=True)
    finally:
        del cache
    spatial.atomic_json(out / "inference_receipt.json", {
        "encoder_requested": requested, "encoder_used": actual, "device": str(device),
        "cohort_sha256": spatial.sha(out / "cohort.json"), "axes_sha256": spatial.sha(out / "axes.npz"),
        "cache_sha256": cache_digest(cache_path),
        "shape": [len(dates), *geometry.shape], "history_cutoff_j_inclusive": 100,
        "input_stop": "Same frozen D−2 scheme and geometry as the strict 100 J experiment",
        "model_inputs_sha256": digests,
    })


def read_maps(path, edges):
    with np.load(path, allow_pickle=False) as source:
        for axis, key in zip(edges[:2], ("x_edges", "y_edges"), strict=True):
            np.testing.assert_allclose(source[key], axis, atol=1e-9, rtol=0)
        shape = (len(edges[1]) - 1, len(edges[0]) - 1)
        variants = {"geometry", *(m for models in GROUP_MODELS.values() for m in models)}
        fields = {name: np.asarray(source[name], dtype=np.float64) for name in variants}
    for name, field in fields.items():
        assert field.shape == shape and np.isfinite(field).all() and field.min() > 0, name
        np.testing.assert_allclose(field.sum(), 1., atol=1e-8, rtol=0)
    geometry = np.log(fields.pop("geometry"))
    return {name: np.log(field) - geometry for name, field in fields.items()}


def tilt(p, ratio, alpha):
    if alpha == 0:
        return p
    p *= np.exp(alpha * ratio)[None]
    p /= p.sum(dtype=np.float64)
    return p


def verify_tilt():
    p = np.array([[[.09, .04], [.20, .06]], [[.10, .18], [.02, .31]]], dtype=np.float64)
    p /= p.sum()
    log_ratio = np.log([[.6, .9], [1.8, 3.2]])
    np.testing.assert_array_equal(tilt(p.copy(), log_ratio, 0), p)
    adjusted = tilt(p.copy(), log_ratio, 0.5)
    np.testing.assert_allclose(adjusted.sum(), 1, atol=1e-12, rtol=0)
    np.testing.assert_allclose(adjusted / adjusted.sum(0), p / p.sum(0), atol=1e-12, rtol=0)
    np.testing.assert_allclose(tilt(p.copy(), log_ratio + 2., 0.5), adjusted, atol=1e-12, rtol=0)


def choose(dates, cache, ratios, volume):
    totals = defaultdict(float)
    counts = defaultdict(int)
    for i, day in enumerate(dates):
        if day["split"] != "validation":
            continue
        p = cache[i].astype(np.float64)
        marginal = p.sum(0)
        for group, models in GROUP_MODELS.items():
            events = [e for e in day["events"] if group == "C+D" or e["band"] == 3]
            if not events:
                continue
            coords = tuple(np.asarray(c) for c in zip(*(e["cell"] for e in events), strict=True))
            base = -np.log(p[coords] / volume[coords])
            counts[group] += len(events)
            for model in models:
                ratio = ratios[model]
                for alpha in ALPHAS:
                    log_z = math.log(float((marginal * np.exp(alpha * ratio)).sum()))
                    values = base - alpha * ratio[coords[1:]] + log_z
                    totals[group, model, alpha] += float(values.sum())
    assert counts == {"C+D": 36, "D": 6}
    scores = []
    chosen = {}
    for group, models in GROUP_MODELS.items():
        chosen[group] = {"baseline": 0.}
        for model in models:
            mean = {a: totals[group, model, a] / counts[group] for a in ALPHAS}
            winner = min(ALPHAS, key=lambda a: (mean[a], a))
            assert mean[winner] <= mean[0.]
            chosen[group][model] = winner
            scores.extend({"group": group, "model": model, "alpha": alpha,
                           "events": counts[group], "xyz_density_nll": mean[alpha], "selected": alpha == winner}
                          for alpha in ALPHAS)
    return chosen, scores


def evaluate(dates, cache, ratios, volume, selected):
    results = []
    tensor_volume = torch.from_numpy(volume)
    with torch.inference_mode():
        for i, day in enumerate(dates):
            items = day["events"]
            cases = [(None, e["band"], e["cell"], e["position_zyx"]) for e in items]
            baseline = spatial.score(torch.from_numpy(cache[i].copy()), cases, tensor_volume)
            scores = {}
            for group, weights in selected.items():
                for name, alpha in weights.items():
                    if (name, alpha) not in scores:
                        if alpha == 0:
                            scores[name, alpha] = baseline
                        elif group == "C+D" or any(e["band"] == 3 for e in items):
                            adjusted = tilt(cache[i].astype(np.float64), ratios[name], alpha)
                            scores[name, alpha] = spatial.score(torch.from_numpy(adjusted), cases, tensor_volume)
                    for j, event in enumerate(items):
                        if group == "D" and event["band"] != 3:
                            continue
                        nll, hit1, hit5 = scores[name, alpha][j]
                        results.append({"split": day["split"], "date": day["date"], "group": group,
                                        "model": name, "alpha": alpha, "event_id": event["event_id"],
                                        "source_row": event["source_row"], "band": event["band"],
                                        "xyz_density_nll": float(nll), "hit_1pct": int(hit1), "hit_5pct": int(hit5)})
            if (i + 1) % 20 == 0 or i + 1 == len(dates):
                print(f"scores: {i + 1}/{len(dates)}  {day['date']}", flush=True)
    return results


def write_results(out, rows):
    sections = defaultdict(list)
    for row in rows:
        key = row["split"], row["group"], row["model"]
        sections[key].append(row)
        if row["group"] == "C+D" and row["band"] == 2:
            sections[row["split"], "C", row["model"]].append(row)
    summary, paired = [], []
    for (split, group, model), values in sorted(sections.items()):
        summary.append({"split": split, "group": group, "model": model, "alpha": values[0]["alpha"],
                        "events": len(values), "xyz_density_nll": np.mean([r["xyz_density_nll"] for r in values]),
                        "hits_1pct": sum(r["hit_1pct"] for r in values), "hits_5pct": sum(r["hit_5pct"] for r in values)})
        if model == "baseline":
            continue
        comparisons = ["baseline"]
        if model.startswith("multilevel"):
            comparisons.append(model.replace("multilevel", "direct"))
        for control in comparisons:
            control_rows = {r["event_id"]: r for r in sections[split, group, control]}
            assert set(control_rows) == {r["event_id"] for r in values}
            blocks = defaultdict(list)
            for row in values:
                blocks[row["date"][:7]].append(row["xyz_density_nll"] - control_rows[row["event_id"]]["xyz_density_nll"])
            sums = np.asarray([sum(blocks[key]) for key in sorted(blocks)])
            counts = np.asarray([len(blocks[key]) for key in sorted(blocks)])
            interval = ("", "")
            if len(sums) > 1:
                draw = np.random.default_rng(20261205).integers(len(sums), size=(3000, len(sums)))
                interval = np.quantile(sums[draw].sum(1) / counts[draw].sum(1), (0.025, 0.975))
            paired.append({"split": split, "group": group, "model": model, "control": control,
                           "events": len(values), "event_months": len(blocks),
                           "delta_xyz_density_nll": sums.sum() / counts.sum(), "q025": interval[0], "q975": interval[1],
                           "delta_hits_1pct": sum(r["hit_1pct"] - control_rows[r["event_id"]]["hit_1pct"] for r in values),
                           "delta_hits_5pct": sum(r["hit_5pct"] - control_rows[r["event_id"]]["hit_5pct"] for r in values)})
    spatial.atomic_csv(out / "event_scores.csv", rows)
    spatial.atomic_csv(out / "summary.csv", summary)
    spatial.atomic_csv(out / "paired_month_blocks.csv", paired)


def check_archived_baseline(rows):
    audit = {}
    for split, archive in (("main", REFERENCE / "event_scores.csv"),
                           ("extension", REFERENCE / "extension_93days" / "event_scores.csv")):
        original = {r["event_id"]: r for r in spatial.read_csv(archive) if r["model"] == "three_view"}
        current = {r["event_id"]: r for r in rows if r["model"] == "baseline" and r["group"] == "C+D"
                   and (r["split"] == "extension") == (split == "extension")}
        assert original.keys() == current.keys()
        errors = []
        mismatch = 0
        for event, row in current.items():
            previous = original[event]
            assert row["date"] == previous["date"]
            errors.append(abs(row["xyz_density_nll"] - float(previous["xyz_density_nll"])))
            mismatch += sum(row[key] != int(previous[key]) for key in ("hit_1pct", "hit_5pct"))
        assert max(errors) < 1e-4 and mismatch == 0, (split, max(errors), mismatch)
        audit[split] = {"events": len(errors), "max_absolute_density_nll_error": max(errors),
                        "budget_hit_mismatches": mismatch}
    return audit


def preservation_audit(dates, cache, ratios, selected):
    first = {split: next(i for i, row in enumerate(dates) if row["split"] == split) for split in COHORTS}
    evidence = []
    for split, i in first.items():
        p = cache[i].astype(np.float64)
        conditional_z = p / p.sum(0)
        for group, choices in selected.items():
            for model, alpha in choices.items():
                ratio = ratios.get(model, np.zeros_like(p[0]))
                q = tilt(p.copy(), ratio, alpha)
                error = np.max(np.abs(q / q.sum(0) - conditional_z))
                if float(error) > 1e-12:
                    raise ValueError(f"Vertical conditional probabilities changed: {error}")
                evidence.append({"split": split, "date": dates[i]["date"], "group": group,
                                 "model": model, "alpha": alpha, "max_abs_vertical_conditional_change": float(error),
                                 "absolute_sum_mass_error": abs(float(q.sum()) - 1.)})
    return evidence


def score(out, donor):
    with staged_outputs(out, "locked_weights.json") as pending:
        write_scores(out, pending, donor)
    print(f"Completed {out}", flush=True)


def write_scores(source, out, donor):
    torch.set_num_threads(4)
    verify_tilt()
    receipt = read_json(source / "inference_receipt.json")
    if (receipt["cohort_sha256"] != spatial.sha(source / "cohort.json")
            or receipt["axes_sha256"] != spatial.sha(source / "axes.npz")):
        raise ValueError("Forecast cohort or grid does not match its inference receipt")
    dates = read_json(source / "cohort.json")
    with np.load(source / "axes.npz", allow_pickle=False) as stored_axes:
        edges = [stored_axes[f"{axis}_edges"] for axis in "xyz"]
    cache_path = source / "mass_cache.npy"
    if "cache_sha256" in receipt and cache_digest(cache_path) != receipt["cache_sha256"]:
        raise ValueError("Forecast probability cache does not match its inference receipt")
    cache = np.load(cache_path, mmap_mode="r", allow_pickle=False)
    if list(cache.shape) != receipt["shape"] or cache.shape != (len(dates), *(len(axis) - 1 for axis in edges[::-1])):
        raise ValueError("Forecast cache, grid and cohort shapes differ")
    ratios = read_maps(donor, edges)
    x, y, z = (np.diff(axis) for axis in edges)
    volume = z[:, None, None] * y[None, :, None] * x[None, None, :]
    chosen, validation = choose(dates, cache, ratios, volume)
    spatial.atomic_csv(out / "validation_weights.csv", validation)
    spatial.atomic_json(out / "locked_weights.json", {"encoder": receipt["encoder_used"], "alphas": ALPHAS,
        "selected": chosen, "donor_prior_sha256": spatial.sha(donor), "scoring_script_sha256": spatial.sha(Path(__file__)),
        "selection": "Minimum mean reference 2022 XYZ density NLL for each prior and target group. Lower α breaks ties.",
        "formula": "pXYZ(v)*exp(alpha*[log(source mass XY)-log(same geometry baseline mass XY)]), then normalize.",
        "physical_interpretation": ("Preserves p(z|xy). A shared deterministic D−2 front factor cancels in the ratio "
             "up to a day-wise constant; the three-view forecast already uses the D−2 report. Conditional location only."),
        "validation_events": {"C+D": 36, "D": 6}, "extension_role": "Small frozen after-period stress test only"})
    print(json.dumps(chosen), flush=True)
    rows = evaluate(dates, cache, ratios, volume, chosen)
    diagnostic = {"vertical_conditional_check": preservation_audit(dates, cache, ratios, chosen)}
    if receipt["encoder_used"] == "convgru" and receipt["device"].startswith("cuda"):
        diagnostic["uncoupled_archived_replay"] = check_archived_baseline(rows)
    spatial.atomic_json(out / "model_validation.json", diagnostic)
    write_results(out, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "score"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--encoder", choices=("convgru", "selected"), default="convgru")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--donor", type=Path, default=DONOR)
    args = parser.parse_args()
    if args.stage == "predict":
        forecast(args.out, args.encoder, torch.device(args.device))
    else:
        score(args.out, args.donor)


if __name__ == "__main__":
    main()
