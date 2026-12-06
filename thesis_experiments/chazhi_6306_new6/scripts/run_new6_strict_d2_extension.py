"""Evaluate frozen reciprocal-view models on the 93-day 6306 catalogue extension."""

from __future__ import annotations

from collections import defaultdict
import json
import math

import numpy as np
import torch

import run_new6_strict_d2_spatial as spatial
from mining_features import build as mining_history
from run_new6_kde_matched_ablation import Candidate, cell_indices


EXTENSION = spatial.ROOT / "results/6306_frozen_temporal_extension_v1"
OUT = spatial.OUT / "extension_93days"
FIRST, LAST = "2024-01-19", "2024-04-20"


def attach_extension(context, edges):
    source = EXTENSION / "extension_events_local.csv"
    old_days = context["xy"].days
    new_days = np.arange(np.datetime64(FIRST), np.datetime64(LAST) + np.timedelta64(1, "D"))
    assert len(new_days) == 93 and np.datetime64(old_days[-1]) + np.timedelta64(1, "D") == new_days[0]
    days = np.concatenate((old_days, new_days.astype(str)))
    by_date = {str(day): i for i, day in enumerate(new_days)}
    raw = spatial.read_csv(source)
    assert len(raw) == len({row["event_id"] for row in raw}) == 610
    density_input = {}
    for name, dimensions in (("xy", (1, 2)), ("xz", (0, 2)), ("yz", (0, 1))):
        shape = tuple(len(edges[::-1][i]) - 1 for i in dimensions)
        density_input[name] = np.zeros((len(new_days), 2, *shape), dtype=np.int16)
    cases = defaultdict(list)
    catalogue = spatial.catalog_by_date(edges[::-1])
    domain_count = 0
    for row in raw:
        point = tuple(float(row[field]) for field in ("z_m", "local_y_m", "local_x_m"))
        cells = cell_indices(point, edges[::-1])
        assert (row["in_study_domain"] == "True") == (cells is not None)
        if cells is None:
            continue
        domain_count += 1
        assert cells == tuple(int(row[f"i{axis}"]) for axis in "zyx")
        band, date = int(row["energy_band"]), row["day"]
        i = by_date[date]
        for name, dimensions in (("xy", (1, 2)), ("xz", (0, 2)), ("yz", (0, 1))):
            density_input[name][i, int(band >= 2), *(cells[k] for k in dimensions)] += 1
        catalogue[np.datetime64(date), "AB" if band < 2 else "CD"].append(point)
        if band >= 2:
            cases[date].append(((row["source_row"], row["event_id"]), band, cells, point))
    assert domain_count == 595 and sum(map(len, cases.values())) == 10 and len(cases) == 8

    protocol = json.loads((spatial.OUT / "protocol.json").read_text(encoding="utf-8"))
    for name, counts in density_input.items():
        norm = protocol["training_setup"]["normalization"][name]
        window = np.log1p(counts.astype(np.float32))
        window -= np.asarray(norm["mean"], np.float32)[None, :, None, None]
        window /= np.asarray(norm["std"], np.float32)[None, :, None, None]
        context["frames"][name] = np.concatenate((context["frames"][name], window.astype(np.float16)))
    train_ids = context["xy"].splits["train"]
    combined_summaries, trace, _ = mining_history(days, train_ids, spatial.REFERENCE)
    np.testing.assert_array_equal(combined_summaries[:len(old_days)], context["summaries"])
    context["xy"].days = days
    context["summaries"] = combined_summaries
    context["trace"] = trace
    return cases, catalogue


def read_models(device, identity):
    models = {}
    for arm in spatial.ARMS:
        models[arm] = []
        for seed in spatial.SEEDS:
            model = spatial.SpatialModel(arm, seed).to(device).eval()
            path = spatial.OUT / "checkpoints" / f"{arm}_seed{seed}.pt"
            checkpoint = torch.load(path, map_location=device, weights_only=False)
            assert checkpoint["protocol_sha256"] == identity
            model.load_state_dict(checkpoint["model"])
            models[arm].append(model)
    return models


def summary(rows, forecasts):
    groups = (
        ("all_93", list(forecasts)),
        ("last_positive_advance_window", [d for d in forecasts if d <= "2024-02-25"]),
        ("after_last_positive_advance", [d for d in forecasts if d > "2024-02-25"]),
    )
    results = []
    for phase, dates in groups:
        count_nll = sum(float(forecasts[day]["poisson_nll"]) for day in dates)
        for method in ("KDE", *spatial.ARMS):
            for band in ("C+D", "D"):
                subset = [r for r in rows if r["model"] == method and r["date"] in dates
                          and (band == "C+D" or r["band"] == 3)]
                if not subset:
                    continue
                results.append({
                    "phase": phase, "days": len(dates), "model": method, "energy_group": band,
                    "events": len(subset),
                    "xyz_density_nll": float(np.mean([r["xyz_density_nll"] for r in subset])),
                    "hits_1pct": sum(r["hit_1pct"] for r in subset),
                    "hits_5pct": sum(r["hit_5pct"] for r in subset),
                    "cd_joint_count_and_cell_nll_per_day": (
                        (count_nll + sum(r["xyz_cell_nll"] for r in subset)) / len(dates)
                        if band == "C+D" else ""
                    ),
                })
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert (spatial.OUT / "training_complete.json").is_file()
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    identity = spatial.sha(spatial.OUT / "protocol.json")
    context, _ = spatial.make_context()
    grid = context["geo"]
    edges = (grid.x_edges, grid.y_edges, grid.z_edges)
    cases, catalogue = attach_extension(context, edges)
    model_values = spatial.static(context, device)
    physical_volume = (np.diff(edges[2])[:, None, None] * np.diff(edges[1])[None, :, None]
                       * np.diff(edges[0])[None, None, :])
    volume = torch.as_tensor(physical_volume, device=device)
    selected = [r for r in spatial.read_csv(spatial.OUT / "kde_validation.csv") if r["selected"] == "True"]
    assert len(selected) == 1
    choice = selected[0]
    candidate = Candidate(choice["source"], int(choice["horizontal_m"]), int(choice["vertical_m"]))
    models = read_models(device, identity)
    forecasts = {r["day"]: r for r in spatial.read_csv(EXTENSION / "daily_forecasts.csv")
                 if r["model"] == "cd_recent_rate"}
    assert len(forecasts) == 93 and sum(int(r["observed"]) for r in forecasts.values()) == 10
    indices = {str(day): i for i, day in enumerate(context["xy"].days)}
    rows = []
    with torch.inference_mode():
        for day, events in sorted(cases.items()):
            assert len(events) == int(forecasts[day]["observed"])
            baseline = spatial.dense_mass(spatial.kde_terms(day, catalogue, edges[::-1], candidate), physical_volume)
            predictions = {"KDE": torch.as_tensor(baseline, device=device)}
            for arm, group in models.items():
                predictions[arm] = torch.stack([
                    spatial.forward(model, context, indices[day], model_values, device)[0].exp()
                    for model in group
                ]).mean(0)
            for method, probability in predictions.items():
                for (key, band, cells, _), (nll, hit1, hit5) in zip(
                    events, spatial.score(probability, events, volume), strict=True,
                ):
                    rows.append({"date": day, "event_id": key[1], "source_row": key[0], "band": band,
                                 "model": method, "xyz_density_nll": nll,
                                 "xyz_cell_nll": nll - math.log(physical_volume[cells]),
                                 "hit_1pct": int(hit1), "hit_5pct": int(hit5)})
    spatial.atomic_csv(OUT / "event_scores.csv", rows)
    spatial.atomic_csv(OUT / "summary.csv", summary(rows, forecasts))
    spatial.atomic_json(OUT / "receipt.json", {
        "model_protocol_sha256": identity, "refitted_models": 0, "extension_dates": [FIRST, LAST],
        "extension_event_sha256": spatial.sha(EXTENSION / "extension_events_local.csv"),
        "count_forecast_sha256": spatial.sha(EXTENSION / "daily_forecasts.csv"),
        "historical_event_days_with_targets": len(cases), "cd_events": 10, "d_events": 1,
        "role": "Frozen-model stress test on new event marks from previously investigated report dates.",
        "catalogue_scope": "Historic archive through Jan 18, extended export thereafter; new export omits some old low-energy observations.",
    })
    print(OUT)


if __name__ == "__main__":
    main()
