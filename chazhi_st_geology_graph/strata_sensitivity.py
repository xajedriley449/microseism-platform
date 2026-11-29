"""Retrospective sensitivity of the static-geology adjustment to coal-roof Z offsets."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import run_experiment as trial
from run_experiment import kde, np
from geology_features import StaticGroups, centers, distances_to_segments

OUTPUT = trial.ROOT / "artifacts" / "strata" / "sensitivity"
OFFSETS = (0, -20, 20, -40, 40)
BASELINE = "A_KDE"
PLAN_ONLY = "B_plan_only"


def method(offset: int) -> str:
    return f"B_roof_z_{offset:+d}m"


def load_groups(axes_xyz, cad_path: Path, roof_path: Path):
    x, y = centers(axes_xyz[0]), centers(axes_xyz[1])
    shape_yx = (len(y), len(x))
    lattice = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
    by_kind = defaultdict(list)
    for row in kde.read_csv(cad_path):
        by_kind[row["kind"]].append([float(row[k]) for k in ("x1", "y1", "x2", "y2")])
    distances = {
        kind: distances_to_segments(lattice, segments).reshape(shape_yx)
        for kind, segments in by_kind.items()
    }
    with np.load(roof_path, allow_pickle=False) as source:
        roof = source["coal_roof_z_yx_m"]
        if not (
            np.array_equal(x, source["x_centers_m"])
            and np.array_equal(y, source["y_centers_m"])
            and roof.shape == shape_yx
            and np.isfinite(roof).any()
        ):
            raise ValueError("Coal roof grid does not match the shared XYZ grid")
    result = {PLAN_ONLY: StaticGroups.build(axes_xyz, distances)}
    result.update({
        method(offset): StaticGroups.build(axes_xyz, distances, roof + offset)
        for offset in OFFSETS
    })
    return result


def measure_field(mass, volume, axes_zyx, targets):
    """Use the same density sort and first budget-crossing cell as the main run."""
    indices = trial.target_indices(targets)
    flat_target = np.ravel_multi_index(indices, volume.shape)
    flat_volume = volume.ravel()
    density = (mass / volume).ravel()
    if not np.isclose(mass.sum(), 1, atol=1e-9) or not np.isfinite(density).all() or density.min() <= 0:
        raise ValueError("Invalid conditional mass")

    # A target is selected when the cumulative volume strictly ahead of
    # it is less than the budget. Stable ties favor lower flat indexes.
    prior_volumes = {}
    for index in np.unique(flat_target):
        target_density = density[index]
        earlier = density > target_density
        earlier[:index] |= density[:index] == target_density
        prior_volumes[index] = flat_volume[earlier].sum()
    prior = np.array([prior_volumes[i] for i in flat_target])
    nll = -np.log(density[flat_target])
    total_volume = flat_volume.sum()
    return [
        (budget, hit, nll.copy())
        for budget in trial.BUDGETS
        for hit in ((prior < budget * total_volume).astype(int),)
    ]


def evaluate(groups, fits, splits, catalog, axes_zyx, volume):
    results = []
    for split, days in splits.items():
        for day_index, (day, events) in enumerate(sorted(days.items()), start=1):
            _, mass = trial.base_field(day, catalog, axes_zyx, volume)
            fields = {BASELINE: mass}
            for name, group in groups.items():
                chosen, fixed, penalty, _ = fits[name]
                fields[name] = group.tilt(mass, chosen)
                if name != PLAN_ONLY:
                    fields[name + "_l2_0p1"] = fields[name] if penalty == 0.1 else group.tilt(mass, fixed)
            cache = {}
            for name, field in fields.items():
                if id(field) not in cache:
                    scores = measure_field(field, volume, axes_zyx, events)
                    if day_index == 1:
                        direct = trial.measure_field(field, volume, axes_zyx, events)
                        hits = np.concatenate([s[1] for s in scores])
                        assert np.array_equal(hits, [r[2] for r in direct])
                    cache[id(field)] = scores
                for budget, hits, losses in cache[id(field)]:
                    for event, hit, loss in zip(events, hits, losses, strict=True):
                        results.append({
                            "split": split, "date": day, "method": name,
                            "event_id": event["event_id"], "source_row": event["source_row"],
                            "energy_band": event["energy_band"], "budget": budget,
                            "hit": int(hit), "density_nll": float(loss),
                        })
            if day_index % 20 == 0 or day_index == len(days):
                print(f"{split}: {day_index}/{len(days)} active days scored", flush=True)
    return results


def summarize(results):
    grouped = defaultdict(list)
    for row in results:
        grouped[row["split"], row["method"], row["budget"]].append(row)
    return [
        {
            "split": split, "method": name, "budget": budget,
            "n_events": len(rows), "n_days": len({r["date"] for r in rows}),
            "hit_count": sum(r["hit"] for r in rows),
            "mean_density_nll": np.mean([r["density_nll"] for r in rows]).item(),
        }
        for (split, name, budget), rows in sorted(grouped.items())
    ]


def bootstrap(results):
    grouped = defaultdict(dict)
    for row in results:
        if row["split"] == "evaluation":
            grouped[row["budget"], row["method"]][row["event_id"]] = row
    months = np.arange(np.datetime64("2023-01"), np.datetime64("2024-02"), np.timedelta64(1, "M")).astype(str)
    rng = np.random.default_rng(kde.BOOTSTRAP_SEED)
    selected = rng.integers(0, len(months), size=(kde.RESAMPLES, len(months)))
    output = []
    for budget in trial.BUDGETS:
        for offset in OFFSETS:
            first = method(offset)
            for reference in (BASELINE, PLAN_ONLY, method(0)):
                if reference == first:
                    continue
                one = grouped[budget, first]
                two = grouped[budget, reference]
                assert one.keys() == two.keys()
                index = np.searchsorted(months, [r["date"][:7] for r in one.values()])
                counts = np.bincount(index, minlength=len(months))[selected].sum(axis=1)
                valid = counts > 0
                for metric in ("density_nll", "hit"):
                    differences = np.array([row[metric] - two[k][metric] for k, row in one.items()])
                    sums = np.bincount(index, weights=differences, minlength=len(months))
                    draws = sums[selected].sum(axis=1)[valid] / counts[valid]
                    low, high = np.quantile(draws, [0.025, 0.975])
                    output.append({
                        "budget": budget, "method": first, "reference": reference, "metric": metric,
                        "n_events": len(differences), "mean_delta": differences.mean(),
                        "ci95_low": low, "ci95_high": high,
                    })
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=trial.ROOT / "experiment_config.json")
    config_path = parser.parse_args().config
    config = json.loads(config_path.read_text(encoding="utf-8"))
    inputs = {k: trial.ROOT / v for k, v in config["inputs"].items()}
    axes_xyz = kde.domain_axes(kde.DOMAIN)
    axes_zyx = tuple(reversed(axes_xyz))
    volume = kde.measures(*axes_xyz)["XYZ"]
    catalog = kde.catalog_by_date(axes_zyx)
    train, _ = trial.load_training(axes_zyx)
    splits = {name: kde.target_events(name, axes_zyx) for name in ("validation", "evaluation")}
    groups = load_groups(axes_xyz, inputs["cad_segments"], inputs["coal_roof_npz"])
    fits = trial.fit_static(groups, train, splits["validation"], catalog, axes_zyx, volume)
    print("Selected penalties:", {name: selected[2] for name, selected in fits.items()}, flush=True)
    results = evaluate(groups, fits, splits, catalog, axes_zyx, volume)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    trial.write_csv(OUTPUT / "event_metrics.csv", results)
    trial.write_csv(OUTPUT / "summary_metrics.csv", summarize(results))
    trial.write_csv(OUTPUT / "paired_month_bootstrap.csv", bootstrap(results))
    sources = (config_path, inputs["cad_segments"], inputs["coal_roof_npz"], kde.DOMAIN, kde.CANONICAL, kde.EVENTS)
    kde.write_json(OUTPUT / "run_metadata.json", {
        "mode": "retrospective_proxy_only",
        "z_shift_definition": "offset added only to the conditional coal roof; event/grid elevations unchanged",
        "offsets_m": OFFSETS,
        "training_events": sum(map(len, train.values())),
        "bound_evaluation_events": {name: sum(map(len, days.values())) for name, days in splits.items()},
        "selected_penalties": {
            name: {"selected_l2": selected[2], "candidates": selected[3]} for name, selected in fits.items()
        },
        "input_sha256": {str(path.resolve()): kde.sha256(path) for path in sources},
        "script_sha256": {
            path.name: kde.sha256(path)
            for path in (Path(__file__), Path(trial.__file__), trial.ROOT / "geology_features.py")
        },
    })
    print(f"Wrote {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
