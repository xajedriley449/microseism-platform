"""Energy-weighted spatial scoring on the frozen 1208 pilot cohort."""

from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from spatial_pilot_metrics import HISTORY_UNIFORM_FLOOR, evaluate_log_mass


FROZEN_ARM = "frozen_XYZ"
HEIGHT_ARM = "height_weighted_XYZ"
RAW_ARM = "raw_9d_energy_hotspot"
ARMS = (FROZEN_ARM, HEIGHT_ARM, RAW_ARM)
SPLITS = ("validation", "evaluation")
HEIGHT_BANDS = 5
PRIOR_EVENTS = 20


def _event_energies(event_ids, energy_by_id):
    energies = np.asarray([energy_by_id[event_id] for event_id in event_ids], dtype=np.float64)
    if not np.all(np.isfinite(energies)) or np.any(energies <= 0):
        raise ValueError("Every included C+D event needs a positive, finite energy in joules")
    return energies


def fit_height_marks(data, energy_by_id):
    """Fit the 6306 five-band, 20-pseudoevent mark prior on 1208 training targets."""
    targets = [data.days[day] for day in data.splits["train"]]
    if not targets:
        raise ValueError("The height mark fit requires training targets")
    elevations = np.concatenate([day.cd_xyz_m[:, 2] for day in targets])
    energies = _event_energies(
        [event_id for day in targets for event_id in day.cd_event_ids], energy_by_id
    )
    if not energies.size or elevations.shape != energies.shape:
        raise ValueError("Training elevations and energy marks must refer to the same C+D events")

    edges = np.asarray(data.edges["Z"], dtype=np.float64)
    if not np.all(np.isfinite(elevations)) or np.any(
        (elevations < edges[0]) | (elevations > edges[-1])
    ):
        raise ValueError("A training event elevation is outside the pilot grid")
    bounds = np.linspace(edges[0], edges[-1], HEIGHT_BANDS + 1)
    ids = np.minimum(np.searchsorted(bounds, elevations, side="right") - 1, HEIGHT_BANDS - 1)
    counts = np.bincount(ids, minlength=HEIGHT_BANDS)
    sums = np.bincount(ids, weights=energies, minlength=HEIGHT_BANDS)
    global_mean = float(energies.mean())
    means = (sums + PRIOR_EVENTS * global_mean) / (counts + PRIOR_EVENTS)

    # A 5 m voxel at a band boundary takes a thickness-weighted mark.
    lower = np.maximum(edges[:-1, None], bounds[None, :-1])
    upper = np.minimum(edges[1:, None], bounds[None, 1:])
    overlap = np.maximum(upper - lower, 0) / np.diff(edges)[:, None]
    np.testing.assert_allclose(overlap.sum(axis=1), 1, rtol=0, atol=1e-12)
    z_marks = overlap @ (means / global_mean)
    return {
        "rule": "five equal-height bands; 20 pseudoevents per band from the training C+D global mean",
        "training_days": len(targets),
        "training_events": int(energies.size),
        "training_total_energy_j": float(energies.sum()),
        "training_global_j_per_event": global_mean,
        "training_top_event_energy_share": float(energies.max() / energies.sum()),
        "prior_pseudoevents": PRIOR_EVENTS,
        "bands": [
            {
                "band": i + 1,
                "min_z_m": float(bounds[i]),
                "max_z_m": float(bounds[i + 1]),
                "train_events": int(counts[i]),
                "train_energy_j": float(sums[i]),
                "shrunk_j_per_event": float(means[i]),
                "relative_weight": float(means[i] / global_mean),
            }
            for i in range(HEIGHT_BANDS)
        ],
        "z_edges_m": edges.tolist(),
        "log_mark_by_z": np.log(z_marks).tolist(),
    }


def height_weighted_log_mass(log_p_zyx, profile):
    """Return log q for q proportional to frozen p times the height mark."""
    log_p = np.asarray(log_p_zyx)
    marks = np.asarray(profile["log_mark_by_z"], dtype=np.float64)
    if log_p.ndim != 3 or log_p.shape[0] != len(marks) or not np.all(np.isfinite(marks)):
        raise ValueError("Height weights must match the Z dimensions of the frozen field")
    dtype = np.result_type(log_p.dtype, np.float32)
    weighted = np.add(log_p, marks[:, None, None], dtype=dtype)
    peak = float(weighted.max())
    if not math.isfinite(peak):
        raise ValueError("The weighted field has NaN, +inf or no finite log mass")
    flat = weighted.ravel()
    block = 262_144
    total = 0.0
    for start in range(0, flat.size, block):
        shifted = np.subtract(flat[start : start + block], peak, dtype=np.float64)
        np.exp(shifted, out=shifted)
        total += float(shifted.sum())
    weighted -= peak + math.log(total)
    return weighted


def raw_energy_log_mass(data, day, energy_by_id):
    """Previous-nine-day C+D joule histogram with a 1e-4 uniform volume floor."""
    indices = []
    energies = []
    history = data.days[day].history_days
    if len(history) != 9 or any(prior >= day for prior in history):
        raise ValueError("The natural baseline requires nine completed causal history dates")
    for prior in history:
        events = data.catalog_days[prior]
        mask = events.bands >= 2
        indices.append(events.zyx[mask])
        ids = [event_id for event_id, included in zip(events.event_ids, mask) if included]
        energies.append(_event_energies(ids, energy_by_id))
    total_cells = math.prod(data.shape)
    weights = np.concatenate(energies)
    if not weights.size:
        return np.full(data.shape, -math.log(total_cells), dtype=np.float32)
    raw_cells = np.ravel_multi_index(np.concatenate(indices).T, data.shape)
    keys, inverse = np.unique(raw_cells, return_inverse=True)
    sums = np.bincount(inverse, weights=weights)
    mass = np.full(total_cells, HISTORY_UNIFORM_FLOOR / total_cells, dtype=np.float32)
    mass[keys] += (1 - HISTORY_UNIFORM_FLOOR) * sums / weights.sum()
    np.log(mass, out=mass)
    return mass.reshape(data.shape)


def score_energy_field(data, day, log_mass, arm, seed, energy_by_id, *, projections=False):
    """Apply the same stable density masks as the event-count pilot."""
    if arm not in ARMS:
        raise ValueError(f"Unknown energy spatial arm: {arm}")
    target = data.days[day]
    if not target.n_cd:
        return []
    if np.shape(log_mass) != data.shape:
        raise ValueError("Input log field is not on the frozen spatial pilot grid")
    edges = [np.asarray(data.edges[axis], dtype=np.float64) for axis in "XYZ"]
    origin = tuple(axis[0] for axis in edges)
    spacing = float(edges[0][1] - edges[0][0])
    if not all(np.allclose(np.diff(axis), spacing, rtol=0, atol=1e-12) for axis in edges):
        raise ValueError("Energy spatial scoring requires equal cells in the three directions")
    energies = dict(zip(target.cd_event_ids, _event_energies(target.cd_event_ids, energy_by_id)))
    rows = evaluate_log_mass(
        log_mass, target.cd_xyz_m, target.cd_zyx, target.cd_event_ids,
        origin_xyz=origin, cell_m=spacing,
    )
    return [
        {
            "arm": arm,
            "seed": seed,
            "split": target.split,
            "date": day,
            "energy_j": float(energies[row["event_id"]]),
            **row,
        }
        for row in rows
        if projections or row["view"] == "XYZ"
    ]


def _hit(value):
    if value in (True, "True", "1"):
        return 1
    if value in (False, "False", "0"):
        return 0
    raise ValueError(f"Invalid fixed-budget hit value: {value!r}")


def _aligned_rows(rows):
    groups = defaultdict(dict)
    for row in rows:
        split, view = row["split"], row["view"]
        seed = str(row["seed"])
        arm = row["arm"]
        energy = float(row["energy_j"])
        nll = float(row["density_nll"])
        if (
            split not in SPLITS or view not in ("XYZ", "XY", "XZ", "YZ")
            or arm not in ARMS or not math.isfinite(nll)
            or not math.isfinite(energy) or energy <= 0
            or (arm == RAW_ARM) != (seed == "baseline")
        ):
            raise ValueError("Invalid event energy score or seed grouping")
        table = groups[split, view, arm, seed]
        key = (row["date"], row["event_id"])
        if key in table:
            raise ValueError(f"Duplicate energy score for {split}/{view}/{arm}/{seed}/{key}")
        hits = (_hit(row["hit_5"]), _hit(row["hit_10"]))
        if hits[0] > hits[1]:
            raise ValueError(f"The 5% selection must be contained in the 10% selection: {key}")
        table[key] = (energy, nll, *hits)

    views = {view for _, view, _, _ in groups}
    seeds = {seed for _, _, arm, seed in groups if arm == FROZEN_ARM}
    if "XYZ" not in views or not seeds:
        raise ValueError("Spatial reporting requires XYZ and at least one frozen field seed")
    expected = {
        (split, view, arm, seed)
        for split in SPLITS
        for view in views
        for arm in ARMS
        for seed in (("baseline",) if arm == RAW_ARM else seeds)
    }
    if expected != set(groups):
        raise ValueError("The energy spatial report requires every split, arm, view and seed")
    for split in SPLITS:
        source = groups[split, "XYZ", RAW_ARM, "baseline"]
        energy_by_key = {key: score[0] for key, score in source.items()}
        for (row_split, _, _, _), group in groups.items():
            if row_split == split and energy_by_key != {key: score[0] for key, score in group.items()}:
                raise ValueError(f"Unmatched event keys or energies across {split} comparisons")
    return groups


def _daily_scores(group):
    by_day = defaultdict(list)
    for (day, _), value in group.items():
        by_day[day].append(value)
    output = []
    for day, values in sorted(by_day.items()):
        a = np.asarray(values, dtype=np.float64)
        energy = math.fsum(a[:, 0])
        output.append({
            "date": day,
            "events": len(values),
            "energy_j": energy,
            "energy_weighted_density_nll": float(np.dot(a[:, 0], a[:, 1]) / energy),
            "joules_hit_5": float(np.dot(a[:, 0], a[:, 2])),
            "joules_hit_10": float(np.dot(a[:, 0], a[:, 3])),
            "energy_capture_5": float(np.dot(a[:, 0], a[:, 2]) / energy),
            "energy_capture_10": float(np.dot(a[:, 0], a[:, 3]) / energy),
        })
    return output


def _pool_days(days):
    total = math.fsum(row["energy_j"] for row in days)
    hit_5 = math.fsum(row["joules_hit_5"] for row in days)
    hit_10 = math.fsum(row["joules_hit_10"] for row in days)
    return {
        "active_days": len(days),
        "events": sum(row["events"] for row in days),
        "energy_j": total,
        "energy_weighted_density_nll": math.fsum(
            row["energy_j"] * row["energy_weighted_density_nll"] for row in days
        ) / total,
        "joules_hit_5": hit_5,
        "joules_hit_10": hit_10,
        "energy_capture_5": hit_5 / total,
        "energy_capture_10": hit_10 / total,
        "equal_day_energy_weighted_density_nll": float(np.mean(
            [row["energy_weighted_density_nll"] for row in days]
        )),
        "equal_day_energy_capture_5": float(np.mean([row["energy_capture_5"] for row in days])),
        "equal_day_energy_capture_10": float(np.mean([row["energy_capture_10"] for row in days])),
    }


def _summaries(groups):
    omitted = {}
    for split in SPLITS:
        biggest = defaultdict(float)
        for (day, _), (energy, *_) in groups[split, "XYZ", RAW_ARM, "baseline"].items():
            biggest[day] = max(biggest[day], energy)
        omitted[split] = sorted(biggest, key=lambda day: (-biggest[day], day))[:3]
    daily = []
    by_seed = []
    for (split, view, arm, seed), scores in sorted(groups.items()):
        identity = dict(split=split, view=view, arm=arm)
        days = _daily_scores(scores)
        daily.extend({**identity, "seed": seed, **row} for row in days)
        subsets = {
            "all": days,
            "exclude_top3_event_days": [row for row in days if row["date"] not in omitted[split]],
        }
        for subset, selected in subsets.items():
            if selected:
                by_seed.append({**identity, "seed": seed, "subset": subset, **_pool_days(selected)})

    combined = defaultdict(list)
    for row in by_seed:
        label = (row["split"], row["view"], row["arm"], row["subset"])
        combined[label].append(row)
    pooled = [
        {
            "split": split, "view": view, "arm": arm, "subset": subset, "seeds": len(group),
            **{key: group[0][key] for key in ("active_days", "events", "energy_j")},
            **{
                key: float(np.mean([row[key] for row in group]))
                for key in group[0]
                if key.startswith(("energy_weighted_", "joules_hit_", "energy_capture_", "equal_day_"))
            },
        }
        for (split, view, arm, subset), group in combined.items()
    ]
    return daily, by_seed, pooled, omitted


def _write_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def write_spatial_report(folder, rows, profile):
    """Save matched energy scores and select one spatial rule using validation XYZ."""
    rows = list(rows)
    daily, by_seed, pooled, omitted = _summaries(_aligned_rows(rows))
    validation = {
        row["arm"]: row["energy_weighted_density_nll"]
        for row in pooled
        if row["split"] == "validation" and row["view"] == "XYZ" and row["subset"] == "all"
    }
    selection = {
        "selected_rule": min(ARMS, key=validation.__getitem__),
        "selection_split": "validation",
        "selection_view": "XYZ",
        "selection_metric": "global catalog-energy-weighted spatial density NLL",
        "validation_energy_weighted_density_nll": validation,
        "tie_order": list(ARMS),
        "evaluation_used_for_selection": False,
        "excluded_top3_single_event_days": omitted,
    }
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _write_csv(folder / "event_scores.csv", rows)
    _write_csv(folder / "daily_spatial_energy.csv", daily)
    _write_csv(folder / "spatial_energy_metrics_by_seed.csv", by_seed)
    _write_csv(folder / "spatial_energy_metrics.csv", pooled)
    _write_csv(folder / "height_profile.csv", profile["bands"])
    _write_json(folder / "height_profile.json", profile)
    _write_json(folder / "selection_spatial.json", selection)
    return {**selection, "metrics": pooled}
