"""Score complete common-grid spatial forecasts from the chronological Elk Creek experiments."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SHAPE = (30, 23, 7)
CELL_VOLUME = 100.0**3
CONTROLS = ("grid_recent_ab", "grid_unweighted", "grid_direct_cd", "grid_static")


def load_targets(path, cohort=None):
    with np.load(path, allow_pickle=False) as data:
        dates = data["dates"].astype(str)
        target = data["targets"]
        if cohort is not None:
            keep = data["cohort"].astype(str) == cohort
            dates, target = dates[keep], target[keep]
    if (not len(dates) or np.any(dates[1:] <= dates[:-1]) or target.shape != (len(dates), *SHAPE)
            or not np.issubdtype(target.dtype, np.integer) or np.any(target < 0) or not target.sum()):
        raise ValueError(f"Invalid or empty target catalogue: {path} {cohort}")
    return dates, target.reshape(len(dates), -1)


def load_fields(path, dates):
    forecasts = {}
    with np.load(path, allow_pickle=False) as data:
        archive_dates = data["dates"].astype(str)
        index = {key: i for i, key in enumerate(archive_dates)}
        if len(index) != len(archive_dates) or not set(dates).issubset(index):
            raise ValueError(f"Forecast date mismatch in {path}")
        selected = [index[key] for key in dates]
        for method in sorted(set(data.files) - {"dates"}):
            field = data[method]
            if field.shape != (len(index), *SHAPE):
                raise ValueError(f"Grid or axes mismatch for {path} {method}: {field.shape}")
            probabilities = field[selected].reshape(len(dates), -1).astype(float)
            sums = probabilities.sum(axis=1, keepdims=True)
            if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
                    or not np.allclose(sums, 1.0, atol=1e-6, rtol=0)):
                raise ValueError(f"Invalid probability mass in {path} {method}")
            forecasts[method] = probabilities / sums
    if not forecasts:
        raise ValueError(f"Empty probability archive: {path}")
    return forecasts


def nll_totals(field, target):
    day, cell = np.nonzero(target)
    mass = field[day, cell]
    if np.any(mass <= 0):
        raise ValueError("Prediction has zero mass at an observed event")
    return np.bincount(day, weights=-np.log(mass) * target[day, cell], minlength=len(target))


def choose_models(dates, target, statistics, neural, weights):
    if "grid_band" not in statistics or "grid_unweighted" not in statistics or statistics.keys() & neural.keys():
        raise ValueError("Expected distinct forecast names and the fixed band/unweighted models")
    total_events = int(target.sum())
    losses = {method: float(nll_totals(field, target).sum() / total_events)
              for method, field in {**statistics, **neural}.items()}
    best_simple = min((name for name in CONTROLS if name in statistics), key=losses.__getitem__)
    best_neural = min(sorted(neural), key=losses.__getitem__)
    blends = {}
    for name, baseline in (("simple_neural_blend", best_simple), ("band_neural_blend", "grid_band")):
        errors = {
            float(w): float(nll_totals((1 - w) * statistics[baseline] + w * neural[best_neural], target).sum() / total_events)
            for w in weights
        }
        blends[name] = {"statistical_arm": baseline, "neural_arm": best_neural,
                        "validation_nll_by_neural_weight": errors,
                        "neural_weight": min(errors, key=errors.__getitem__)}
    return {"validation_days": len(dates), "validation_events": total_events,
            "first_validation_day": str(dates[0]), "last_validation_day": str(dates[-1]),
            "validation_mass_nll_per_event": losses, "simple_reference": best_simple,
            "neural_reference": best_neural, "blends": blends}


def field_scores(field, target, budget):
    losses = nll_totals(field, target)
    order = np.argsort(-field, axis=1, kind="stable")
    hits = [np.take_along_axis(target, order[:, :int(field.shape[1] * cap)], axis=1).sum(axis=1)
            for cap in budget]
    return np.column_stack((losses, *hits))


def paired_intervals(dates, counts, comparison, lhs, rhs):
    delta = lhs - rhs
    time = dates.astype("datetime64[D]").astype(int)
    block_codes = {"calendar_month": dates.astype("datetime64[M]"),
                   "14_calendar_days": (time - time[0]) // 14, "7_calendar_days": (time - time[0]) // 7}
    for label, ids in block_codes.items():
        _, group = np.unique(ids, return_inverse=True)
        weights = np.bincount(group, weights=counts)
        block_scores = np.stack([np.bincount(group, weights=metric) for metric in delta.T], axis=1)
        low = high = [None] * delta.shape[1]
        if np.count_nonzero(weights) >= 2:
            draws = np.random.default_rng(6306).integers(0, len(weights), (10000, len(weights)))
            size = weights[draws].sum(axis=1)
            valid = size > 0
            samples = block_scores[draws[valid]].sum(axis=1) / size[valid, None]
            low, high = np.quantile(samples, [0.025, 0.975], axis=0)
        for i, metric in enumerate(("nll", "hit_1pct", "hit_2p5pct", "hit_5pct")):
            yield {"comparison": comparison, "metric": metric, "block": label, "blocks": len(weights),
                   "informative_blocks": int(np.count_nonzero(weights)), "events": int(counts.sum()),
                   "delta": float(delta[:, i].sum() / counts.sum()), "lo95": low[i], "hi95": high[i]}


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, neural_path):
    protocol = HERE / "head_to_head_protocol.json"
    spec = json.loads(protocol.read_text(encoding="utf-8"))
    stat_path = root / "statistical_fields.npz"
    grid_path = root / "grid_fields.npz"
    dates, target = load_targets(root / "development.npz", cohort="validation")
    statistics = {**load_fields(stat_path, dates), **load_fields(grid_path, dates)}
    selection = choose_models(dates, target, statistics, load_fields(neural_path, dates),
                              spec["neural_weight_grid"])
    selection["protocol_sha256"] = hashlib.sha256(protocol.read_bytes()).hexdigest()
    directory = root / "matched_comparison"
    directory.mkdir(exist_ok=True)
    freeze = directory / "validation_selection.json"
    locked = json.dumps(selection, indent=2, sort_keys=True) + "\n"
    if freeze.exists() and freeze.read_text(encoding="utf-8") != locked:
        raise ValueError("Validation choice differs from the existing lock")
    freeze.write_text(locked, encoding="utf-8")

    dates, target = load_targets(root / "test.npz")
    fields = {**load_fields(stat_path, dates), **load_fields(grid_path, dates), **load_fields(neural_path, dates)}
    for name, blend in selection["blends"].items():
        w = blend["neural_weight"]
        fields[name] = (1 - w) * fields[blend["statistical_arm"]] + w * fields[blend["neural_arm"]]
    counts = target.sum(axis=1)
    scores = {method: field_scores(field, target, spec["budgets"]) for method, field in fields.items()}
    simple = selection["simple_reference"]
    neural = selection["neural_reference"]
    nominated = [("grid_band", "grid_unweighted"), ("grid_band", neural), ("grid_band", simple),
                 ("grid_band", "simple_neural_blend"), ("band_neural_blend", "grid_band"),
                 ("simple_neural_blend", simple), ("band_mark", "unweighted"),
                 ("band_mark", "grid_band"), ("raw_mark", "band_mark")]
    comparison = [(lhs, rhs) for lhs, rhs in dict.fromkeys(nominated) if lhs in scores and rhs in scores and lhs != rhs]
    results = [dict(method=name, days=len(dates), scored_event_days=int(np.count_nonzero(counts)),
                    events=int(counts.sum()), mass_nll_per_event=float(data[:, 0].sum() / counts.sum()),
                    density_nll_per_event=float(data[:, 0].sum() / counts.sum() + np.log(CELL_VOLUME)),
                    hits_1pct=int(data[:, 1].sum()), hits_2p5pct=int(data[:, 2].sum()), hits_5pct=int(data[:, 3].sum()))
               for name, data in scores.items()]
    intervals = [row for lhs, rhs in comparison for row in
                 paired_intervals(dates, counts, f"{lhs}-{rhs}", scores[lhs], scores[rhs])]
    days = [dict(method=method, date=day, target_events=int(n), mass_nll_sum=float(values[0]),
                 hits_1pct=int(values[1]), hits_2p5pct=int(values[2]), hits_5pct=int(values[3]))
            for method, data in scores.items() for day, n, values in zip(dates, counts, data, strict=True)]
    write_rows(directory / "metrics.csv", results)
    write_rows(directory / "paired.csv", intervals)
    write_rows(directory / "daily.csv", days)
    print(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--neural-fields", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    run(root, (args.neural_fields or root / "neural/neural_fields.npz").resolve())
