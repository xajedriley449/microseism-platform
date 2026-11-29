"""Conditional energy allocation using frozen T and a training-only height profile."""

from __future__ import annotations

from collections import defaultdict
import csv
from datetime import date, timedelta
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from spatial_metric_repair import domain_axes, event_index, measures

OUT = ROOT / "results/new6_energy_height_pilot_v1"
CATALOG = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
KEYS = ROOT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
MANIFEST = ROOT / "imported_results/triview_joint_field_v1/fields_manifest.csv"
FIELD_ROOT = ROOT.parent / "chazhi_6306_new4"
DAILY = ROOT / "results/new6_daily_energy_pilot_v1/daily_predictions.csv"
DAILY_SELECTION = DAILY.with_name("selection.json")
REFERENCE = KEYS.with_name("evaluation_actual_baselines.csv")
METHODS = ("frozen_T", "height_weighted_T")
BUDGETS = (0.05, 0.10)
EXPECTED = {"validation": (29, 36), "evaluation": (107, 139)}
BINS = 5
SHRINKAGE = 20


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, payload):
    (OUT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assemble_events(axes_xyz):
    domain = json.loads(DOMAIN.read_text(encoding="utf8"))
    train_start = (date.fromisoformat(domain["calendar"][0]) + timedelta(days=9)).isoformat()
    train_end = domain["splits"]["train_end"]
    c_min = domain["energy_edges_j"][1]
    by_key, training = {}, []
    for row in read_csv(CATALOG):
        day = row["timestamp"][:10]
        energy = float(row["energy_j"])
        coords = tuple(float(row[field]) for field in ("local_x_m", "local_y_m", "z_m"))
        if energy < c_min or not all(edges[0] <= x <= edges[-1] for x, edges in zip(coords, axes_xyz)):
            continue
        key = (row["source_row"], row["event_id"])
        assert key not in by_key
        by_key[key] = (day, energy, coords, int(row["energy_band"]))
        if train_start <= day <= train_end:
            training.append((coords[-1], energy))
    assert len(training) == 515
    targets = {split: defaultdict(list) for split in EXPECTED}
    seen = set()
    for row in read_csv(KEYS):
        key = (row["source_row"], row["event_id"])
        day, energy, coords, band = by_key[key]
        supplied = tuple(float(row[f"{axis}_m"]) for axis in "xyz")
        assert key not in seen and day == row["date"] and supplied == coords and band == int(row["energy_band"])
        seen.add(key)
        ix_iy_iz = tuple(min(int(np.searchsorted(edges, x, side="right") - 1), len(edges) - 2)
                         for x, edges in zip(coords, axes_xyz))
        assert ix_iy_iz[::-1] == event_index(row, "XYZ")
        targets[row["split"]][day].append({"split": row["split"], "date": day, "source_row": key[0], "event_id": key[1],
                                           "band": band, "energy_j": energy, "iz": row["iz"], "iy": row["iy"], "ix": row["ix"]})
    for split, groups in targets.items():
        assert (len(groups), sum(map(len, groups.values()))) == EXPECTED[split]
    return training, targets


def fit_profile(training, ze):
    bands = np.linspace(ze[0], ze[-1], BINS + 1)
    heights, energies = np.array(training).T
    ids = np.minimum(np.searchsorted(bands, heights, side="right") - 1, BINS - 1)
    counts = np.bincount(ids, minlength=BINS)
    sums = np.bincount(ids, weights=energies, minlength=BINS)
    global_mean = energies.mean()
    band_means = (sums + SHRINKAGE * global_mean) / (counts + SHRINKAGE)
    # At a band boundary inside a voxel, mix the two weights by true occupied thickness.
    lower = np.maximum(ze[:-1, None], bands[None, :-1])
    upper = np.minimum(ze[1:, None], bands[None, 1:])
    shares = np.maximum(upper - lower, 0) / np.diff(ze)[:, None]
    np.testing.assert_allclose(shares.sum(1), 1.0, atol=1e-14, rtol=0)
    weights = shares @ (band_means / global_mean)
    rows = [{"band": i + 1, "min_z_m": bands[i], "max_z_m": bands[i + 1], "train_events": count,
             "train_energy_j": sums[i], "shrunk_j_per_event": band_means[i], "relative_weight": band_means[i] / global_mean}
            for i, count in enumerate(counts)]
    assert np.isfinite(weights).all() and (weights > 0).all()
    return weights[:, None, None], rows


def field_groups():
    groups = defaultdict(list)
    for row in read_csv(MANIFEST):
        if row["arm"] == "T":
            groups[row["split"], row["date"]].append(row)
    for rows in groups.values():
        assert len(rows) == 3 and {int(r["seed"]) for r in rows} == {42, 43, 44}
    return groups


def load_frozen_t(rows, shape):
    p = np.zeros(shape, dtype=np.float64)
    for row in rows:
        path = FIELD_ROOT / row["path"]
        contents = path.read_bytes()
        assert hashlib.sha256(contents).hexdigest() == row["sha256"], path
        with np.load(io.BytesIO(contents)) as archive:
            field = archive["probability"]
            assert field.shape == shape and np.isfinite(field).all() and float(field.min()) >= 0
            p += field
    p /= len(rows)
    p /= p.sum()
    return p


def score_split(split, targets, groups, weights, daily, volume):
    rows, max_error, field_count = [], 0.0, 0
    budget_limits = np.array(BUDGETS) * volume.sum()
    flat_volume = volume.ravel()
    for day, events in sorted(targets[split].items()):
        group = groups[split, day]
        p = load_frozen_t(group, volume.shape)
        field_count += len(group)
        q = p * weights
        q /= q.sum()
        total = daily[split, day]
        assert 0 < total < np.inf
        cells = tuple(np.array([int(event[key]) for event in events]) for key in ("iz", "iy", "ix"))
        flat_ids = np.ravel_multi_index(cells, volume.shape)
        for method, field in zip(METHODS, (p, q)):
            max_error = max(max_error, abs(total * field.sum() - total))
            density = field / volume
            # Stable descending sort preserves the original flat cell order on ties.
            order = np.argsort(-density.ravel(), kind="stable")
            cumulative = np.cumsum(flat_volume[order])
            cutoffs = np.searchsorted(cumulative, budget_limits, side="left") + 1
            assert np.all(cumulative[cutoffs - 1] >= budget_limits) and np.all(cumulative[cutoffs - 2] < budget_limits)
            hit_5, hit_10 = (np.isin(flat_ids, order[:n]) for n in cutoffs)
            for event, nll, h5, h10 in zip(events, -np.log(np.maximum(density[cells], 1e-300)), hit_5, hit_10):
                rows.append({**event, "method": method, "daily_total_j": total,
                             "density_nll": nll, "hit_5": int(h5), "hit_10": int(h10)})
    return rows, max_error, field_count


def subset_rows(rows):
    largest = {}
    for row in rows:
        day = row["date"]
        largest[day] = max(largest.get(day, 0.0), row["energy_j"])
    top3 = sorted(largest, key=lambda d: (-largest[d], d))[:3]
    d_days = {row["date"] for row in rows if row["band"] == 3}
    return {"all": rows, "exclude_top3_event_days": [r for r in rows if r["date"] not in top3],
            "exclude_D_days": [r for r in rows if r["date"] not in d_days]}


def summarize(split_rows):
    summary = []
    for split, rows in split_rows.items():
        for subset, group in subset_rows(rows).items():
            for method in METHODS:
                chosen = [r for r in group if r["method"] == method]
                energy = np.array([r["energy_j"] for r in chosen])
                nll = np.array([r["density_nll"] for r in chosen])
                summary.append({"split": split, "subset": subset, "method": method, "days": len({r["date"] for r in chosen}),
                                "events": len(chosen), "energy_j": energy.sum(), "energy_weighted_density_nll": np.average(nll, weights=energy),
                                "event_density_nll": nll.mean(),
                                **{f"energy_share_{n}": np.average([r[f"hit_{n}"] for r in chosen], weights=energy) for n in (5, 10)},
                                **{f"event_share_{n}": np.mean([r[f"hit_{n}"] for r in chosen]) for n in (5, 10)}})
    return summary


def monthly_intervals(split, rows):
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["date"], row["source_row"], row["event_id"])
        assert row["method"] not in pairs[key]
        pairs[key][row["method"]] = row
    months = [f"2022-{i:02}" for i in range(1, 13)] if split == "validation" else [f"2023-{i:02}" for i in range(1, 13)] + ["2024-01"]
    mapping = {month: i for i, month in enumerate(months)}
    monthly = np.zeros((len(months), 4))
    metrics = ("density_nll", "hit_5", "hit_10")
    for (day, _, _), pair in pairs.items():
        p, q = (pair[method] for method in METHODS)
        energy = p["energy_j"]
        assert energy == q["energy_j"]
        monthly[mapping[day[:7]]] += energy * np.array([1, *[q[key] - p[key] for key in metrics]])
    rng = np.random.default_rng(20261121)
    sampled = monthly[rng.integers(len(months), size=(2000, len(months)))].sum(1)
    sampled = sampled[sampled[:, 0] > 0]
    return [{"split": split, "contrast": "height_weighted_T_minus_frozen_T", "metric": metric,
             "q025": low, "median": middle, "q975": high, "effective_resamples": len(sampled)}
            for i, metric in enumerate(("energy_weighted_density_nll", "energy_share_5", "energy_share_10"), start=1)
            for low, middle, high in [np.quantile(sampled[:, i] / sampled[:, 0], (0.025, 0.5, 0.975))]]


def write_summary(summary, selected):
    text = ["# 冻结日总量后的高度能量分配试验", "",
            f"验证期按能量加权空间密度 NLL 选择 `{selected}`。各组沿用同一日总能量，比较事件日内的三维能量分配。",
            "高度组把训练期事件按五个等高带汇总，并用 20 个伪事件向训练期总体单次均值收缩。",
            "下表的捕获率以选区内实际能量占目录记录能量的比例计算，按真实体积预算排序。", "",
            "| 分期 | 方案 | 能量加权空间密度 NLL | 5% 体积能量捕获 | 10% 体积能量捕获 |",
            "|---|---|---:|---:|---:|"]
    for r in summary:
        if r["subset"] == "all":
            text.append(f"| {r['split']} | {r['method']} | {r['energy_weighted_density_nll']:.4f} | "
                        f"{r['energy_share_5']:.2%} | {r['energy_share_10']:.2%} |")
    text.extend(["", "剔除三个最大单事件所在日期或全部 D 级事件日的诊断见 `metrics.csv`。",
                 "空间检验沿用既有目录事件日。日总量强弱与空间分配优劣分别计分。", ""])
    (OUT / "阶段小结.md").write_text("\n".join(text), encoding="utf8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sources = (CATALOG, DOMAIN, KEYS, MANIFEST, DAILY, DAILY_SELECTION, REFERENCE, Path(__file__))
    hashes = {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}
    write_json("protocol.json", {"sources_sha256": hashes, "T": "frozen average of seed 42/43/44 and normalized",
                                 "candidate": "q ∝ p × five equal-height marks with overlap-weighted cell mapping",
                                 "mark_fit": "515 eligible training events; shrink by 20 pseudo-events toward global mean",
                                 "daily_total": "same selected frozen HM mean daily energy for each spatial rule",
                                 "selection": "validation energy-weighted XYZ density NLL, ties favor frozen_T",
                                 "budgets": list(BUDGETS), "expected": EXPECTED,
                                 "tail": "omit largest-individual-event top 3 distinct dates or all dates with D events"})
    axes = domain_axes(DOMAIN)
    volume = measures(*axes)["XYZ"]
    training, targets = assemble_events(axes)
    weights, bands = fit_profile(training, axes[2])
    write_csv("height_profile.csv", bands)
    groups = field_groups()
    assert set(groups) == {(split, day) for split, events in targets.items() for day in events}
    mark = json.loads(DAILY_SELECTION.read_text(encoding="utf8"))["selected_rule"]
    daily = {(r["split"], r["date"]): float(r["predicted_j"]) for r in read_csv(DAILY)
             if r["count_source"] == "HM_mean" and r["energy_rule"] == mark}
    assert len(daily) == 365 + 383

    val, val_error, val_count = score_split("validation", targets, groups, weights, daily, volume)
    val_nll = {r["method"]: r["energy_weighted_density_nll"] for r in summarize({"validation": val}) if r["subset"] == "all"}
    selected = min(METHODS, key=val_nll.__getitem__)
    write_json("selection.json", {"selected_rule": selected, "validation_energy_weighted_density_nll": val_nll,
                                  "evaluation_used_for_selection": False, "daily_energy_rule": mark})
    print(f"Validation frozen as {selected}", flush=True)
    evaluation, eval_error, eval_count = score_split("evaluation", targets, groups, weights, daily, volume)
    summary = summarize({"validation": val, "evaluation": evaluation})
    reference = [r for r in read_csv(REFERENCE) if r["method"] == "T" and r["view"] == "XYZ"]
    baseline = next(r for r in summary if r["split"] == "evaluation" and r["subset"] == "all" and r["method"] == "frozen_T")
    budgets_seen = set()
    for r in reference:
        budget = float(r["budget"])
        if budget in BUDGETS:
            budgets_seen.add(budget)
            assert np.isclose(baseline[f"event_share_{int(budget*100)}"], float(r["coverage"]), rtol=0, atol=1e-12)
            assert np.isclose(baseline["event_density_nll"], float(r["density_nll"]), rtol=0, atol=1e-8)
    assert budgets_seen == set(BUDGETS) and max(val_error, eval_error) < 1e-8
    assert val_count + eval_count == 408
    assert hashes == {p.relative_to(ROOT).as_posix(): sha256(p) for p in sources}
    write_csv("event_scores.csv", val + evaluation)
    write_csv("metrics.csv", summary)
    write_csv("monthly_bootstrap.csv", monthly_intervals("validation", val) + monthly_intervals("evaluation", evaluation))
    write_summary(summary, selected)
    write_json("completion.json", {"status": "completed", "selected_rule": selected, "validation_events": len(val)//2,
                                    "evaluation_events": len(evaluation)//2, "frozen_fields_hashed": val_count + eval_count,
                                    "max_error_same_total_j": max(val_error, eval_error), "baseline_reference_verified": True,
                                    "source_hashes_unchanged": True, "training_runs": 0, "neural_forwards": 0})
    checksums = [f"{sha256(p)}  {p.name}\n" for p in sorted(OUT.iterdir()) if p.is_file() and p.name != "SHA256SUMS.txt"]
    (OUT / "SHA256SUMS.txt").write_text("".join(checksums), encoding="utf8")
    print(f"Completed height allocation check, {len(evaluation)//2} evaluation events.", flush=True)


if __name__ == "__main__":
    main()
