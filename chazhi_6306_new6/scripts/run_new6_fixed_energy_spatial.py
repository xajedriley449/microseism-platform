"""Audit C+D joule coverage under fixed conversion of the frozen HM × T field."""

from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import json
from math import fsum, isclose, isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/new6_fixed_energy_spatial_v1"
CATALOG = ROOT / "data/source/events_local.csv"
DOMAIN = ROOT / "config/domain.json"
CANONICAL = ROOT / "results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
GAP = ROOT / "results/new6_t_gap_ablation_v1"
COUNTS = ROOT / "results/new6_count_field_integration_v1/daily_predictions.csv"
EVENT_METRICS = GAP / "event_metrics.csv"
METRICS = GAP / "metrics_by_seed.csv"
EVALUATION_PROTOCOL = GAP / "evaluation_protocol.json"
REPRODUCTION = GAP / "original_checkpoint_reproduction.csv"
SEEDS = (42, 43, 44)
SPLITS = {"validation": (36, 29), "evaluation": (139, 107)}
BUDGETS = (5, 10)
SUBSETS = ("all_CD", "remove_top_1", "remove_top_5", "C_only")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def event_key(row):
    return (row["date"], row["source_row"], row["event_id"], int(row["energy_band"]))


def events_and_coefficient():
    domain = json.loads(DOMAIN.read_text(encoding="utf-8"))
    c_min, d_min = domain["energy_edges_j"][1:]
    first, last = map(date.fromisoformat, domain["calendar"])
    train_end = domain["splits"]["train_end"]
    eval_start = domain["splits"]["evaluation_start"]
    history_days = domain["history"]["lookback_days"]
    bounds = [(domain[f"{axis}_min_m"], domain[f"{axis}_max_m"]) for axis in "xyz"]
    marks = {}
    train = []
    for row in read_csv(CATALOG):
        energy = float(row["energy_j"])
        point = (float(row["local_x_m"]), float(row["local_y_m"]), float(row["z_m"]))
        if energy < c_min or not all(lo <= x <= hi for x, (lo, hi) in zip(point, bounds)):
            continue
        dated = row["timestamp"][:10]
        day = date.fromisoformat(dated)
        band = 2 if energy < d_min else 3
        assert isfinite(energy) and int(row["energy_band"]) == band and first <= day <= last
        if dated <= train_end:
            if (day - first).days >= history_days:
                train.append(energy)
            continue
        split = "validation" if dated < eval_start else "evaluation"
        key = (split, dated, row["source_row"], row["event_id"], band)
        assert key not in marks
        marks[key] = energy
    keys = [(row["split"], *event_key(row)) for row in read_csv(CANONICAL)]
    assert len(keys) == len(set(keys)) and set(keys) == set(marks)
    assert len(train) == 515 and Counter(key[0] for key in marks) == {s: n for s, (n, _) in SPLITS.items()}
    assert all(len({key[1] for key in marks if key[0] == s}) == days for s, (_, days) in SPLITS.items())
    return marks, fsum(train) / len(train)


def load_spatial_hits(marks):
    group_days = {(split, dated) for split, dated, *_ in marks}
    mu = {}
    for row in read_csv(COUNTS):
        day_key = (row["split"], row["date"])
        if row["method"] != "HM" or day_key not in group_days:
            continue
        key = (*day_key, int(row["seed"]))
        assert key not in mu
        mu[key] = float(row["mu"])
    assert set(mu) == {(*key, seed) for key in group_days for seed in SEEDS}
    assert all(isfinite(rate) and rate > 0 for rate in mu.values())

    reproductions = [row for row in read_csv(REPRODUCTION) if row["arm"] == "T"]
    assert len(reproductions) == len(SEEDS) and {int(row["seed"]) for row in reproductions} == set(SEEDS)
    assert all(row["model_tensors_bitwise_equal"] == "True" for row in reproductions)
    hits = {}
    for row in read_csv(EVENT_METRICS):
        if row["arm"] != "T" or row["view"] != "XYZ":
            continue
        key = (row["split"], *event_key(row))
        seed = int(row["seed"])
        assert (key, seed) not in hits
        hit_5, hit_10 = (float(row[f"hit_{budget}"]) for budget in BUDGETS)
        assert hit_5 in (0, 1) and hit_10 in (0, 1) and hit_5 <= hit_10
        hits[key, seed] = (int(hit_5), int(hit_10))
    assert set(hits) == {(key, seed) for key in marks for seed in SEEDS}
    summary = {
        (row["split"], int(row["seed"])): row
        for row in read_csv(METRICS)
        if row["arm"] == "T" and row["view"] == "XYZ" and row["subset"] == "CD" and row["seed"].isdigit()
    }
    for (split, seed), row in summary.items():
        selected = [hit for (key, actual_seed), hit in hits.items() if key[0] == split and actual_seed == seed]
        assert len(selected) == int(row["events"])
        assert all(isclose(fsum(hit[i] for hit in selected) / len(selected), float(row[f"hit_{budget}"]))
                   for i, budget in enumerate(BUDGETS))
    assert set(summary) == {(split, seed) for split in SPLITS for seed in SEEDS}
    return hits, mu


def summarize(marks, hits):
    rows = []
    concentration = {}
    for split in SPLITS:
        keys = sorted((key for key in marks if key[0] == split), key=lambda key: (-marks[key], key))
        c_keys = [key for key in keys if key[-1] == 2]
        energy = fsum(marks[key] for key in keys)
        concentration[split] = {
            "cd_events": len(keys), "cd_energy_j": energy,
            "d_events": len(keys) - len(c_keys),
            "d_energy_share": fsum(marks[key] for key in keys if key[-1] == 3) / energy,
            "top_1_energy_share": marks[keys[0]] / energy,
            "top_5_energy_share": fsum(marks[key] for key in keys[:5]) / energy,
        }
        for subset, included in zip(SUBSETS, (keys, keys[1:], keys[5:], c_keys)):
            denominator = fsum(marks[key] for key in included)
            for i, budget in enumerate(BUDGETS):
                row = {"split": split, "subset": subset, "budget_volume_pct": budget,
                       "event_count": len(included), "actual_energy_j": denominator}
                local = []
                for seed in SEEDS:
                    selected = [key for key in included if hits[key, seed][i]]
                    captured = fsum(marks[key] for key in selected)
                    local.append({"hit_events": len(selected), "captured_energy_j": captured,
                                  "event_share": len(selected) / len(included), "energy_share": captured / denominator})
                    rows.append({**row, "seed": seed, **local[-1]})
                means = {field: fsum(r[field] for r in local) / len(SEEDS) for field in local[0]}
                rows.append({**row, "seed": "mean", **means})
    return rows, concentration


def render_summary(coefficient, rows, concentration):
    validation = concentration["validation"]
    evaluation = concentration["evaluation"]
    lines = [
        "# 固定单次能量换算的三维覆盖检查", "",
        f"训练期 515 个 C+D 事件的单次平均能量为 {coefficient:,.1f} J。按日将冻结 HM×T 计数场乘以这个正的常数，得到固定换算能量场。日内体素排序与计数场一致。",
        "表中能量覆盖是选区内实测能量除以所列事件总实测能量。先按各随机种子计算，再取三种子平均。", "",
        "| 期间 | 事件集合 | XYZ 体积 | 实测事件覆盖 | 实测能量覆盖 |",
        "|---|---|---:|---:|---:|",
    ]
    labels = dict(zip(SUBSETS, ("全体 C+D", "排除能量最大 1 个", "排除能量最大 5 个", "仅 C")))
    for row in rows:
        if row["seed"] == "mean":
            split = "验证" if row["split"] == "validation" else "评价"
            lines.append(
                f"| {split} | {labels[row['subset']]} | {row['budget_volume_pct']}% | "
                f"{row['event_share']:.2%} | {row['energy_share']:.2%} |"
            )
    lines.extend((
        "",
        f"验证期 {validation['d_events']}/36 个事件为 D 级，占总能量 {validation['d_energy_share']:.2%}。"
        f"评价期 {evaluation['d_events']}/139 个事件为 D 级，占总能量 {evaluation['d_energy_share']:.2%}。"
        f"两期能量最大的五个事件分别贡献 {validation['top_5_energy_share']:.2%} 与 {evaluation['top_5_energy_share']:.2%}。"
        "排除分析沿用原选区，用于检查大事件对覆盖读数的影响。",
        "",
    ))
    return "\n".join(lines)


def main():
    inputs = (CATALOG, DOMAIN, CANONICAL, COUNTS, EVENT_METRICS, METRICS, EVALUATION_PROTOCOL, REPRODUCTION, Path(__file__))
    hashes = {path.relative_to(ROOT).as_posix(): digest(path) for path in inputs}
    original = json.loads(EVALUATION_PROTOCOL.read_text(encoding="utf-8"))
    for path, field in ((CATALOG, "event_catalog_sha256"), (DOMAIN, "domain_sha256"), (CANONICAL, "canonical_keys_sha256")):
        assert hashes[path.relative_to(ROOT).as_posix()] == original[field]
    marks, coefficient = events_and_coefficient()
    hits, mu = load_spatial_hits(marks)
    rows, concentration = summarize(marks, hits)
    event_rows = [
        {"split": key[0], "date": key[1], "source_row": key[2], "event_id": key[3], "energy_band": key[4], "seed": seed,
         "energy_j": marks[key], "frozen_hm_mu": mu[key[0], key[1], seed], "hit_5": hit[0], "hit_10": hit[1]}
        for (key, seed), hit in sorted(hits.items())
    ]
    assert len(event_rows) == 525 and len(rows) == 64
    assert all(digest(path) == hashes[path.relative_to(ROOT).as_posix()] for path in inputs)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "event_hits.csv", event_rows)
    write_csv(OUT / "spatial_energy_coverage.csv", rows)
    (OUT / "阶段小结.md").write_text(render_summary(coefficient, rows, concentration), encoding="utf-8")
    protocol = {
        "status": "verified", "source_hashes_sha256": hashes, "source_hashes_unchanged": True,
        "target": "C+D events within continuous-coordinate study domain", "seeds": SEEDS,
        "coefficient": {"count": 515, "train_mean_j_per_event": coefficient},
        "split_events_and_active_days": SPLITS, "xyz_budgets_pct": BUDGETS,
        "energy_concentration": concentration,
        "forecast_spatial_rank": "fixed positive train coefficient times positive frozen HM times original T probability field",
        "capture_measure": "catalog joules inside saved per-seed T masks divided by catalog joules for the included event set",
        "seed_mean": "arithmetic mean of three independently scored frozen T seed masks",
        "training_runs": 0, "neural_forwards": 0, "event_rows": len(event_rows), "summary_rows": len(rows),
    }
    (OUT / "checks.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"verified {len(event_rows)} event rows and {len(rows)} aggregate rows")


if __name__ == "__main__":
    main()
