"""Match tight-volume hit labels against the native 5 m neural fields."""

import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CODE = HERE.parent.parent
MARKED = CODE / "chazhi_st_event_process/results/v4_energy_attribution"
T_6306 = HERE.parent / "t_6306/event_scores.csv"
GRU_1208 = CODE / "chazhi_st_encoder_comparison/results/paired_v4_energy_groups/1208_5m/event_scores.csv"


def table(path, filters):
    with path.open(encoding="utf-8-sig", newline="") as source:
        indexed = {}
        for row in csv.DictReader(source):
            if any(row[key] != value for key, value in filters.items()):
                continue
            key = tuple(row[k] for k in ("date", "event_id", "source_row", "ix", "iy", "iz"))
            if key in indexed:
                raise ValueError(f"Duplicate target event in {path}")
            indexed[key] = row
        return indexed


def parse_hit(raw):
    if raw not in {"0", "1", "True", "False", "0.0", "1.0"}:
        raise ValueError(f"Unexpected hit value {raw}")
    return int(raw in {"1", "True", "1.0"})


def references(site, budget):
    if site == "6306":
        filters = {"split": "evaluation", "method": "T_D2_refit", "seed": "mean_p", "budget": str(budget)}
        return table(T_6306, filters), "hit"
    filters = {"split": "evaluation", "method": "two_band"}
    return table(GRU_1208, filters), "hit_1" if budget == 0.01 else "hit_2.5"


def compute(site, cohort, field, budget, n_events):
    candidate = table(MARKED / site / "event_scores.csv", {"split": "evaluation", "method": "raw_dynamic", field: "1"})
    compare_to, ref_hit = references(site, budget)
    if not candidate.keys() <= compare_to.keys() or len(candidate) != n_events:
        raise ValueError(f"Event key or voxel mismatch for {site}/{cohort}")
    order = sorted(candidate)
    own_hit = "hit_1" if budget == 0.01 else "hit_2p5"
    a = np.array([parse_hit(candidate[key][own_hit]) for key in order])
    b = np.array([parse_hit(compare_to[key][ref_hit]) for key in order])
    dates = np.array([k[0] for k in order])
    _, blocks = np.unique(dates.astype("datetime64[M]"), return_inverse=True)
    n = np.bincount(blocks)
    deltas = np.bincount(blocks, weights=a-b)
    draw = np.random.default_rng(42).integers(0, len(n), size=(10000, len(n)))
    lo, hi = np.quantile(deltas[draw].sum(axis=1) / n[draw].sum(axis=1), [0.025, 0.975])
    return {"site": site, "cohort": cohort, "nominal_volume_budget": budget, "events": n_events,
            "candidate_hits": int(a.sum()), "neural_hits": int(b.sum()),
            "delta_hits": int(a.sum() - b.sum()), "positive_months": len(n), "lo95_fraction": lo, "hi95_fraction": hi}


if __name__ == "__main__":
    cohorts = (("6306", "strict254", "in_common", 137),
               ("6306", "report_assisted313", "in_report_assisted", 139),
               ("1208", "sos120", "in_common", 105))
    rows = [compute(*cohort[:3], budget, cohort[3]) for cohort in cohorts for budget in (0.01, 0.025)]
    output = HERE / "paired_neural_hits.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row["cohort"], row["nominal_volume_budget"], row["candidate_hits"], row["neural_hits"],
              row["lo95_fraction"], row["hi95_fraction"])
