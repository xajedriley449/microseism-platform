"""Remove prior C+D events from the frozen all-event kernel, preserving its prior and bandwidth."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "chazhi_st_event_process"
MARKED = PROJECT / "results/v3_marked_process"
sys.path[:0] = [str(MARKED), str(PROJECT)]

from catalog import load_site
from kernels import KernelLibrary, KernelSetting


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def ablate(name):
    site = load_site(name)
    mask = site.strict if name == "6306" else site.primary
    train = mask & (site.split == "train")
    kernels = KernelLibrary(site, train)
    options = json.loads((MARKED / name / "run_audit.json").read_text(encoding="utf-8"))
    settings = KernelSetting(**options["spatial"]["all"]["selected"])
    archived = {row["date"]: row for row in rows(MARKED / name / "daily_scores.csv")
                if row["split"] == "evaluation" and row["method"] == "unweighted_kernel"}
    output = []
    for day in np.flatnonzero(mask & (site.split == "evaluation")):
        day_name = site.dates[day].isoformat()
        target = np.arange(kernels.day_offsets[day], kernels.day_offsets[day + 1])
        cells = site.voxels[target[kernels.is_cd[target]]]
        comps = kernels.components(day, "all", settings)
        high_parent = kernels.is_cd[comps.source_indices[1:]]
        weights = comps.weight.copy()
        weights[1:][high_parent] = 0
        if weights[1:].sum() > 0:
            weights[1:] *= (1 - weights[0]) / weights[1:].sum()
        else:
            weights[0] = 1.0
        scores = [-float(np.log(comps.at_cells(cells, w)).sum()) for w in (comps.weight, weights)]
        if len(cells) != int(archived[day_name]["n_cd"]) or not np.isclose(
                scores[0], float(archived[day_name]["spatial_nll_sum"]), atol=1e-10, rtol=0):
            raise ValueError(f"Frozen unweighted forecast mismatch on {name} {day_name}")
        output.append({"site": name, "date": day_name, "n_cd": len(cells),
                       "prior_high_parent_count": int(high_parent.sum()),
                       "all_parents_spatial_nll": scores[0], "ab_parents_spatial_nll": scores[1],
                       "all_minus_ab": scores[0] - scores[1]})
    return output


def summarize(output):
    delta = np.array([row["all_minus_ab"] for row in output])
    events = np.array([row["n_cd"] for row in output])
    _, month = np.unique([row["date"][:7] for row in output], return_inverse=True)
    count = np.bincount(month, weights=events)
    sums = np.bincount(month, weights=delta)
    draws = np.random.default_rng(42).integers(0, len(count), (10000, len(count)))
    denom = count[draws].sum(1)
    lo, hi = np.quantile(sums[draws[denom > 0]].sum(1) / denom[denom > 0], [0.025, 0.975])
    return {"site": output[0]["site"], "days": len(output), "events": int(events.sum()),
            "months": len(count), "all_minus_ab_nll_per_event": float(delta.sum() / events.sum()),
            "q025": float(lo), "q975": float(hi), "all_minus_ab_nll_per_day": float(delta.mean())}


if __name__ == "__main__":
    outputs = [ablate(site) for site in ("6306", "1208")]
    with (HERE / "parent_ablation_daily.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(outputs[0][0]))
        writer.writeheader()
        for output in outputs:
            writer.writerows(output)
    result = [summarize(output) for output in outputs]
    (HERE / "parent_ablation_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
