"""Rebuild the two frozen statistical fields and score the thesis volume budgets."""

import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parent
WORKSPACE = OUT.parents[1]
ADAPTIVE = WORKSPACE / "chazhi_st_adaptive_octree" / "adaptive_kde"
sys.path.insert(0, str(ADAPTIVE))

import run as frozen_run


KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
BUDGETS = ((1, "1"), (2.5, "2p5"), (5, "5"), (10, "10"))
ARMS = ("v4_marked", "local_marked")
REFERENCES = {
    "thesis_mix": OUT / "1208_xyz_mixture_events.csv",
    "XYZ_MS": OUT / "1208_xyz_ms_event_scores.csv",
}


def rank_cells(field, cells):
    ranks = []
    for x, y, z in cells:
        value = field[x, y, z]
        earlier_ties = np.count_nonzero(field[:, :, :z] == value)
        earlier_ties += np.count_nonzero(field[:, :y, z] == value)
        earlier_ties += np.count_nonzero(field[:x, y, z] == value)
        ranks.append(1 + np.count_nonzero(field > value) + earlier_ties)
    return np.asarray(ranks)


def main():
    selected_path = ADAPTIVE / "results" / "selection.json"
    archive_path = ADAPTIVE / "results" / "event_scores.csv"
    lock = json.loads(selected_path.read_text(encoding="utf-8"))
    if lock["files"] != frozen_run.source_fingerprints():
        raise ValueError("Frozen adaptive archive inputs have changed")
    alpha = lock["selected"]["1208"]["local"]
    archived = pd.read_csv(archive_path, dtype={"site": str, "event_id": str})
    archived = archived.loc[archived["site"].eq("1208") & archived["method"].isin(ARMS)]
    site, frozen, by_id = frozen_run.get_site("1208")
    dates, events = frozen_run.cohort(site, "evaluation")
    widths = frozen_run.bandwidths(frozen)
    steps = np.asarray([np.diff(axis)[0] for axis in site.edges])
    for step, axis in zip(steps, site.edges, strict=True):
        np.testing.assert_allclose(np.diff(axis), step, rtol=0, atol=1e-11)

    output = []
    for progress, (day, indices) in enumerate(events.items(), 1):
        day_text = site.dates[day].isoformat()
        cells = site.voxels[indices]
        keys = pd.DataFrame([by_id[str(site.event_ids[i])] for i in indices])[KEYS]
        keys[KEYS[2:]] = keys[KEYS[2:]].astype(int)
        source, xyz, weights = frozen_run.history(frozen, day)
        base = source["raw_dynamic"]
        factors = frozen_run.scales_from_history(xyz, weights, widths, alpha)
        local = frozen_run.rescale_frozen(base, site, widths, factors)
        for arm, model in zip(ARMS, (base, local), strict=True):
            expected = archived.loc[archived["method"].eq(arm) & archived["date"].eq(day_text)]
            matched = keys.merge(expected, on=KEYS, validate="one_to_one")
            if len(matched) != len(keys) or len(matched) != len(expected):
                raise ValueError(f"Archive keys differ on {day_text} for {arm}")
            field = model.density_field()
            nll = -np.log(model.at_cells(cells))
            np.testing.assert_allclose(nll, matched["mass_nll"], rtol=0, atol=1e-8)
            new = keys.assign(method=arm, mass_nll=nll, rank_zyx_one_based=rank_cells(field, cells))
            for pct, label in BUDGETS:
                capacity = math.floor(field.size * pct / 100)
                new[f"hit_{label}"] = new["rank_zyx_one_based"].le(capacity).astype(int)
                new[f"realized_{label}"] = capacity / field.size
                new[f"volume_m3_{label}"] = capacity * steps.prod()
                if pct <= 2.5:
                    np.testing.assert_array_equal(new[f"hit_{label}"], matched[f"hit_{label}"])
                    np.testing.assert_allclose(new[f"realized_{label}"], matched[f"realized_{label}"], atol=1e-12)
            output.append(new)
            del field
        if progress % 10 == 0:
            print(f"Matched {progress}/{len(events)} positive days", flush=True)

    records = pd.concat(output, ignore_index=True)
    summary, pair_rows = [], []
    for ref_name, path in REFERENCES.items():
        reference = pd.read_csv(path, dtype={"event_id": str})
        for arm in ARMS:
            forecast = records.loc[records["method"].eq(arm)]
            pairs = forecast.merge(reference, on=KEYS, suffixes=("_new", "_reference"), validate="one_to_one")
            if not len(pairs) == len(reference) == len(forecast) == 105:
                raise ValueError(f"Common event support differs for {arm} vs {ref_name}")
            for pct, label in BUDGETS:
                predicted = pairs[f"hit_{label}_new"].astype(bool)
                incumbent = pairs[f"hit_{label}_reference"].astype(bool)
                gained = predicted & ~incumbent
                lost = ~predicted & incumbent
                summary.append({"candidate": arm, "reference": ref_name, "budget_percent": pct,
                                "candidate_hits": int(predicted.sum()), "reference_hits": int(incumbent.sum()),
                                "gained_events": int(gained.sum()), "lost_events": int(lost.sum())})
                pair_rows.append(pairs[KEYS].assign(candidate=arm, reference=ref_name, budget_percent=pct,
                                                   gained=gained.astype(int), lost=lost.astype(int)))

    records.to_csv(OUT / "1208_wider_budget_events.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "1208_wider_budget_pairs.csv", index=False)
    pd.concat(pair_rows, ignore_index=True).to_csv(OUT / "1208_wider_budget_event_pairs.csv", index=False)
    audit = {"evaluation_dates": len(dates), "positive_dates": len(events), "events": 105, "local_alpha": alpha,
             "checked_against_archive": ["event keys", "mass_nll", "1% hits", "2.5% hits", "realized volume"],
             "source_sha256": {str(path.relative_to(WORKSPACE)): frozen_run.sha(path)
                               for path in (archive_path, selected_path, *REFERENCES.values())}}
    (OUT / "1208_wider_budget_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
