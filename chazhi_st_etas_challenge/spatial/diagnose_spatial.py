"""Independently pair ETAS and frozen baselines, and check forecast simulation precision."""

from collections import defaultdict
from datetime import date
import json

import numpy as np

from run_spatial import (
    HERE, ROUTE, THRESHOLD, Estimate, SiteModel, load_site, read_csv, save_csv,
)


BASELINES = {
    "6306": ("T_D2_refit_HM", "own_raw_dynamic", "ConvGRU_two_band_HM"),
    "1208": ("XYZ_MS_HM", "own_raw_dynamic", "fixed_AB_KDE_HM", "ConvGRU_four_band_HM"),
}


def block_ci(pairs, label):
    block_dates = [date.fromisoformat(day) for day, _ in pairs]
    first = min(block_dates)
    grouped = defaultdict(list)
    for day, (_, diff) in zip(block_dates, pairs, strict=True):
        group = day.strftime("%Y-%m") if label == "month" else (day - first).days // 14
        grouped[group].append(diff)
    totals = np.array([sum(block) for block in grouped.values()])
    counts = np.array([len(block) for block in grouped.values()])
    rng = np.random.default_rng(666)
    draws = rng.integers(0, len(grouped), size=(5000, len(grouped)))
    estimates = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.quantile(estimates, (0.025, 0.975))
    return int(len(grouped)), float(low), float(high)


def paired_scores(ours, reference):
    out = []
    for (cohort, arm), candidate in ours.items():
        for method in BASELINES[candidate[0]["site"]]:
            comparator = reference.get((cohort, method), [])
            if not comparator:
                continue
            linked = {r["event_id"]: r for r in comparator}
            if len(linked) != len(comparator) or set(linked) != {r["event_id"] for r in candidate}:
                raise ValueError(f"Event coverage differs in {cohort}/{arm}/{method}")
            for r in candidate:
                prev = linked[r["event_id"]]
                if any(r[key] != prev[key] for key in ("date", "source_row", "ix", "iy", "iz")):
                    raise ValueError("Paired event moved or changed date")
                if abs(float(r["voxel_volume_m3"]) - float(prev["voxel_volume_m3"])) > 1e-8:
                    raise ValueError("Paired event has a different voxel volume")
            for metric in ("mass_nll", "hit_1", "hit_2p5"):
                if any(linked[r["event_id"]][metric] == "" for r in candidate):
                    continue
                pairs = [(r["date"], float(r[metric]) - float(linked[r["event_id"]][metric])) for r in candidate]
                for block in ("month", "14day"):
                    groups, low, high = block_ci(pairs, block)
                    out.append({
                        "site": candidate[0]["site"], "cohort": cohort, "candidate": arm,
                        "reference": method, "metric": metric, "events": len(pairs),
                        "candidate_minus_reference": np.mean([diff for _, diff in pairs]),
                        "block": block, "blocks": groups, "lower_95": low, "upper_95": high,
                    })
    return out


def group_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["cohort"], row["method"]].append(row)
    return grouped


def convergence(site_name, draws, grouped, fit):
    site = load_site(site_name)
    estimate = Estimate(**fit["fit"])
    model = SiteModel(site, estimate.threshold_j)
    targets = defaultdict(list)
    for row in grouped["common", "etas_xyz_cascade"]:
        targets[row["date"]].append(row)
    rows = []
    for day_index, issued in enumerate(site.dates):
        current = targets.get(issued.isoformat(), [])
        if not current:
            continue
        cells = np.array([[int(row[key]) for key in ("ix", "iy", "iz")] for row in current])
        direct = model.components(day_index, estimate)
        cascade, meta = model.cascade(day_index, estimate, direct, draws,
                                      917_513 + 1000*int(site_name) + day_index)
        masses = model.score_cells(day_index, cells, estimate, cascade)
        for old, mass in zip(current, masses, strict=True):
            loss = -np.log(mass)
            rows.append({
                "site": site_name, "date": issued.isoformat(), "event_id": old["event_id"],
                "original_draws": 256, "independent_draws": draws, "original_nll": float(old["mass_nll"]),
                "independent_nll": loss, "diff": loss - float(old["mass_nll"]),
                "independent_direct_descendant_volume_integral": meta["extra_expected_events"],
            })
    return rows


def main():
    pairs, diagnostics = [], []
    for site in BASELINES:
        local = HERE / site
        mine = group_rows(read_csv(local / "event_scores.csv"))
        other = group_rows(read_csv(ROUTE / "results/v5_end_to_end" / site / "event_scores.csv"))
        fit = json.loads((local / "fit_lock.json").read_text(encoding="utf-8"))
        pairs.extend(paired_scores(mine, other))
        diagnostics.extend(convergence(site, 1024, mine, fit))
    save_csv(HERE / "paired_spatial.csv", pairs)
    save_csv(HERE / "cascade_fixed_fit_1024.csv", diagnostics)


if __name__ == "__main__":
    main()
