"""Audit useful volume-budget changes in archived 72-hour plane forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from trial_geometry_activity import (
    BUDGETS, COLUMNS, HERE, HISTORY, HORIZON, OUTPUT as ARCHIVE,
    THRESHOLDS, ActivityField, budget_hits, load_site, logits,
)

OUTPUT = HERE / "results_activity_planes" / "spatial_utility"
ABSOLUTE_VOLUME = 3_000_000.
NEIGHBOR_SCALE = np.array((80., 80., 20.))
COMPARISONS = (("kde_surface", "kde"), ("context_surface", "context"))
BLOCK_DAYS = (14, 21)
SCOPES = ("all", "within_recent_ellipsoid", "outside_recent_ellipsoid", "no_recent_events")


def size_hits(score, voxels, size):
    limit = np.partition(score, len(score) - size)[-size]
    observed = score[voxels]
    hits = observed > limit
    on_boundary = observed == limit
    if on_boundary.any():
        tie_count = size - np.count_nonzero(score > limit)
        order = np.cumsum(score == limit)
        hits[on_boundary] = order[voxels[on_boundary]] <= tie_count
    return hits.astype(np.int8)


def historic_distance(field, day, indices):
    first, cutoff = np.searchsorted(field.time, (day-HISTORY, day))
    historical = field.points[first:cutoff]
    if len(historical) == 0:
        return np.full(len(indices), np.nan)
    assert np.all(field.day[first:cutoff] < day)
    tree = cKDTree(historical / NEIGHBOR_SCALE)
    return tree.query(field.points[indices] / NEIGHBOR_SCALE, k=1)[0]


def probe(field, source):
    name = field.site.name
    archive = pd.read_csv(source / f"{name}_events.csv", float_precision="round_trip")
    selection = pd.read_csv(source / f"{name}_selection.csv", float_precision="round_trip")
    betas = selection[selection.selected].set_index("arm").loc[:, list(COLUMNS)]
    arms = tuple(dict.fromkeys(arm for pair in COMPARISONS for arm in pair))
    absolute_size = max(1, int(ABSOLUTE_VOLUME / field.grid.volume))
    budgets = {f"{frac:g}": max(1, int(frac * field.grid.size)) for frac in BUDGETS}
    budgets["absolute_3Mm3"] = absolute_size
    events = []
    for day, rows in archive.groupby("day", sort=True):
        obs = field.observation(int(day))
        assert np.array_equal(rows.catalogue_index.to_numpy(), obs.event_indices)
        assert np.array_equal(rows.voxel.to_numpy(), obs.targets)
        assert rows.target_day.between(day, day+HORIZON-1).all()
        np.testing.assert_allclose(rows.target_time.to_numpy(), field.time[obs.event_indices], atol=1.e-11, rtol=0.)
        distance = historic_distance(field, int(day), obs.event_indices)
        label = np.where(np.isnan(distance), "no_recent_events",
                         np.where(distance <= 1., "within_recent_ellipsoid", "outside_recent_ellipsoid"))
        out = rows[["date", "day", "target_day", "catalogue_index", "voxel", "energy_j"]].copy()
        out["recent_ellipsoid_distance"] = distance
        out["scope"] = label
        out["surface_covariate_at_target"] = obs.features[obs.targets, COLUMNS.index("surface")]
        for arm in arms:
            score = logits(obs, betas.loc[arm].to_numpy())
            recomputed_loss = logsumexp(score) - score[obs.targets]
            np.testing.assert_allclose(recomputed_loss, rows[f"loss_{arm}"].to_numpy(), atol=1.e-10, rtol=0.)
            out[f"loss_{arm}"] = recomputed_loss
            hits = budget_hits(score, obs.targets)
            for index, fraction in enumerate(BUDGETS):
                column = f"hit_{fraction:g}_{arm}"
                np.testing.assert_array_equal(hits[:, index], rows[column].to_numpy())
                out[column] = hits[:, index]
            out[f"hit_absolute_3Mm3_{arm}"] = size_hits(score, obs.targets, absolute_size)
        events.append(out)
    return pd.concat(events, ignore_index=True), budgets


def paired_block_interval(difference, keep, days, length):
    _, blocks = np.unique((days - days.min()) // length, return_inverse=True)
    n_blocks = int(blocks.max() + 1)
    counts = np.bincount(blocks[keep], minlength=n_blocks)
    nonempty = int(np.count_nonzero(counts))
    sparse = int(keep.sum()) < 20 or nonempty < 5
    if nonempty < 3:
        return np.nan, np.nan, nonempty, n_blocks, sparse
    sums = np.bincount(blocks[keep], weights=difference[keep], minlength=n_blocks)
    rng = np.random.default_rng(72031 + length)
    multiplicities = rng.multinomial(n_blocks, np.repeat(1. / n_blocks, n_blocks), size=5000)
    totals = multiplicities @ counts
    present = totals > 0
    bootstrap = (multiplicities[present] @ sums) / totals[present]
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return float(low), float(high), nonempty, n_blocks, sparse


def summarize(events, budgets, field, cohort):
    volume_rows, score_rows = [], []
    meta = {"site": field.site.name, "cohort": cohort}
    days = events.day.to_numpy(dtype=int)
    total = len(events)
    volume = field.grid.volume
    for arm, reference in COMPARISONS:
        delta = events[f"loss_{reference}"].to_numpy() - events[f"loss_{arm}"].to_numpy()
        for scope in SCOPES:
            keep = np.ones(total, dtype=bool) if scope == "all" else events.scope.eq(scope).to_numpy()
            n = int(keep.sum())
            subgroup = meta | {"arm": arm, "reference": reference, "scope": scope, "events": n,
                               "event_windows": int(np.unique(days[keep]).size), "share_of_all_events": n / total}
            for length in BLOCK_DAYS:
                low, high, nonempty, n_blocks, sparse = paired_block_interval(delta, keep, days, length)
                block = subgroup | {"block_days": length, "event_blocks": nonempty, "all_blocks": n_blocks, "sparse": sparse}
                score_rows.append(block | {"nll_gain": float(delta[keep].mean()) if n else np.nan,
                                           "nll_ci_low": low, "nll_ci_high": high,
                                           "gain_per_all_events": float(delta[keep].sum() / total)})
                for budget, size in budgets.items():
                    hit = events[f"hit_{budget}_{arm}"].to_numpy(dtype=int)
                    ref_hit = events[f"hit_{budget}_{reference}"].to_numpy(dtype=int)
                    change = hit - ref_hit
                    lo, hi, _, _, _ = paired_block_interval(change, keep, days, length)
                    volume_rows.append(block | {"budget": budget, "selected_voxels": size, "selected_m3": size * volume,
                                               "selected_fraction": size / field.grid.size,
                                               "hits": int(hit[keep].sum()), "reference_hits": int(ref_hit[keep].sum()),
                                               "entered": int(np.count_nonzero(change[keep] == 1)),
                                               "exited": int(np.count_nonzero(change[keep] == -1)),
                                               "hit_rate_gain": float(change[keep].mean()) if n else np.nan,
                                               "hit_rate_ci_low": lo, "hit_rate_ci_high": hi})
    return pd.DataFrame(volume_rows), pd.DataFrame(score_rows)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    coverage, scores, observed = [], [], []
    with threadpool_limits(limits=1):
        for name, threshold in THRESHOLDS.items():
            field = ActivityField(load_site(name, threshold, zhaolou_local=True))
            for cohort, source in (("frozen", ARCHIVE), ("earlier", ARCHIVE / "earlier")):
                events, sizes = probe(field, source)
                gains, losses = summarize(events, sizes, field, cohort)
                coverage.append(gains)
                scores.append(losses)
                observed.append(events.assign(site=name, cohort=cohort))
                print(f"{name} {cohort}: verified {len(events)} paired rows", flush=True)
    for file, table in (("utility_by_volume.csv", coverage), ("location_gain_by_history.csv", scores),
                        ("events_annotated.csv", observed)):
        pd.concat(table, ignore_index=True).to_csv(output / file, index=False, encoding="utf-8-sig")
    protocol = {
        "activity_archive": str(ARCHIVE.relative_to(HERE)),
        "pairs": COMPARISONS,
        "grid_targets": "Actual held-out raw XYZ event rows mapped on each face's original 72-hour grid",
        "budgets": {"relative": BUDGETS, "absolute_m3": ABSOLUTE_VOLUME,
                    "choice": "Absolute budget is approximately 1% of the smallest site domain, floored to full voxels",
                    "tie": "Ascending native linear voxel index"},
        "domain_history": "Distance to nearest strictly prior event from D-9 through D-1 in raw site XYZ",
        "recent_scale_m": NEIGHBOR_SCALE.tolist(),
        "distance_rule": "Inside or on one ellipsoid of existing broad recent KDE bandwidth is recent support; outside is not a new rupture assertion",
        "bootstrap": "Paired 14 or 21 calendar day blocks retaining all origins in each resampled cluster; event-weighted means",
        "sparse": "Fewer than 20 events or fewer than five occupied blocks; fewer than three blocks omits interval",
        "checks": "Every archived ID, voxel, NLL and relative-budget hit reproduced before absolute-volume scoring",
    }
    (output / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
