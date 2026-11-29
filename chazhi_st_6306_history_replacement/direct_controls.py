"""Replay source-fitted spatial controls with no evaluation-window event history."""

from functools import lru_cache
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
PROCESS = WORKSPACE / "chazhi_st_event_process"
V4 = PROCESS / "results/v4_energy_attribution"
sys.path[:0] = [str(PROCESS), str(V4)]

from catalog import load_site
from frozen_v3 import load_frozen
from run_attribution import tight_volume
from spatial import axis_mass


ARCHIVE = WORKSPACE / "chazhi_st_etas_challenge"
MODEL_EVENTS = ARCHIVE / "trained_optimization/6306/extended/evaluation_events.csv"
REFERENCE_EVENTS = ARCHIVE / "results/event_forecasts.csv"
EVENT_COLUMNS = ["date", "event_id", "source_row", "ix", "iy", "iz", "voxel_volume_m3"]
RESULT_COLUMNS = ["mass_nll", "hit_1", "hit_2p5"]
UNIFORM_FRACTION = 0.05
MASS_TOLERANCE = 1e-10
CASE_DATE = "2023-06-09"


def read_archive(path, method):
    rows = pd.read_csv(path, dtype={"site": str, "event_id": str})
    rows = rows.loc[(rows.site == "6306") & (rows.method == method) & (rows.cohort == "common"),
                    EVENT_COLUMNS + RESULT_COLUMNS].sort_values(["date", "event_id"], ignore_index=True)
    if len(rows) != 137 or rows.duplicated(["date", "event_id"]).any():
        raise ValueError(f"Expected 137 distinct archived C+D events: {path}")
    rows["arm"] = method
    return rows


def product(axes):
    x, y, z = axes
    return x[:, None, None] * y[None, :, None] * z[None, None, :]


def fit_gaussian(site, face):
    days = site.times.astype(int)
    training = site.strict & (site.split == "train")
    valid = training[days] & (site.energy_j >= 10_000) & np.isfinite(face[days])
    values = site.xyz[valid].copy()
    values[:, 0] -= face[days[valid]]
    means, stds = values.mean(axis=0), values.std(axis=0)
    if len(values) < 2 or not np.isfinite(stds).all() or (stds <= 0).any():
        raise ValueError("Invalid source C+D training sample for Gaussian")
    return means, stds, days[valid]


def phase_indices(dates, horizon_start, horizon_stop):
    day = (pd.to_datetime(dates) - pd.Timestamp(horizon_start)).dt.days
    horizon_length = (pd.Timestamp(horizon_stop) - pd.Timestamp(horizon_start)).days + 1
    return pd.cut(day, [-1, horizon_length // 3, (2 * horizon_length) // 3, horizon_length],
                  labels=["early", "middle", "late"])


def uniform_limits(edges):
    """All cells tie by physical density, so the archived ZYX tie rule applies."""
    nx, ny = (len(edge) - 1 for edge in edges[:2])
    volume_through_cell = np.cumsum(np.repeat(np.diff(edges[2]), nx * ny))
    return {budget: np.searchsorted(volume_through_cell, budget * volume_through_cell[-1], side="left")
            for budget in (0.01, 0.025)}


def controls(site, frozen, rows, means, stds, output):
    day_index = {date.isoformat(): d for d, date in enumerate(site.dates)}
    all_indices = np.flatnonzero(site.strict[site.times.astype(int)] &
                                 (site.split[site.times.astype(int)] == "evaluation") &
                                 (site.energy_j >= 10_000))
    if set(site.event_ids[all_indices]) != set(rows.event_id):
        raise ValueError("Strict held-out source events changed")
    source_index = {key: i for i, key in enumerate(site.event_ids)}
    uniform = product([np.diff(edge) / np.diff(edge).sum() for edge in site.edges])
    uniform_end = uniform_limits(site.edges)
    fixed_cd = product(frozen.library.prior["CD"])

    @lru_cache(maxsize=2)
    def dynamic_gaussian(center):
        if center is None:
            return fixed_cd
        absolute_mean = means + np.array([center, 0.0, 0.0])
        axes = [axis_mass(edge, np.array([m]), s)[0]
                for edge, m, s in zip(site.edges, absolute_mean, stds, strict=True)]
        return (1 - UNIFORM_FRACTION) * product(axes) + UNIFORM_FRACTION * uniform

    results = []
    dates = list(rows.groupby("date", sort=True))
    for j, (date, events) in enumerate(dates, 1):
        day = day_index[date]
        indices = [source_index[key] for key in events.event_id]
        cells = events[["ix", "iy", "iz"]].to_numpy(dtype=int)
        np.testing.assert_array_equal(cells, site.voxels[indices])
        dx, dy, dz = map(np.diff, site.edges)
        np.testing.assert_allclose(events.voxel_volume_m3,
                                   dx[cells[:, 0]] * dy[cells[:, 1]] * dz[cells[:, 2]], rtol=0, atol=1e-11)
        center = frozen.face[day]
        fields = {
            "uniform_physical_volume": uniform,
            "fixed_train_cd_prior": fixed_cd,
            "direct_train_front_gaussian": dynamic_gaussian(float(center) if np.isfinite(center) else None),
        }
        for name, field in fields.items():
            if not np.isclose(field.sum(), 1.0, atol=MASS_TOLERANCE, rtol=0) or np.any(field <= 0):
                raise ValueError(f"Invalid {name} mass on {date}")
            if name == "uniform_physical_volume":
                flat_indexes = np.ravel_multi_index(cells[:, ::-1].T, field.shape[::-1])
                hits = {budget: (flat_indexes <= finish, budget) for budget, finish in uniform_end.items()}
            else:
                hits = tight_volume(field, cells, site.edges, include_crossing=True)
            scored = events[EVENT_COLUMNS].copy()
            scored["arm"] = name
            scored["mass_nll"] = -np.log(field[tuple(cells.T)])
            scored["hit_1"] = hits[0.01][0].astype(int)
            scored["hit_2p5"] = hits[0.025][0].astype(int)
            results.append(scored)
        if date == CASE_DATE:
            field = fields["direct_train_front_gaussian"]
            np.savez_compressed(output / f"case_{date}.npz", date=date, face_x_d2=center,
                               observed_xyz=site.xyz[indices], x_edges=site.edges[0], y_edges=site.edges[1],
                               z_edges=site.edges[2], gaussian_direct_xy=field.sum(axis=2).T,
                               gaussian_direct_xz=field.sum(axis=1).T, gaussian_direct_yz=field.sum(axis=0).T)
        if j % 20 == 0:
            print(f"Scored {j}/{len(dates)} event dates", flush=True)
    return pd.concat(results, ignore_index=True)


def paired_blocks(scored, reference):
    base = (scored[scored.arm == reference].set_index(["date", "event_id"])[RESULT_COLUMNS]
            .sort_index())
    offsets = (pd.DatetimeIndex(base.index.get_level_values("date")) - pd.Timestamp("1970-01-01")).days
    _, blocks = np.unique(offsets // 14, return_inverse=True)
    count = np.bincount(blocks)
    picks = np.random.default_rng(1186306).integers(0, len(count), (5000, len(count)))
    totals = count[picks].sum(axis=1)
    rows = []
    for arm, sample in scored[scored.arm != reference].groupby("arm", sort=True):
        values = sample.set_index(["date", "event_id"])[RESULT_COLUMNS].sort_index()
        pd.testing.assert_index_equal(base.index, values.index)
        for metric in RESULT_COLUMNS:
            difference = (values[metric] - base[metric]).to_numpy()
            by_block = np.bincount(blocks, weights=difference)
            lo, hi = np.quantile(by_block[picks].sum(axis=1) / totals, [0.025, 0.975])
            rows.append({"arm": arm, "reference": reference, "metric": metric,
                         "delta": difference.mean(), "low_95": lo, "high_95": hi, "calendar_blocks": len(count)})
    return pd.DataFrame(rows)


def main():
    target = HERE / "controls"
    target.mkdir(exist_ok=True)
    site = load_site("6306")
    frozen = load_frozen(site)
    model = read_archive(MODEL_EVENTS, "trained_triview_residual")
    recent = read_archive(REFERENCE_EVENTS, "route3")
    pd.testing.assert_frame_equal(model[EVENT_COLUMNS], recent[EVENT_COLUMNS])
    means, stds, train_days = fit_gaussian(site, frozen.face)
    scored = pd.concat([model, recent, controls(site, frozen, model, means, stds, target)], ignore_index=True)
    eval_days = np.flatnonzero(site.strict & (site.split == "evaluation"))
    start, stop = site.dates[eval_days[0]], site.dates[eval_days[-1]]
    scored["test_third"] = phase_indices(scored.date, start, stop)
    face_data = {day.isoformat(): pos for day, pos in zip(site.dates, frozen.face, strict=True)}
    scored["face_d2_x_m"] = scored.date.map(face_data)
    scored.to_csv(target / "event_scores.csv", index=False)

    def summaries(keys):
        return scored.groupby(keys, observed=True).agg(events=("event_id", "size"),
            event_days=("date", "nunique"), mass_nll=("mass_nll", "mean"),
            hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).reset_index()

    full = summaries(["arm"])
    full.to_csv(target / "summary.csv", index=False)
    summaries(["arm", "test_third"]).to_csv(target / "chronological_thirds.csv", index=False)
    paired_blocks(scored, "trained_triview_residual").to_csv(target / "paired_14d.csv", index=False)
    packet = {
        "scope": "Frozen 6306 strict historical evaluation; position given a C+D event",
        "train_c_d_events": len(train_days), "train_event_dates": len(np.unique(train_days)),
        "train_first_date": site.dates[train_days.min()].isoformat(),
        "train_last_date": site.dates[train_days.max()].isoformat(),
        "fit": "Per-axis Gaussian MLE of (source X minus its D-2 front, source Y, catalogue Z); evaluate exact truncated cell masses shifted to target D-2 front",
        "axis_order": ["x_minus_d2_face_m", "local_y_m", "catalogue_z_m"],
        "means": means.tolist(), "stds": stds.tolist(),
        "gaussian_uniform_mass_fraction": UNIFORM_FRACTION,
        "gaussian_missing_front_fallback": "fixed_train_cd_prior",
        "fixed_prior": "Frozen v3 training-only C+D broad marginal KDE product",
        "evaluation_days": len(eval_days), "evaluation_events": len(model),
        "target_events_with_d2_front": int(model.date.map(face_data).notna().sum()),
        "eval_first_date": start.isoformat(), "eval_last_date": stop.isoformat(),
        "test_thirds": "equal calendar intervals of fixed evaluation span; not physical initial/middle/final mining phases",
        "paired_intervals": "paired event deltas with 5000 resamples of fixed 14-day calendar blocks",
        "archive_factual_arms": [path.relative_to(WORKSPACE).as_posix() for path in (MODEL_EVENTS, REFERENCE_EVENTS)],
    }
    (target / "protocol.json").write_text(json.dumps(packet, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(full.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
