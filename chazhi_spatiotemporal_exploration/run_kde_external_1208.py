"""Fixed 6306 KDE rules on the independently recorded 1208 pilot cohort."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import date, timedelta
from itertools import product
import math
import os
from pathlib import Path
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ["CUDA_CACHE_DISABLE"] = "1"

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "chazhi_1208_new6"
ORIGINAL = ROOT.parent / "chazhi_6306_new6"
OUT = ROOT / "results/kde_external_1208_v1"
sys.path[:0] = [str(PILOT / "src"), str(ORIGINAL / "scripts")]

from run_new6_kde_matched_ablation import (BACKGROUND, Candidate, LOOKBACK, kernel_axes, read_csv,
    sha256, write_csv, write_json)
from spatial_pilot_data import load_spatial_pilot
from spatial_pilot_metrics import _distance_to_mask, _top_budget_masks

BUDGETS = (0.01, 0.025, 0.05, 0.10)
LAG = 2
WEIGHT_LONG = 0.25
HALF_DAYS = 4.0
HALF_METRES = 8.0
BOOT_DRAWS = 5000
BOOT_SEED = 20261121
AB = "recent_40_80"
LONG = "long_face_40_80"
MIX = "mix_face_25_40_80"
LONG_FIXED = "long_fixed_40_80"
MIX_FIXED = "mix_fixed_25_40_80"
CLOCKS = ("calendar_4d", "advance_8m", "dual_clock")
LOCAL_AB = "recent_40_5_local"
LOCAL_LONG = "long_face_40_5"
LOCAL_MIX = "mix_face_25_40_5"
METHODS = (AB, LONG, MIX, LONG_FIXED, MIX_FIXED, *CLOCKS, LOCAL_AB, LOCAL_LONG, LOCAL_MIX)
PAIRS = ((MIX, AB), (MIX, LONG), (MIX, MIX_FIXED), (LONG, LONG_FIXED),
         *((clock, AB) for clock in CLOCKS), (LOCAL_MIX, LOCAL_AB), (LOCAL_MIX, LOCAL_LONG),
         (MIX, LOCAL_AB))
LABELS = {
    AB: "近期等权 KDE（40/80 m）", LONG: "长期相对 KDE（40/80 m）",
    MIX: "近期 75%＋长期相对 25%（40/80 m）", LONG_FIXED: "同训练池长期固定 KDE（40/80 m）",
    MIX_FIXED: "近期 75%＋长期固定 25%（40/80 m）", CLOCKS[0]: "日历 4 日半衰",
    CLOCKS[1]: "进尺 8 m 半衰", CLOCKS[2]: "双钟相乘", LOCAL_AB: "本地既有近期 KDE（40/5 m）",
    LOCAL_LONG: "长期相对 KDE（40/5 m）", LOCAL_MIX: "近期 75%＋长期相对 25%（40/5 m）",
}
REFERENCE = PILOT / "results/new6_kde_matched_ablation_v1"
SOURCES = [
    PILOT / name for name in (
        "config/spatial_pilot.json", "config/domain.json", "config/sixviews_face_anchors.json",
        "data/source/events_local.csv", "data/source/daily_catalog.csv", "data/source/cad_registration.json",
        "data/source/k47_section_layers.csv", "src/spatial_pilot_data.py", "src/catalog.py",
        "src/spatial_pilot_metrics.py", "results/new6_spatial_pilot_v1/cohort.csv",
        "results/new6_kde_matched_ablation_v1/selection.json",
        "results/new6_kde_matched_ablation_v1/event_metrics.csv",
    )
] + [
    ORIGINAL / "scripts/run_new6_kde_matched_ablation.py", ORIGINAL / "src/spatial_metric_repair.py",
    ROOT / "results/kde_fusion_v1/selection.json", ROOT / "results/kde_fusion_v1/protocol.json",
    ROOT / "results/dual_clock_kde_v1/protocol.json",
]
SPLITS = ("validation", "evaluation")


def read_json(path):
    import json
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lagged(day, lag=LAG):
    return str(date.fromisoformat(day) - timedelta(days=lag))


def source_hashes():
    return {path.relative_to(ROOT.parent).as_posix(): sha256(path) for path in SOURCES}


def verify_frozen_rules(data):
    fusion = read_json(ROOT / "results/kde_fusion_v1/selection.json")
    fusion_protocol = read_json(ROOT / "results/kde_fusion_v1/protocol.json")
    clock = read_json(ROOT / "results/dual_clock_kde_v1/protocol.json")
    local = read_json(REFERENCE / "selection.json")
    if (fusion["selected_weight_long"] != WEIGHT_LONG or
        [fusion_protocol["recent"][f"sigma_{axis}_m"] for axis in ("xy", "z")] != [40, 80] or
        [fusion_protocol["long"][f"sigma_{axis}_m"] for axis in ("xy", "z")] != [40, 80] or
        clock["calendar_weight"] != "2**(-natural_day_age/4)" or
        clock["advance_weight"] != "2**(-(C[D−2]-C[s−2])/8)" or clock["report_lag_days"] != LAG or
        clock["budget_fractions"] != list(BUDGETS) or clock["background_probability"] != BACKGROUND or
        local["selected"] != {"group": "AB", "sigma_xy_m": 40, "sigma_z_m": 5} or
        local["evaluation_used_for_selection"] or LOOKBACK != 9):
        raise ValueError("An input rule no longer matches the frozen experiment.")
    saved = {(row["split"], row["date"]): int(row["n_cd"])
             for row in read_csv(PILOT / "results/new6_spatial_pilot_v1/cohort.csv")}
    rebuilt = {(split, day): data.days[day].n_cd for split, dates in data.splits.items() for day in dates}
    if saved != rebuilt:
        raise ValueError("The reconstructed days differ from the frozen 1208 cohort.")


def direct_reports(calendar):
    return {
        day: (float(row["direct_report_cumulative_m"]), row["sos_report_source"])
        for day, row in calendar.items() if row["direct_report_cumulative_m"]
    }


def audit_anchors(calendar, data):
    source = read_json(PILOT / "config/sixviews_face_anchors.json")
    registration = read_json(PILOT / "data/source/cad_registration.json")
    transform = registration["cad_to_workface"]
    if (transform["column_vector_matrix"] != [[0, 1], [-1, 0]]
            or transform["local_x_positive"] != "north along advance"):
        raise ValueError("Expected increasing registered X along advance.")
    north_offset = registration["catalog_to_cad"]["translation_xy_m"][1] - transform["origin_xy_m"][1]
    rows = []
    for anchor in source["anchors"]:
        day = anchor["date"]
        advance = anchor["cumulative_m"]
        source_row = calendar[day]
        reported = source_row["direct_report_cumulative_m"] or source_row["cumulative_advance_m"]
        if not math.isclose(float(reported), advance, abs_tol=1e-6):
            raise ValueError(f"The report and mapped control on {day} disagree on cumulative advance.")
        slope, intercept = anchor["sos_y_from_v"]
        midpoint_x = np.mean([slope * v + intercept + north_offset for _, v in anchor["front_pixels"]])
        rows.append(dict(date=day, cumulative_m=advance, midpoint_x_m=float(midpoint_x),
                         midpoint_minus_cumulative_m=float(midpoint_x - advance),
                         prior_to_validation=day <= data.config["splits"]["train"][1],
                         used_as_forecast_input=False, sos_report=anchor["report"]))
    prior = [row for row in rows if row["prior_to_validation"]]
    dx = np.diff([row["midpoint_x_m"] for row in prior])
    dc = np.diff([row["cumulative_m"] for row in prior])
    if np.any(dx <= 0) or np.any(dc <= 0):
        raise ValueError("The pre-period mapped controls contradict positive advance.")
    return rows, (dx / dc).tolist()


def event_records(data, day, split, raw_events):
    target = data.days[day]
    rows = []
    for event_id, source_row, xyz, zyx in zip(target.cd_event_ids, target.cd_source_rows,
                                             target.cd_xyz_m, target.cd_zyx, strict=True):
        raw = raw_events[event_id]
        if raw["timestamp"][:10] != day or int(raw["source_row"]) != source_row:
            raise ValueError(f"Event key for {event_id} disagrees with the raw catalogue.")
        x, y, z = map(float, xyz)
        ix, iy, iz = map(int, zyx[::-1])
        rows.append(dict(split=split, date=day, source_row=int(source_row), event_id=event_id,
                         timestamp=raw["timestamp"], x_m=x, y_m=y, z_m=z, ix=ix, iy=iy, iz=iz,
                         energy_band=int(raw["energy_band"]), energy_j=float(raw["energy_j"])))
    return rows


def choose_training(data, reports, raw_events):
    pool, positions, trace = [], [], []
    for day in data.splits["train"]:
        source = reports.get(lagged(day))
        for event in event_records(data, day, "train", raw_events):
            chainage, report = source or (None, "")
            x = event["x_m"]
            trace.append(dict(**event, report_date=lagged(day), cumulative_m=chainage,
                              report_source=report, relative_x_m=x - chainage if source else None,
                              used_in_both_long_fields=source is not None))
            if source:
                pool.append((event["z_m"], event["y_m"], x))
                positions.append(chainage)
    if not pool:
        raise ValueError("No pre-validation C+D event has a direct D−2 advance report.")
    return np.asarray(pool), np.asarray(positions), trace


def prepare_day(data, split, target, reports, raw_events, negative_pairs=None):
    events = event_records(data, target, split, raw_events)
    latest, report = reports[lagged(target)]
    start = date.fromisoformat(target)
    recent, age, advance = [], [], []
    fallbacks = Counter()
    for hist in data.days[target].history_days:
        event_day = data.catalog_days[hist]
        points = event_day.xyz_m[event_day.bands < 2, ::-1]
        n = len(points)
        if not n:
            continue
        days = (start - date.fromisoformat(hist)).days
        earliest = reports.get(lagged(hist))
        change = latest - earliest[0] if earliest else None
        if change is None or change < -1e-8:
            fallbacks["missing" if earliest is None else "negative"] += n
            if negative_pairs is not None and earliest is not None:
                negative_pairs.append(dict(split=split, date=target, target_report_date=lagged(target),
                                           target_cumulative_m=latest, target_report_source=report,
                                           history_date=hist, history_report_date=lagged(hist),
                                           history_cumulative_m=earliest[0], history_report_source=earliest[1],
                                           delta_m=change, affected_ab=n))
            change = 0.0
        recent.extend(points)
        age.extend([days] * n)
        advance.extend([max(change, 0.0)] * n)
    wt = np.exp2(-np.asarray(age) / HALF_DAYS)
    wa = np.exp2(-np.asarray(advance) / HALF_METRES)
    old = reports.get(lagged(target, LOOKBACK))
    advance_week = latest - old[0] if old else None
    if advance_week is None or advance_week < -1e-8:
        regime = "unknown"
    elif abs(advance_week) < 1e-8:
        regime = "zero"
    elif advance_week <= 7:
        regime = "(0,7]"
    else:
        regime = ">7"
    daily = dict(split=split, date=target, n_cd=len(events), n_ab_history=len(recent),
                 report_date=lagged(target), cumulative_m=latest, report_source=report,
                 clock_fallback_missing_report=fallbacks["missing"],
                 clock_fallback_negative_advance=fallbacks["negative"],
                 clock_ab_with_positive_decay=int(np.count_nonzero(wa < 1)),
                 advance_7day_m=advance_week, advance_regime=regime)
    return (np.asarray(recent).reshape(-1, 3), [np.ones_like(wt), wt, wa, wt * wa]), events, daily


class KernelField:
    def __init__(self, points, edges, kernel, shape, device):
        self.shape = shape
        self.edges = edges
        self.kernel = kernel
        self.device = device
        self.cells = math.prod(shape)
        self.points = points
        self.axis = kernel_axes(points, edges, kernel)
        z, y, _ = self.axis
        cross_zy = np.ascontiguousarray((z[:, :, None] * y[:, None, :]).reshape(len(z), shape[0] * shape[1]).T)
        self.cross_zy = torch.as_tensor(cross_zy, device=device)
        self.zy_integrals = z.sum(axis=1) * y.sum(axis=1)

    def make(self, points, weights, indices, *, verify=False):
        points = self.points if points is None else points
        if not len(points):
            return torch.full(self.shape, 1 / self.cells, dtype=torch.float64, device=self.device)
        if points is self.points:
            x = self.axis[2]
        else:
            if not np.array_equal(points[:, :2], self.points[:, :2]):
                raise ValueError("Long-term translation may only shift X.")
            x = kernel_axes(points, self.edges, self.kernel)[2]
        w = np.ones(len(x)) if weights is None else weights
        total = float(np.dot(self.zy_integrals, x.sum(axis=1) * w))
        field = (self.cross_zy @ torch.as_tensor(x * w[:, None], device=self.device)).reshape(self.shape)
        field.mul_((1 - BACKGROUND) / total).add_(BACKGROUND / self.cells)
        if verify:
            if abs(field.sum().item() - 1) > 1e-10 or field.min().item() < BACKGROUND / self.cells:
                raise ValueError("The dense field did not conserve normalized probability.")
            axis = (*self.axis[:2], x)
            sparse_event = np.prod([a[:, i] for a, i in zip(axis, indices.T, strict=True)], axis=0)
            expected = (1 - BACKGROUND) * (w @ sparse_event) / total + BACKGROUND / self.cells
            actual = field[tuple(indices.T)].cpu().numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-10)
        return field


def squared_distance(point_zyx, order, data, cell):
    ny, nx = data.shape[1:]
    z = torch.div(order, ny * nx, rounding_mode="floor")
    y = torch.div(order, nx, rounding_mode="floor") % ny
    x = order % nx
    squared = torch.zeros_like(order, dtype=torch.float64)
    for axis, i, p in zip("ZYX", (z, y, x), point_zyx, strict=True):
        center = data.edges[axis][0] + cell * (i.to(torch.float64) + 0.5)
        squared += (center.sub_(float(p)).abs_().sub_(cell / 2).clamp_min_(0)).square_()
    return squared


def score_field(field, data, targets, method, *, verify=False, log_ranking=False):
    shape = data.shape
    cell = data.config["grid"]["cell_m"]
    counts = [math.floor(field.numel() * budget) for budget in BUDGETS]
    indices = np.asarray([(r["iz"], r["iy"], r["ix"]) for r in targets])
    points = np.asarray([(r["z_m"], r["y_m"], r["x_m"]) for r in targets])
    flat_indices = np.ravel_multi_index(indices.T, shape)
    event_mass = field.flatten()[flat_indices].cpu().numpy()
    scores = field.log() if log_ranking else field
    target_scores = scores.flatten()[flat_indices].cpu().numpy()
    values, order = torch.sort(scores.flatten(), descending=True, stable=True)
    cut_index = np.asarray(counts) - 1
    cutoff = values[cut_index].cpu().numpy()
    tie_order = order[cut_index].cpu().numpy()
    all_hits = ((target_scores[:, None] > cutoff) |
                ((target_scores[:, None] == cutoff) & (flat_indices[:, None] <= tie_order)))
    distances = np.zeros_like(all_hits, dtype=np.float64)
    for number, misses in enumerate(~all_hits):
        if misses.any():
            nmax = counts[np.flatnonzero(misses)[-1]]
            squared = squared_distance(points[number], order[:nmax], data, cell)
            for i in np.flatnonzero(misses):
                distances[number, i] = math.sqrt(squared[:counts[i]].min().item())
    if verify:
        masks = _top_budget_masks(scores.cpu().numpy(), BUDGETS)
        origin = [data.edges[axis][0] for axis in "ZYX"]
        for i, budget in enumerate(BUDGETS):
            hits, gaps = _distance_to_mask(points, indices, masks[budget], origin, cell)
            np.testing.assert_equal(hits, all_hits[:, i])
            np.testing.assert_allclose(gaps, distances[:, i], atol=1e-10, rtol=0)
    return [
        dict(**event, method=method, view="XYZ", budget=budget,
             realized_budget=counts[i] / field.numel(), selected_m3=counts[i] * cell ** 3,
             density_nll=float(-np.log(event_mass[j] / cell ** 3)), hit=int(all_hits[j, i]),
             distance_m=float(distances[j, i]))
        for j, event in enumerate(targets) for i, budget in enumerate(BUDGETS)
    ]


def load_local_reference(targets, cell_count, cell_m):
    data = {}
    for row in read_csv(REFERENCE / "event_metrics.csv"):
        if (row["arm"], row["seed"], row["view"]) != ("KDE", "baseline", "XYZ"):
            continue
        key = (row["split"], row["date"], int(row["source_row"]), row["event_id"])
        if key in data:
            raise ValueError(f"Duplicate existing KDE reference key {key}.")
        data[key] = row
    output = []
    for event in targets:
        key = tuple(event[k] for k in ("split", "date", "source_row", "event_id"))
        row = data.pop(key)
        for budget, label in zip(BUDGETS, ("1", "2_5", "5", "10"), strict=True):
            count = math.floor(cell_count * budget)
            if row[f"hit_{label}"] not in ("True", "False"):
                raise ValueError(f"Invalid stored hit for reference key {key}.")
            output.append(dict(**event, method=LOCAL_AB, view="XYZ", budget=budget,
                               realized_budget=count / cell_count, selected_m3=count * cell_m ** 3,
                               density_nll=float(row["density_nll"]), hit=int(row[f"hit_{label}"] == "True"),
                               distance_m=float(row[f"distance_{label}_m"])))
    if data:
        raise ValueError("The existing local reference has extra events.")
    return output


def score(data, prepared, pool, train_chainage, device):
    edges = tuple(data.edges[axis] for axis in "ZYX")
    broad = Candidate("AB", 40, 80)
    narrow = Candidate("AB", 40, 5)
    long_broad = KernelField(pool, edges, broad, data.shape, device)
    long_narrow = KernelField(pool, edges, narrow, data.shape, device)
    rows = load_local_reference([event for _, targets, _ in prepared for event in targets],
                                math.prod(data.shape), data.config["grid"]["cell_m"])
    fixed_long = None
    for n, ((recent, weights), targets, day) in enumerate(prepared):
        if not targets:
            continue
        indices = np.asarray([(r["iz"], r["iy"], r["ix"]) for r in targets])
        recent_broad = KernelField(recent, edges, broad, data.shape, device)
        base = recent_broad.make(None, weights[0], indices, verify=fixed_long is None)
        if fixed_long is None:
            fixed_long = long_broad.make(None, None, indices, verify=True)
        moving = pool.copy()
        moving[:, 2] += day["cumulative_m"] - train_chainage
        relative = long_broad.make(moving, None, indices, verify=(n % 10 == 0))
        local_recent = KernelField(recent, edges, narrow, data.shape, device).make(None, None, indices,
                                                                                  verify=(n % 10 == 0))
        local_relative = long_narrow.make(moving, None, indices, verify=(n % 10 == 0))
        for method, field in (
            (AB, base), (LONG, relative), (MIX, torch.lerp(base, relative, WEIGHT_LONG)),
            (LONG_FIXED, fixed_long), (MIX_FIXED, torch.lerp(base, fixed_long, WEIGHT_LONG)),
            (LOCAL_LONG, local_relative), (LOCAL_MIX, torch.lerp(local_recent, local_relative, WEIGHT_LONG)),
        ):
            rows.extend(score_field(field, data, targets, method, verify=(n % 25 == 0 and method == MIX),
                                    log_ranking=method in (LOCAL_LONG, LOCAL_MIX)))
        for method, weight in zip(CLOCKS, weights[1:], strict=True):
            weighted = recent_broad.make(None, weight, indices, verify=(n % 10 == 0))
            rows.extend(score_field(weighted, data, targets, method))
        local_stored = day["stored_local_by_key"]
        local_check = score_field(local_recent, data, targets, LOCAL_AB, verify=(n == 0), log_ranking=True)
        for row in local_check:
            old = local_stored[(row["event_id"], row["budget"])]
            if (row["hit"] != old["hit"] or
                not math.isclose(row["density_nll"], old["density_nll"], abs_tol=1e-9) or
                not math.isclose(row["distance_m"], old["distance_m"], abs_tol=1e-9)):
                raise ValueError(f"Replayed local reference differs at {row['event_id']}, {row['budget']} "
                                 f"for hit/NLL/distance {[(row[k], old[k]) for k in ('hit', 'density_nll', 'distance_m')]}.")
        if n % 10 == 0:
            print(f"scored {n + 1}/{len(prepared)} days through {day['date']}", flush=True)
    return rows


def summarize(rows):
    grouped = defaultdict(dict)
    for row in rows:
        key = tuple(row[name] for name in ("date", "source_row", "event_id", "x_m", "y_m", "z_m"))
        group = grouped[(row["split"], row["budget"], row["method"])]
        if key in group:
            raise ValueError(f"Duplicate scored event key: {key}.")
        group[key] = row
    metrics, comparisons, monthly = [], [], []
    for split, budget in product(SPLITS, BUDGETS):
        arms = {method: grouped[split, budget, method] for method in METHODS}
        if not arms[AB] or any(arm.keys() != arms[AB].keys() for arm in arms.values()):
            raise ValueError(f"Methods must pair on every event in {split}, {budget}.")
        for method, arm in arms.items():
            ls = list(arm.values())
            metrics.append(dict(split=split, method=method, budget=budget, events=len(ls),
                                days=len({r["date"] for r in ls}), hits=sum(r["hit"] for r in ls),
                                realized_budget=ls[0]["realized_budget"], selected_m3=ls[0]["selected_m3"],
                                density_nll=float(np.mean([r["density_nll"] for r in ls])),
                                distance_m=float(np.mean([r["distance_m"] for r in ls]))))
        months = sorted({key[0][:7] for key in arms[AB]})
        month_idx = np.asarray([months.index(key[0][:7]) for key in arms[AB]])
        month_n = np.bincount(month_idx)
        draws = np.random.default_rng(BOOT_SEED).integers(len(months), size=(BOOT_DRAWS, len(months)))
        for lhs, rhs in PAIRS:
            diffs = np.asarray([[arms[lhs][key][m] - arms[rhs][key][m]
                                 for m in ("density_nll", "hit", "distance_m")] for key in arms[AB]])
            by_month = np.zeros((len(months), 3))
            np.add.at(by_month, month_idx, diffs)
            delta = np.mean(diffs, axis=0)
            gained = int(np.count_nonzero(diffs[:, 1] > 0))
            lost = int(np.count_nonzero(diffs[:, 1] < 0))
            if len(months) > 1:
                samples = by_month[draws].sum(axis=1) / month_n[draws].sum(axis=1)[:, None]
                low, high = np.quantile(samples, (0.025, 0.975), axis=0)
                jackknife = (by_month.sum(axis=0) - by_month) / (month_n.sum() - month_n[:, None])
                loomo = (float(jackknife[:, 0].min()), float(jackknife[:, 0].max()))
            else:
                low = high = [None] * 3
                loomo = (None, None)
            comparison = dict(split=split, budget=budget, method=lhs, reference=rhs, events=len(diffs),
                              positive_months=len(months), gained=gained, lost=lost,
                              leave_one_month_out_nll_low=loomo[0], leave_one_month_out_nll_high=loomo[1])
            for i, name in enumerate(("density_nll", "hit", "distance_m")):
                comparison.update({f"delta_{name}": float(delta[i]), f"ci95_low_{name}": low[i],
                                   f"ci95_high_{name}": high[i]})
            comparisons.append(comparison)
            for month, n, (loss, hit, distance) in zip(months, month_n, by_month, strict=True):
                monthly.append(dict(**{k: comparison[k] for k in ("split", "budget", "method", "reference")},
                                    month=month, events=int(n), nll_delta=loss / n, net_hits=int(hit),
                                    distance_delta_m=distance / n))
    return metrics, comparisons, monthly



def sparse_mass(points, axes, width, indices, cells):
    if not len(points):
        return np.full(len(indices), 1.0 / cells)
    cached = kernel_axes(points, axes, width)
    component = np.prod([axis[:, index] for axis, index in zip(cached, indices.T, strict=True)], axis=0)
    normalizer = np.prod([axis.sum(axis=1) for axis in cached], axis=0).sum()
    return (1 - BACKGROUND) * component.sum(axis=0) / normalizer + BACKGROUND / cells


def wide_training_sensitivity(data, prepared, pool, positions, reports):
    axes = tuple(data.edges[axis] for axis in "ZYX")
    count = math.prod(data.shape)
    cell_m = data.config["grid"]["cell_m"]
    width = Candidate("AB", 40, 80)
    first, last = data.config["splits"]["train"]
    wide_points, wide_positions = [], []
    training_audit = Counter()
    for day, events in data.catalog_days.items():
        if not first <= day <= last:
            continue
        points = events.xyz_m[events.bands >= 2, ::-1]
        n = len(points)
        source = reports.get(lagged(day))
        pool_label = "pilot" if day in data.splits["train"] else "outside_pilot"
        report_label = "direct_dminus2" if source else "missing_direct_dminus2"
        training_audit[(pool_label, report_label)] += n
        if source and n:
            wide_points.extend(points)
            wide_positions.extend([source[0]] * n)
    broad = np.asarray(wide_points)
    wide_positions = np.asarray(wide_positions)
    rows = []
    for (recent, _), targets, day in prepared:
        if not targets:
            continue
        indices = np.asarray([(r["iz"], r["iy"], r["ix"]) for r in targets])
        base = sparse_mass(recent, axes, width, indices, count)
        pilot_relative = pool.copy()
        pilot_relative[:, 2] += day["cumulative_m"] - positions
        wide = broad.copy()
        wide[:, 2] += day["cumulative_m"] - wide_positions
        rel = sparse_mass(pilot_relative, axes, width, indices, count)
        rel_wide = sparse_mass(wide, axes, width, indices, count)
        for event, a, b, c in zip(targets, base, rel, rel_wide, strict=True):
            nll = -np.log(np.array([a, b, c, (1 - WEIGHT_LONG) * a + WEIGHT_LONG * b,
                                    (1 - WEIGHT_LONG) * a + WEIGHT_LONG * c]) / cell_m ** 3)
            rows.append(dict(**event, recent_nll=nll[0], pilot_long_nll=nll[1], all_direct_long_nll=nll[2],
                             pilot_mix_nll=nll[3], all_direct_mix_nll=nll[4]))
    audit = [
        dict(cohort=cohort, reports=report, events=training_audit[cohort, report])
        for cohort, report in product(("pilot", "outside_pilot"), ("direct_dminus2", "missing_direct_dminus2"))
    ]
    return audit, rows


def clock_quality(daily, scored):
    status = {r["date"]: r for r in daily}
    groups = defaultdict(dict)
    for r in scored:
        if r["method"] in (AB, MIX, *CLOCKS) and r["budget"] == 0.025:
            groups[(r["split"], r["method"])][(r["date"], r["event_id"])] = r
    predicates = {
        "all": lambda row: True,
        "has_negative_delta": lambda row: row["clock_fallback_negative_advance"] > 0,
        "no_negative_delta": lambda row: row["clock_fallback_negative_advance"] == 0,
        "advance_decays_any_ab": lambda row: row["clock_ab_with_positive_decay"] > 0,
        "advance_decays_no_ab": lambda row: row["clock_ab_with_positive_decay"] == 0,
    }
    output = []
    for split, (label, predicate), method in product(SPLITS, predicates.items(), (MIX, *CLOCKS)):
        days = [r["date"] for r in daily if r["split"] == split and predicate(r)]
        base = groups[split, AB]
        compared = groups[split, method]
        keys = [key for key in base if predicate(status[key[0]])]
        delta = [compared[k]["density_nll"] - base[k]["density_nll"] for k in keys]
        hit = [compared[k]["hit"] - base[k]["hit"] for k in keys]
        output.append(dict(split=split, condition=label, method=method, reference=AB, budget=.025,
                           calendar_days=len(days), event_days=len({k[0] for k in keys}), events=len(keys),
                           delta_density_nll=float(np.mean(delta)) if delta else None, net_hits=sum(hit)))
    return output


def write_report(metrics, comparisons, data, trace, anchors, ratios, daily, support, sensitivity,
                 negative_pairs, quality):
    training_first, training_last = data.config["splits"]["train"]
    training_count = sum(r["used_in_both_long_fields"] for r in trace)
    val = data.checks["cohort"]["validation"]
    test = data.checks["cohort"]["evaluation"]
    cell = data.config["grid"]["cell_m"]
    cells = math.prod(data.shape)
    selected = {(row["split"], row["method"], row["budget"]): row for row in metrics}
    focus = {(row["method"], row["reference"]): row for row in comparisons
             if row["split"] == "evaluation" and row["budget"] == 0.025}
    text = [
        "# 石拉乌素 1208 固定 KDE 规则的外部历史回放",
        "",
        "主对照直接使用 6306 冻结的 XY 40 m、Z 80 m、前九日 A+B 等权 KDE，以及近期 75%＋长期相对 25% 的概率质量融合。"
        "长期模板来自 1208 自身训练期，权重和带宽均未在 1208 重选。日历 4 日和进尺 8 m 半衰对照沿用 6306 设定。"
        "同一批训练事件另在固定坐标下建长期背景，以检查工作面位移的贡献。另以 1208 此前在 3 月选定的 40/5 m 带宽复算相同权重的融合两端点和混合场。",
        "",
        f"沿用 1208 预先划分的空间试验，训练时间为 {training_first} 至 {training_last}。长期背景纳入 {training_count}/{len(trace)} 个训练 C+D 事件，"
        f"均有 D−2 直接日报累计进尺。2023 年 3 月配对 {val['cd_events']} 个 C+D 事件，分布在 {val['positive_days']}/{val['days']} 个目标日。"
        f"4–7 月配对 {test['cd_events']} 个 C+D 事件，分布在 {test['positive_days']}/{test['days']} 个目标日。"
        "空间评价以能量至少 10,000 J 的已收录事件为条件。队列用同日 SOS 日报事后核实，零 C+D 日计入日历分母。",
        "",
        f"配对采用日期、源行、事件 ID 和连续 XYZ。沿用空间试点描述性 XYZ 矩形，共 {cells:,} 格，每格 {cell ** 3:g} m³。"
        "按密度降序和 ZYX 平坦索引升序选取不超过预算的整格，与既有 1208 对照一致。6306 选到首次达到预算的整格。"
        "两种取整口径的误差均小于对应末格的体积。40/5 m 组三臂沿用既有 1208 对数概率排序，以一致处理极低概率并列。连续观测点到选区的距离按格盒计算。"
        "正式 XYZ 计算域、垂向联测及 D−2 日报实际到达时间仍待核定。既有 1208 日期已用于本工作面研究，结果反映跨工作面的历史回放。",
        "",
        "## 4–7 月空间结果",
        "",
        "| 方法 | XYZ 密度 NLL ↓ | 1% 命中 | 2.5% 命中 | 5% 命中 | 10% 命中 | 5% 全事件均距 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in METHODS:
        r0 = selected["evaluation", arm, BUDGETS[0]]
        hits = " | ".join(f"{selected['evaluation', arm, budget]['hits']}/{r0['events']}" for budget in BUDGETS)
        distance = selected["evaluation", arm, .05]["distance_m"]
        text.append(f"| {LABELS[arm]} | {r0['density_nll']:.4f} | {hits} | {distance:.3f} m |")
    text.extend([
        "",
        "## 留后配对差值",
        "",
        "| 比较（左减右） | NLL 差（95% 月块区间） | 逐一删月 NLL 差范围 | 2.5% 新增/失去命中 |",
        "|---|---:|---:|---:|",
    ])
    for lhs, rhs in PAIRS:
        row = focus[lhs, rhs]
        text.append(f"| {LABELS[lhs]} 对 {LABELS[rhs]} | {row['delta_density_nll']:+.4f} "
                    f"[{row['ci95_low_density_nll']:+.4f}, {row['ci95_high_density_nll']:+.4f}] | "
                    f"[{row['leave_one_month_out_nll_low']:+.4f}, {row['leave_one_month_out_nll_high']:+.4f}] | "
                    f"{row['gained']}/{row['lost']} |")
    eval_sensitivity = [r for r in sensitivity if r["split"] == "evaluation"]
    sensitivity_delta = [r["all_direct_mix_nll"] - r["recent_nll"] for r in eval_sensitivity]
    pilot_delta = [r["pilot_mix_nll"] - r["recent_nll"] for r in eval_sensitivity]
    support_n = sum(r["events"] for r in support)
    support_direct = sum(r["events"] for r in support if r["reports"] == "direct_dminus2")
    anchor_range = [r["midpoint_minus_cumulative_m"] for r in anchors if r["prior_to_validation"]]
    text.extend([
        "",
        "四个评价月的重抽区间用于描述月际变化。3 月仅一个验证月，配对表保留点估计。",
        "",
        "## 进尺口径和训练池敏感性",
        "",
        f"1208 配准 X 沿推进方向增加。训练截止前的 {len(ratios) + 1} 个日报图控制点中，相邻控制点的配准 X 变化与累计进尺变化之比分别为 "
        f"{'、'.join(f'{value:.3f}' for value in ratios)}，X 与累计进尺的原点差为 {min(anchor_range):.2f} 至 {max(anchor_range):.2f} m。"
        "采用 6306 式的名义 1 m/m 平移，以目标日与训练事件日各自 D−2 累计进尺之差沿 X 平移。"
        "共同原点在差分时抵消。图点仅用于口径核查，各日的预报输入不使用图点内插。",
        "",
    ])
    for split, label in (("validation", "3 月"), ("evaluation", "4–7 月")):
        group = [r for r in daily if r["split"] == split]
        misses = sum(r["clock_fallback_missing_report"] for r in group)
        negative = sum(r["clock_fallback_negative_advance"] for r in group)
        historical = sum(r["n_ab_history"] for r in group)
        negative_days = [r for r in group if r["clock_fallback_negative_advance"]]
        month_counts = Counter(r["date"][:7] for r in negative_days)
        affected = "、".join(f"{month}（{n} 日）" for month, n in sorted(month_counts.items())) or "无"
        text.append(f"{label}按全目标日计，{historical:,} 条 A+B 历史窗口记录中有 {misses:,} 条缺历史锚点，"
                    f"{negative:,} 条累计差为负。负差覆盖 {len(negative_days)}/{len(group)} 个目标日和 "
                    f"{sum(r['n_cd'] for r in negative_days)} 个评价事件，按目标日归于 {affected}。回退进尺权重为 1。")
        details = [r for r in negative_pairs if r["split"] == split]
        if details:
            worst = min(details, key=lambda r: r["delta_m"])
            text.append(f"累计负差最小值 {worst['delta_m']:.1f} m，目标日锚点日报为 {worst['target_report_date']}，"
                        f"历史事件锚点日报为 {worst['history_report_date']}。")
        text.append("")
    observed = {row["condition"]: row for row in quality
                if row["split"] == "evaluation" and row["method"] == CLOCKS[1]}
    effective = observed["advance_decays_any_ab"]
    clean = observed["no_negative_delta"]
    full = observed["all"]
    text.extend([
        f"评价期进尺钟实际对至少一个 A+B 历史事件施加衰减的子集有 {effective['events']}/{full['events']} 个评价事件。"
        f"该子集中进尺钟相对等权的 NLL 差为 {effective['delta_density_nll']:+.4f}，全样本为 {full['delta_density_nll']:+.4f}。"
        f"删除有负差回退的目标日后剩余 {clean['events']} 个评价事件，进尺钟配对 NLL 差为 {clean['delta_density_nll']:+.4f}。"
        "累计读数回退也影响长期背景的平移，日报对账表保留了相关日期和原路径。",
        "",
    ])
    text.extend([
        f"训练窗口内共 {support_n} 个目录 C+D 事件，有 {support_direct} 个具备直接 D−2 日报。"
        f"由主分析的 {training_count} 个试点训练事件扩至全部 {support_direct} 个有直接 D−2 日报的训练事件后，"
        f"留后 75/25 相对近期等权的 NLL 差由 {np.mean(pilot_delta):+.4f} 变为 {np.mean(sensitivity_delta):+.4f}。"
        "扩训练池仅复算逐事件 NLL。",
        "",
        "复算可在本研究目录用 env2 执行 python -B run_kde_external_1208.py。"
        "逐事件、逐月配对、名单、日报追踪和冻结协议均随结果保存。",
    ])
    (OUT / "阶段小结.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Freeze input protocol without scoring any fields.")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    hashes = source_hashes()
    data = load_spatial_pilot(PILOT)
    verify_frozen_rules(data)
    calendar = {row["date"]: row for row in read_csv(PILOT / "data/source/daily_catalog.csv")}
    raw_events = {row["event_id"]: row for row in read_csv(PILOT / "data/source/events_local.csv")}
    reports = direct_reports(calendar)
    anchors, ratios = audit_anchors(calendar, data)
    pool, positions, trace = choose_training(data, reports, raw_events)
    negative_pairs = []
    prepared = [prepare_day(data, split, target, reports, raw_events, negative_pairs)
                for split in SPLITS for target in data.splits[split]]
    daily = [day for _, _, day in prepared]
    local_rows = load_local_reference([event for _, targets, _ in prepared for event in targets],
                                      math.prod(data.shape), data.config["grid"]["cell_m"])
    local_by_day = defaultdict(dict)
    for row in local_rows:
        local_by_day[row["date"]][(row["event_id"], row["budget"])] = row
    protocol = dict(
        design="Cross-workface historical replay on a pre-existing 1208 spatial pilot cohort.",
        fitted_in_1208="Long-term template only. Local bandwidth sensitivity uses prior 1208 validation selection.",
        forecast_origin="Target date 00:00 Asia/Shanghai. D−2 direct report historical availability is assumed.",
        train_period=data.config["splits"]["train"], cohorts=data.checks["cohort"],
        grid=data.config["grid"], formal_xyz_grid=False,
        primary_training_events=len(pool), known_training_excluded_missing_report=len(trace) - len(pool),
        background=BACKGROUND, bandwidth_xy_z_m=[40, 80], mix_long_probability_weight=WEIGHT_LONG,
        alpha_local_sensitivity=WEIGHT_LONG, local_selected_bandwidth_xy_z_m=[40, 5],
        lookback_calendar_days=LOOKBACK, direct_report_lag_days=LAG,
        relative_shift="local X plus direct cumulative chainage difference at 1 m/m; no map anchors used",
        pre_validation_anchor_change_ratio=ratios,
        half_lives={"calendar_days": HALF_DAYS, "advance_m": HALF_METRES},
        advance_fallback="weight 1 on missing history D−2 anchor or negative difference",
        source_sha256=hashes, budgets=BUDGETS, bootstrap_draws=BOOT_DRAWS, bootstrap_seed=BOOT_SEED,
        budget_rule="floor(fraction * all 125 m3 cells); matched to locally selected KDE; stable C-order ties",
        declared_primary_pairs=PAIRS, event_pairing="split/date/source_row/event_id/continuous XYZ/budget")
    OUT.mkdir(parents=True, exist_ok=True)
    write_json(OUT / "protocol.json", protocol)
    write_csv(OUT / "training_events.csv", trace)
    write_csv(OUT / "daily_trace.csv", daily)
    write_csv(OUT / "face_anchor_check.csv", anchors)
    if negative_pairs:
        write_csv(OUT / "clock_negative_pairs.csv", negative_pairs)
    print(f"preflight passed: {len(pool)} training C+D, {len(local_rows) // len(BUDGETS)} scored C+D", flush=True)
    if args.preflight:
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu to replay with the CPU backend.")
    for _, _, day in prepared:
        day["stored_local_by_key"] = local_by_day[day["date"]]
    scored = score(data, prepared, pool, positions, torch.device(args.device))
    metrics, pairs, monthly = summarize(scored)
    support, sensitivity = wide_training_sensitivity(data, prepared, pool, positions, reports)
    quality = clock_quality(daily, scored)
    sparse_by_id = {r["event_id"]: r for r in sensitivity}
    for row in scored:
        if row["method"] in (AB, MIX, LONG):
            key = {AB: "recent_nll", MIX: "pilot_mix_nll", LONG: "pilot_long_nll"}[row["method"]]
            expected = sparse_by_id[row["event_id"]][key]
            if not math.isclose(row["density_nll"], expected, abs_tol=1e-9):
                raise ValueError(f"Full-grid NLL disagrees with sparse replay for {row['event_id']}.")
    if source_hashes() != hashes:
        raise RuntimeError("An original input changed during replay.")
    for path, rows in (("event_metrics.csv", scored), ("metrics.csv", metrics), ("paired_deltas.csv", pairs),
                       ("monthly_deltas.csv", monthly), ("training_support.csv", support),
                       ("training_sensitivity_nll.csv", sensitivity), ("clock_quality.csv", quality)):
        write_csv(OUT / path, rows)
    write_report(metrics, pairs, data, trace, anchors, ratios, daily, support, sensitivity,
                 negative_pairs, quality)
    write_json(OUT / "completion.json", dict(device=args.device, kernel_arms=list(METHODS), scored_rows=len(scored), script_sha256=sha256(Path(__file__)),
                                             distinct_events=len(sensitivity), source_hashes_rechecked=True,
                                             existing_local_scores_replayed=len(local_rows),
                                             sparse_dense_nll_checked=len(sensitivity) * 3))
    print(f"complete: {len(scored)} event/budget/method rows", flush=True)


if __name__ == "__main__":
    main()

