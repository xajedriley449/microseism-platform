"""Order-invariant catalogue pooling and the fixed statistical comparators."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from run_engineering_additive import FLOOR
from run_history_order import FitBatch, LagGrid, SUMMARY, predictors, solve_rate, solve_shape
from scenario_rate import rate_options, scenario_columns


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "spatial_fusion_6307"
PREVIOUS = HERE / "next_experiments" / "cold_start_extension" / "history_order"
COLD = HERE / "next_experiments" / "cold_start_6307"
SEEDS = (6307101, 6307102, 6307103)
POOL, TWO = "stat_7days", "stat_4plus3"
STAT, CNN, FUSED = "stat_engineering", "cnn_engineering", "cnn_7days"
SKIP = -1
OUTAGE = {"none": (), "last1": (6,), "last3": (4, 5, 6), "all7": tuple(range(7)),
          "older4": (0, 1, 2, 3)}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def aggregate(tiles, counts, known):
    """Sum only observed days. The order never appears in either output."""
    support = known.sum(axis=0)
    pooled = np.where(known, tiles, 0.).sum(axis=-2, dtype=np.float64) / support.clip(min=1)
    rate = np.where(known, counts, 0.).sum(axis=0, dtype=np.float64) / support.clip(min=1)
    return (np.log1p(pooled).clip(0, 3).astype(np.float32),
            np.r_[np.log1p(rate).clip(0, 3), support / 7].astype(np.float32))


class PooledGrid(LagGrid):
    def pool(self, day, slots=OUTAGE["all7"]):
        known = self.known[day].copy()
        keep = np.zeros(7, dtype=bool)
        keep[list(slots)] = True
        known &= keep[:, None]
        totals = np.zeros((*self.qshape, 2), dtype=np.float64)
        for lag, band in zip(*np.nonzero(known), strict=True):
            totals[..., band] += self._kernel(self.antecedent[day, lag], band)
        support = known.sum(axis=0)
        density = totals / support.clip(min=1)
        count_rate = np.where(known, self.history[day], 0).sum(axis=0) / support.clip(min=1)
        return (np.log1p(density).clip(0, 3).astype(np.float32),
                np.r_[np.log1p(count_rate).clip(0, 3), support / 7].astype(np.float32))


def historical_rates(fit, table):
    params = fit["engineering_rate"]
    if "coefficients" not in params:
        return np.full(len(table), params["source_rate"], dtype=float)
    args = (params["source_rate"], np.array(params["coefficients"]), np.array(params["location"]),
            np.array(params["scale"]), np.array(params["source_supported_columns"]))
    return rate_options(args, scenario_columns(table))[params["chosen_variant"]]


def statistical_fit(grids, tables, plan, archived):
    beta = np.asarray(archived["spatial_beta"], np.float32)
    batches, counts, offsets, contexts = [], [], [], []
    for name, mask in plan.train_masks.items():
        grid = grids[name]
        days = np.flatnonzero(mask & grid.any_known)
        counts.append(grid.tallies[days])
        offsets.append(historical_rates(archived, tables[name])[days])
        positive = days[grid.tallies[days] > 0]
        quad = np.empty((len(positive), len(grid.qlog_area), 4), dtype=np.float32)
        log_base = np.empty(quad.shape[:2], dtype=np.float64)
        event_sum = np.zeros(4)
        uniform = np.exp(grid.qlog_area.astype(float)) / grid.area.sum()
        context = []
        row = 0
        for day in days:
            maps, features = grid.pool(day)
            # Tying the two window coefficients by duplicating pooled features
            # preserves the effective ridge penalty of the archived two-window fit.
            context.append(np.tile(features, 2))
            if grid.tallies[day] == 0:
                continue
            quad[row] = np.tile(maps.reshape(-1, 2), (1, 2))
            linear = grid.spatial_features(day, grid.qindex) @ beta.astype(float) + grid.qlog_area
            log_base[row] = np.log((1-FLOOR) * np.exp(linear-logsumexp(linear)) + FLOOR * uniform)
            cells = grid.event_cells[grid.event_day == day]
            event_sum += np.tile(grid.event_features(maps, cells).sum(axis=0, dtype=float), 2)
            row += 1
        contexts.append(np.asarray(context))
        if len(positive):
            batches.append(FitBatch(grid.tallies[positive], quad, event_sum, log_base))
    spatial, shape_info = solve_shape(batches)
    count, count_info = solve_rate(np.concatenate(contexts), np.concatenate(counts), np.concatenate(offsets))
    return {"pool_shape": (spatial[:2] + spatial[2:]).tolist(),
            "pool_rate": (count[:4] + count[4:]).tolist(), "shape_fit": shape_info, "count_fit": count_info,
            "two_shape": archived["shape_models"][SUMMARY]["weights"], "two_rate": archived["count_models"][SUMMARY]["weights"],
            "beta": beta.tolist()}


def statistical_predict(grid, day, beta, mu, fit):
    mass = grid.mass(beta, day)
    fields = {STAT: (mass, mu)}
    if not grid.any_known[day]:
        fields.update({POOL: (mass, mu), TWO: (mass, mu)})
        return fields
    maps, context = grid.pool(day)
    record = grid.window(day)
    for key, tile, features, w, v in (
            (POOL, maps, context, fit["pool_shape"], fit["pool_rate"]),
            (TWO, predictors(record, SUMMARY, spatial=True), predictors(record, SUMMARY, spatial=False),
             fit["two_shape"], fit["two_rate"])):
        shape = grid.adjust_field(mass, tile, np.asarray(w), tuple(range(tile.shape[-1])))
        fields[key] = (shape, mu * float(np.exp(features @ np.asarray(v))))
    return fields


def check_permutations(grid, days):
    checked = 0
    for day in days:
        record = grid.window(day)
        p, h = grid.pool(day)
        for order in (np.arange(7)[::-1], np.array([2, 6, 0, 5, 1, 4, 3])):
            a, b = aggregate(record.tiles[..., order, :], record.counts[order], record.known[order])
            np.testing.assert_array_equal(a, p)
            np.testing.assert_array_equal(b, h)
            checked += 1
    return checked
