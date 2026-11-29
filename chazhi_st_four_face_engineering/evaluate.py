"""Paired evaluation of engineering-only forecasts on whole held-out faces."""

from importlib.util import module_from_spec, spec_from_file_location
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[1]
_SPEC = spec_from_file_location(
    "_existing_relative_face_scores", WORKSPACE / "chazhi_st_multiworkface_relative" / "evaluate.py",
)
_COMMON = module_from_spec(_SPEC)
_SPEC.loader.exec_module(_COMMON)
AREA_BUDGETS = _COMMON.AREA_BUDGETS
COUNT_METRICS = _COMMON.COUNT_METRICS
BLOCK_LENGTH = _COMMON.BLOCK_LENGTH
BOOTSTRAP_DRAWS = _COMMON.BOOTSTRAP_DRAWS
BOOTSTRAP_SEED = _COMMON.BOOTSTRAP_SEED

EVENT_KEYS = ["date", "event_id", "ix", "iy"]
EVENT_COLUMNS = ["model", *EVENT_KEYS, "mass", "mass_nll", "area_before_m2", "area_through_m2", *AREA_BUDGETS]
GROUP_KEYS = ["site", "cohort", "threshold_j"]


def target_calendar(site):
    dates = np.asarray(site.dates, dtype="datetime64[D]")
    eligible = np.asarray(getattr(site, "eligible", np.ones(len(dates), dtype=bool)), dtype=bool)
    if dates.ndim != 1 or eligible.shape != dates.shape or np.isnat(dates).any() or np.any(dates[1:] <= dates[:-1]):
        raise ValueError("Target calendar must be strictly increasing with one eligibility flag per day")
    return dates, eligible


def grid_area(site):
    axes = getattr(site, "edges", None)
    if axes is None or len(axes) < 2:
        raise ValueError(f"Spatial forecasts for {site.name} require two grid-edge arrays")
    dx, dy = (np.diff(np.asarray(edges, dtype=float)) for edges in axes[:2])
    if any(not len(widths) or not np.all(np.isfinite(widths) & (widths > 0)) for widths in (dx, dy)):
        raise ValueError("Expected finite, positive XY cell widths")
    return (len(dx), len(dy)), (dy[:, None] * dx[None, :]).ravel()


def area_before_each_event(density, area, event_indices):
    """Use the previous cross-face stable Y then X tie-breaking convention."""
    levels, repeats = np.unique(event_indices, return_counts=True)
    preceding = {}
    for index in levels:
        level = density[index]
        tolerance = np.finfo(float).eps * 16 * abs(level)
        higher_area = area[density > level + tolerance].sum()
        earlier_ties = area[:index][np.abs(density[:index] - level) <= tolerance].sum()
        preceding[index] = higher_area + earlier_ties
    return np.array([preceding[index] for index in event_indices]), repeats


def poisson_row(expected, observed, spatial_nll, spatial_factorial):
    rate = float(expected)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError("Expected count must be finite and nonnegative")
    log_term = -observed * math.log(rate) if observed and rate > 0 else (math.inf if observed else 0.0)
    base = rate + log_term
    probability = -math.expm1(-rate)
    return {
        "expected_count": rate,
        "prob_any": probability,
        "count_nll": base + math.lgamma(1 + observed),
        "count_brier": (probability - (observed > 0)) ** 2,
        "count_mae": abs(rate - observed),
        "joint_nll": base + spatial_factorial + spatial_nll,
    }


class _Fold:
    def __init__(self, site, cohort, threshold):
        self.site = str(site.name)
        self.packet = site
        self.cohort = str(cohort)
        self.threshold = float(threshold)
        self.dates, self.eligible = target_calendar(site)
        keep = np.asarray(site.event_energy, dtype=float) >= self.threshold
        self.event_rows = np.flatnonzero(keep)
        targets = pd.DataFrame({"day": np.asarray(site.event_day, dtype=int)[keep],
                                "event_id": np.asarray(site.event_id, dtype=str)[keep]})
        if (targets.day < 0).any() or (targets.day >= len(self.dates)).any() or targets.duplicated(["day", "event_id"]).any():
            raise ValueError(f"Invalid {self.site} event identification or day index")
        self.target_table = targets
        self.targets = dict(tuple(targets.groupby("day", sort=False)))
        self.shape = None
        self.area_m2 = np.nan
        self.daily = []
        self.events = []
        self.seen = set()

    def require_grid(self):
        """Count-only evaluation does not require any spatial coordinates."""
        if self.shape is None:
            self.shape, self.area = grid_area(self.packet)
            self.area_m2 = float(self.area.sum())
            locations = np.asarray(self.packet.event_cells, dtype=int)[self.event_rows, :2]
            targets = self.target_table.assign(ix=locations[:, 0], iy=locations[:, 1])
            targets["flat_yx"] = np.ravel_multi_index((targets.iy, targets.ix), self.shape[::-1])
            self.targets = dict(tuple(targets.groupby("day", sort=False)))

    def score(self, day, arm, field, expected_count):
        day = int(day)
        arm = str(arm)
        if not 0 <= day < len(self.dates) or not self.eligible[day]:
            raise ValueError(f"{self.site} day index {day} is outside the eligible evaluation calendar")
        date = str(self.dates[day])
        if (arm, day) in self.seen:
            raise ValueError(f"{self.site} {date} repeated the {arm} forecast in {self.cohort}")
        spatial = field is not None
        if spatial:
            self.require_grid()
        targets = self.targets.get(day)
        n_events = 0 if targets is None else len(targets)
        if not spatial and expected_count is None:
            raise ValueError("A forecast must provide either a spatial mass or a count rate")
        daily = {"model": arm, "date": date, "events": n_events, "has_location": spatial,
                 "spatial_nll_sum": 0.0 if spatial else np.nan}
        cell_factorial = 0.0 if spatial else np.nan
        if spatial:
            xy = np.asarray(field, dtype=float)
            if xy.shape != self.shape or np.any(~np.isfinite(xy) | (xy < 0)):
                raise ValueError(f"{self.site} {date} expects finite nonnegative mass on grid {self.shape}")
            mass = xy.T.ravel()
            total = mass.sum()
            if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=2e-5):
                raise ValueError(f"{self.site} {date} mass of {arm} is {total}, expected one")
            if n_events:
                mass = mass / total
                indices = targets.flat_yx.to_numpy(dtype=int)
                ranks, repeats = area_before_each_event(mass / self.area, self.area, indices)
                event = targets[["event_id", "ix", "iy"]].copy()
                event.insert(0, "date", date)
                event.insert(0, "model", arm)
                event["mass"] = mass[indices]
                with np.errstate(divide="ignore"):
                    event["mass_nll"] = -np.log(event.mass)
                event["area_before_m2"] = ranks
                event["area_through_m2"] = ranks + self.area[indices]
                for metric, share in AREA_BUDGETS.items():
                    event[metric] = (ranks < self.area_m2 * share).astype(np.int8)
                self.events.append(event)
                daily["spatial_nll_sum"] = event.mass_nll.sum()
                cell_factorial = sum(math.lgamma(1 + int(n)) for n in repeats)
        if expected_count is not None:
            daily.update(poisson_row(expected_count, n_events, daily["spatial_nll_sum"], cell_factorial))
        self.daily.append(daily)
        self.seen.add((arm, day))

    def identity(self, frame):
        return frame.assign(site=self.site, cohort=self.cohort, threshold_j=self.threshold)

    def finish(self, reference):
        daily = pd.DataFrame(self.daily)
        events = pd.concat(self.events, ignore_index=True) if self.events else pd.DataFrame(columns=EVENT_COLUMNS)
        arms = {name: values.sort_values("date").reset_index(drop=True)
                for name, values in daily.groupby("model", sort=False)}
        if reference not in arms:
            reference = "constant" if "constant" in arms else next(iter(arms))
        dates = arms[reference].date
        location_arms = []
        event_groups = {}
        for name, values in arms.items():
            pd.testing.assert_frame_equal(arms[reference][["date", "events"]], values[["date", "events"]])
            if values.has_location.nunique() != 1:
                raise ValueError(f"{name} changed the forecast type within the common cohort")
            if values.has_location.iloc[0]:
                event_groups[name] = events.loc[events.model.eq(name)].sort_values(EVENT_KEYS).reset_index(drop=True)
                location_arms.append(name)
        if location_arms:
            for rows in event_groups.values():
                pd.testing.assert_frame_equal(event_groups[location_arms[0]][EVENT_KEYS], rows[EVENT_KEYS])

        origin = pd.Timestamp(dates.iloc[0])
        daily_blocks = (pd.to_datetime(dates) - origin).dt.days.to_numpy(dtype=int) // BLOCK_LENGTH
        block_count = int(daily_blocks.max()) + 1
        sample = np.random.default_rng(BOOTSTRAP_SEED).integers(block_count, size=(BOOTSTRAP_DRAWS, block_count))
        summaries = []
        for name, days in arms.items():
            rows = event_groups.get(name)
            total = int(days.events.sum())
            observation_days = int(days.events.gt(0).sum())
            stats = {key: float(days[key].mean()) if key in days else np.nan for key in COUNT_METRICS}
            spatially_scored = rows is not None and len(rows) > 0
            if spatially_scored:
                ordered_areas = np.sort(rows.area_through_m2.to_numpy(dtype=float))
                area_80 = ordered_areas[math.ceil(0.8 * len(rows)) - 1]
            else:
                area_80 = np.nan
            event_blocks = len(np.unique(daily_blocks[days.events.gt(0)]))
            summaries.append({"model": name, "test_days": len(days), "positive_days": observation_days,
                              "empty_days": len(days) - observation_days, "events": total, "event_14d_blocks": event_blocks,
                              "low_event_support": total < 10 or event_blocks < 4, "area_m2": self.area_m2,
                              "mass_nll": rows.mass_nll.mean() if spatially_scored else np.nan,
                              **{key: int(rows[key].sum()) if spatially_scored else np.nan for key in AREA_BUDGETS},
                              "area_for_80pct_events_m2": area_80, "area_for_80pct_events_pct": area_80 * 100 / self.area_m2,
                              "expected_events": days.expected_count.sum(min_count=1) if "expected_count" in days else np.nan,
                              **stats})

        comparisons = []
        ordered = [reference, *(name for name in arms if name != reference)]
        for base, name in combinations(ordered, 2):
            for metric in COUNT_METRICS:
                if metric in arms[base] and metric in arms[name] and arms[base][metric].notna().all() and arms[name][metric].notna().all():
                    comparisons.append(compare(base, name, metric, arms[base][metric], arms[name][metric], daily_blocks, sample))
            if base in event_groups and name in event_groups:
                first, second = event_groups[base], event_groups[name]
                event_blocks = (pd.to_datetime(first.date) - origin).dt.days.to_numpy(dtype=int) // BLOCK_LENGTH
                if len(first):
                    for metric in ("mass_nll", *AREA_BUDGETS):
                        comparisons.append(compare(base, name, metric, first[metric], second[metric], event_blocks, sample,
                                                   min_blocks=4, min_records=10))
        paired = pd.DataFrame(comparisons, columns=[*_COMMON.METRIC_COLUMNS, "status"])
        return self.identity(pd.DataFrame(summaries)), self.identity(daily), self.identity(events), self.identity(paired)


def compare(base, name, metric, first, second, blocks, sample, min_blocks=4, min_records=1):
    """Keep catastrophic zero-mass forecasts visible, and omit intervals on sparse folds."""
    a, b = first.to_numpy(dtype=float), second.to_numpy(dtype=float)
    support = int(len(np.unique(blocks)))
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        am, bm = a.mean(), b.mean()
        delta = 0.0 if am == bm and math.isfinite(am) else (np.nan if am == bm else bm - am)
        status = "nonfinite_loss"
    elif support < min_blocks or len(a) < min_records:
        delta = (b - a).mean()
        status = "sparse"
    else:
        return {**_COMMON.paired_row(base, name, metric, b - a, blocks, sample), "status": "estimated"}
    return {"reference": base, "comparison": name, "metric": metric, "delta": delta,
            "q025": np.nan, "q975": np.nan, "blocks": support, "status": status}


class Evaluator:
    """Collect matched forecasts across held-out faces without retaining forecast grids."""

    def __init__(self, output_dir, threshold=10_000.0):
        self.output_dir = Path(output_dir)
        self.threshold = float(threshold)
        if not math.isfinite(self.threshold) or self.threshold < 0:
            raise ValueError("Energy threshold in joules must be finite and nonnegative")
        self.folds = {}

    def score(self, site, day, arm, mass, mu, cohort="main"):
        key = (str(site.name), str(cohort))
        if key not in self.folds:
            self.folds[key] = _Fold(site, cohort, self.threshold)
        self.folds[key].score(day, arm, mass, mu)

    def finish(self, reference="gaussian"):
        if not self.folds:
            raise ValueError("No held-out face forecasts were scored")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        frames = [fold.finish(reference) for fold in self.folds.values()]
        summary, daily, events, paired = (
            pd.concat([frame[index] for frame in frames], ignore_index=True) for index in range(4)
        )
        for filename, table in (("summary", summary), ("daily_scores", daily), ("event_scores", events), ("paired_14d", paired)):
            cols = [*GROUP_KEYS, *(name for name in table.columns if name not in GROUP_KEYS)]
            table[cols].to_csv(self.output_dir / f"{filename}.csv", index=False)
        protocols = {
            "threshold_j": self.threshold, "grid_mass_axes": ["x", "y"],
            "area_budgets": AREA_BUDGETS,
            "area_to_capture_events": "Smallest common daily area budget that reaches the requested observed event count; includes the full final cell.",
            "count_probabilities": "Poisson mean mu, with P(any) = 1-exp(-mu) and for a cell P(any) = 1-exp(-mu*p).",
            "zero_events": "Usable zero-event dates enter count and joint metrics; dates without an event do not enter conditional location metrics.",
            "low_spatial_support": "Fewer than 10 events or 4 blocks containing events; paired intervals are omitted.",
            "bootstrap": {"block_days": BLOCK_LENGTH, "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED},
        }
        (self.output_dir / "scoring_protocol.json").write_text(json.dumps(protocols, indent=2) + "\n", encoding="utf-8")
        return summary
