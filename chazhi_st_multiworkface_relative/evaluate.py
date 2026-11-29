"""Score target labels against forecasts generated without a target seismic history."""

from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ENERGY_THRESHOLD_J = 10_000
AREA_BUDGETS = {"hit_1": 0.01, "hit_2p5": 0.025, "hit_5": 0.05, "hit_10": 0.10}
COUNT_METRICS = ("count_nll", "count_brier", "count_mae", "joint_nll")
METRIC_COLUMNS = ("comparison", "reference", "metric", "delta", "q025", "q975", "blocks")
BLOCK_LENGTH = 14
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 63061208


class Scorer:
    """Store event and day scores, discarding each forecast grid after evaluation."""

    def __init__(self, site, outdir):
        self.site = str(site.name)
        self.outdir = Path(outdir)
        self.dates = np.asarray(site.dates, dtype="datetime64[D]")
        self.eligible = np.asarray(site.eligible, dtype=bool)
        if self.dates.ndim != 1 or self.dates.shape != self.eligible.shape or np.any(self.dates[1:] <= self.dates[:-1]):
            raise ValueError("Expected a strictly increasing target calendar with one eligibility flag per day")
        dx, dy = (np.diff(np.asarray(edges, dtype=float)) for edges in site.edges[:2])
        if any(not len(widths) or not np.all(np.isfinite(widths) & (widths > 0)) for widths in (dx, dy)):
            raise ValueError("Expected finite, positive XY cell widths")
        self.shape = (len(dx), len(dy))
        self.area = (dy[:, None] * dx[None, :]).ravel()
        self.area_m2 = self.area.sum()

        cd = np.asarray(site.event_energy) >= ENERGY_THRESHOLD_J
        source = pd.DataFrame({"day": np.asarray(site.event_day, dtype=int)[cd],
                               "event_id": np.asarray(site.event_id, dtype=str)[cd]})
        source[["ix", "iy"]] = np.asarray(site.event_cells, dtype=int)[cd]
        if (source.day < 0).any() or (source.day >= len(self.dates)).any() or source.duplicated(["day", "event_id"]).any():
            raise ValueError("Invalid C+D event identity or day index")
        source["flat_yx"] = np.ravel_multi_index((source.iy, source.ix), self.shape[::-1])
        self.days_to_events = dict(tuple(source.groupby("day", sort=False)))
        self.daily = []
        self.events = []
        self.seen = set()

    def add(self, name, day_index, mass_xy, expected_count):
        day = int(day_index)
        date = str(self.dates[day]) if 0 <= day < len(self.dates) else str(day)
        if not 0 <= day < len(self.dates) or not self.eligible[day]:
            raise ValueError(f"{self.site} {date} does not have an eligible evaluation day")
        if (name, day) in self.seen:
            raise ValueError(f"{name} repeated a forecast for {self.site} {date}")
        field = np.asarray(mass_xy, dtype=float)
        if field.shape != self.shape or not np.all(np.isfinite(field) & (field >= 0)):
            raise ValueError(f"Expected a nonnegative finite XY mass grid of shape {self.shape}")
        mass = field.T.ravel()
        total = mass.sum()
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=2e-5):
            raise ValueError(f"{name} {date} total mass {total} differs from one")
        mass = mass / total

        target = self.days_to_events.get(day)
        n_cd = 0 if target is None else len(target)
        daily = {"model": name, "date": date, "events": n_cd, "spatial_nll_sum": 0.0}
        cell_factorial = 0.0
        if n_cd:
            indices = target.flat_yx.to_numpy(dtype=int)
            cell_mass = mass[indices]
            if (cell_mass <= 0).any():
                raise ValueError(f"{name} {date} assigns zero conditional probability to an observed cell")
            levels, repeats = np.unique(indices, return_counts=True)
            density = mass / self.area
            preceding = {}
            for index in levels:
                level = density[index]
                tolerance = np.finfo(float).eps * 16 * abs(level)
                higher = self.area[density > level + tolerance].sum()
                earlier_ties = self.area[:index][np.abs(density[:index] - level) <= tolerance].sum()
                preceding[index] = higher + earlier_ties
            events = target[["event_id", "ix", "iy"]].copy()
            events.insert(0, "date", date)
            events.insert(0, "model", name)
            events["mass"] = cell_mass
            events["mass_nll"] = -np.log(cell_mass)
            events["area_before_m2"] = [preceding[index] for index in indices]
            for metric, budget in AREA_BUDGETS.items():
                events[metric] = (events.area_before_m2 < self.area_m2 * budget).astype(np.int8)
            daily["spatial_nll_sum"] = events.mass_nll.sum()
            cell_factorial = sum(math.lgamma(1 + int(n)) for n in repeats)

        if expected_count is not None:
            rate = float(expected_count)
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError(f"{name} {date} expected count must be finite and positive")
            p_any = -math.expm1(-rate)
            poisson_base = rate - n_cd * math.log(rate)
            daily.update({"expected_count": rate, "prob_any_cd": p_any,
                          "count_nll": poisson_base + math.lgamma(1 + n_cd),
                          "count_brier": (p_any - (n_cd > 0)) ** 2,
                          "count_mae": abs(rate - n_cd),
                          "joint_nll": poisson_base + cell_factorial + daily["spatial_nll_sum"]})
        if n_cd:
            self.events.append(events)
        self.daily.append(daily)
        self.seen.add((name, day))

    def finish(self, reference="uniform"):
        if not self.daily:
            raise ValueError("No target forecasts were scored")
        daily = pd.DataFrame(self.daily)
        event_columns = ["model", "date", "event_id", "ix", "iy", "mass", "mass_nll", "area_before_m2", *AREA_BUDGETS]
        events = pd.concat(self.events, ignore_index=True) if self.events else pd.DataFrame(columns=event_columns)
        arms = {name: frame.sort_values("date").reset_index(drop=True) for name, frame in daily.groupby("model", sort=False)}
        if reference not in arms:
            raise ValueError(f"Reference arm {reference} was not scored")
        dates = arms[reference].date
        for arm in arms.values():
            pd.testing.assert_series_equal(dates, arm.date)
        event_keys = ["date", "event_id", "ix", "iy"]
        event_groups = {name: events.loc[events.model.eq(name)].sort_values(event_keys).reset_index(drop=True) for name in arms}
        for rows in event_groups.values():
            pd.testing.assert_frame_equal(event_groups[reference][event_keys], rows[event_keys])

        summary = []
        for name, days in arms.items():
            rows = event_groups[name]
            statistics = {key: days[key].mean() if key in days else np.nan for key in COUNT_METRICS}
            summary.append({"model": name, "site": self.site, "test_days": len(days),
                            "positive_days": int(days.events.gt(0).sum()), "events": len(rows),
                            "area_m2": self.area_m2, "mass_nll": rows.mass_nll.mean(),
                            **{metric: int(rows[metric].sum()) for metric in AREA_BUDGETS},
                            "expected_events": days.expected_count.sum(min_count=1) if "expected_count" in days else np.nan,
                            **statistics})

        date0 = pd.Timestamp(dates.iloc[0])
        metrics = []
        ordered = [reference, *(name for name in arms if name != reference)]
        daily_blocks = (pd.to_datetime(dates) - date0).dt.days.to_numpy() // BLOCK_LENGTH
        event_dates = event_groups[reference].date
        event_blocks = (pd.to_datetime(event_dates) - date0).dt.days.to_numpy() // BLOCK_LENGTH
        total_blocks = int(daily_blocks.max()) + 1
        resamples = np.random.default_rng(BOOTSTRAP_SEED).integers(total_blocks, size=(BOOTSTRAP_DRAWS, total_blocks))
        for base, name in combinations(ordered, 2):
            for metric in COUNT_METRICS:
                if metric in arms[base] and metric in arms[name]:
                    change = arms[name][metric].to_numpy() - arms[base][metric].to_numpy()
                    metrics.append(paired_row(base, name, metric, change, daily_blocks, resamples))
            if len(event_dates):
                for metric in ("mass_nll", *AREA_BUDGETS):
                    change = event_groups[name][metric].to_numpy() - event_groups[base][metric].to_numpy()
                    metrics.append(paired_row(base, name, metric, change, event_blocks, resamples))

        self.outdir.mkdir(parents=True, exist_ok=True)
        daily.to_csv(self.outdir / "daily_scores.csv", index=False)
        events.to_csv(self.outdir / "event_scores.csv", index=False)
        summary = pd.DataFrame(summary)
        summary.to_csv(self.outdir / "summary.csv", index=False)
        pd.DataFrame(metrics, columns=METRIC_COLUMNS).to_csv(self.outdir / "paired_14d.csv", index=False)
        metadata = {"target": self.site, "date_start": dates.iloc[0], "date_end": dates.iloc[-1],
                    "test_days": len(dates), "energy_threshold_j": ENERGY_THRESHOLD_J, "area_m2": self.area_m2,
                    "area_ties": "Stable Y then X order for equal density; the cell crossing a budget is counted.",
                    "bootstrap": {"method": "paired 14-calendar-day block resamples", "draws": BOOTSTRAP_DRAWS,
                                  "seed": BOOTSTRAP_SEED, "blocks": total_blocks}}
        (self.outdir / "scoring_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        return summary


def paired_row(base, name, metric, change, blocks, resamples):
    valid = np.isfinite(change)
    if not valid.any():
        return {"comparison": name, "reference": base, "metric": metric,
                "delta": np.nan, "q025": np.nan, "q975": np.nan, "blocks": 0}
    size = resamples.shape[1]
    weight = np.bincount(blocks[valid], minlength=size)
    sums = np.bincount(blocks[valid], weights=change[valid], minlength=size)
    denominator = weight[resamples].sum(axis=1)
    keep = denominator > 0
    resampled = sums[resamples[keep]].sum(axis=1) / denominator[keep]
    return {"comparison": name, "reference": base, "metric": metric, "delta": change[valid].mean(),
            "q025": np.quantile(resampled, 0.025), "q975": np.quantile(resampled, 0.975),
            "blocks": int(np.count_nonzero(weight))}
