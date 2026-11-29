"""Score conditional C+D location forecasts on the frozen 6306 event keys."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


BUDGETS = {"hit_1": 0.01, "hit_2p5": 0.025}
METRICS = ("mass_nll", *BUDGETS)
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
BOOTSTRAP_SEED = 63061126
BOOTSTRAP_DRAWS = 5000


class Evaluator:
    """Collect small per-event records rather than storing the forecast grids."""

    def __init__(self, data, outdir):
        self.data = data
        self.outdir = Path(outdir)
        self.days = np.asarray(data.days, dtype="datetime64[D]")
        self.splits = np.asarray(data.split)
        self.strict = np.asarray(data.strict, dtype=bool)
        dx, dy, dz = (np.diff(np.asarray(edge, dtype=float)) for edge in data.edges)
        if any((~np.isfinite(width)).any() or (width <= 0).any() for width in (dx, dy, dz)):
            raise ValueError("Expected finite positive voxel widths in XYZ")
        self.xyz_shape = (len(dx), len(dy), len(dz))
        self.volume = (dx[None, None, :] * dy[None, :, None] * dz[:, None, None]).ravel()
        self.total_volume = self.volume.sum()

        source = pd.DataFrame({"day_index": data.event_day, "event_id": data.event_id,
                               "source_row": data.source_row})
        source[["ix", "iy", "iz"]] = data.voxel
        source["date"] = self.days[source.day_index].astype(str)
        source["split"] = self.splits[source.day_index]
        indices = tuple(source[["iz", "iy", "ix"]].to_numpy(int).T)
        source["flat_zyx"] = np.ravel_multi_index(indices, self.xyz_shape[::-1])
        source["voxel_volume_m3"] = self.volume[source.flat_zyx]
        if source.duplicated(["date", "event_id"]).any() or not self.strict[source.day_index].all():
            raise ValueError("Expected unique C+D keys from strict evaluation dates")
        self.source = source
        self.days_to_events = dict(tuple(source.groupby("day_index", sort=False)))
        self.records = []
        self.seen = set()

    def add(self, model, day, field):
        """Score a normalized XYZ probability-mass field at the day's C+D voxels."""
        day = int(day)
        events = self.days_to_events.get(day)
        if events is None:
            return
        if (model, day) in self.seen:
            raise ValueError(f"Repeated forecast for {model} on {self.days[day]}")
        field = np.asarray(field)
        if field.shape != self.xyz_shape:
            raise ValueError(f"Expected XYZ shape {self.xyz_shape}, got {field.shape} for {model}")
        mass = field.transpose(2, 1, 0).ravel()
        total = mass.sum(dtype=float)
        if not np.all(np.isfinite(mass)) or (mass < 0).any() or not np.isclose(total, 1, atol=2e-5, rtol=0):
            raise ValueError(f"Invalid probability mass for {model} on {self.days[day]} (sum {total})")

        density = mass / self.volume
        target = events.flat_zyx.to_numpy()
        if (mass[target] <= 0).any():
            raise ValueError(f"Zero mass at a C+D event for {model} on {self.days[day]}")
        rank = {}
        for index in np.unique(target):
            level = density[index]
            higher = np.sum(self.volume, where=density > level)
            earlier_ties = np.sum(self.volume[:index], where=density[:index] == level)
            rank[index] = higher + earlier_ties

        scores = events.drop(columns="flat_zyx").copy()
        scores["model"] = model
        scores["mass"] = mass[target] / total
        scores["mass_nll"] = -np.log(scores.mass)
        scores["volume_before_m3"] = [rank[index] for index in target]
        for metric, fraction in BUDGETS.items():
            scores[metric] = (scores.volume_before_m3 < fraction * self.total_volume).astype(np.int8)
        self.records.append(scores)
        self.seen.add((model, day))

    def finish(self, reference="fixed_gaussian", *, require_complete=True):
        """Write event, aggregate, and paired block summaries for the scored splits."""
        if not self.records:
            raise ValueError("No C+D forecasts were scored")
        scores = pd.concat(self.records, ignore_index=True)
        canonical = self.source.sort_values(KEYS, ignore_index=True)
        if require_complete:
            for (split, _), group in scores.groupby(["split", "model"], sort=False):
                pd.testing.assert_frame_equal(group.sort_values(KEYS, ignore_index=True)[KEYS],
                                              canonical.loc[canonical.split.eq(split), KEYS].reset_index(drop=True))
            seen_splits = scores.groupby("model").split.agg(frozenset)
            if seen_splits.nunique() != 1:
                raise ValueError("All comparison arms must cover the same splits")
        self.outdir.mkdir(parents=True, exist_ok=True)
        scores.to_csv(self.outdir / "event_scores.csv", index=False)
        strict_days = pd.Series(self.splits[self.strict]).value_counts()
        table = summarize(scores, ["split", "model"])
        table.insert(2, "strict_target_days", table.split.map(strict_days))
        table.to_csv(self.outdir / "summary.csv", index=False)
        phase = scores.loc[scores.split.eq("evaluation")].copy()
        if len(phase):
            horizon = self.days[self.strict & (self.splits == "evaluation")]
            offset = (pd.to_datetime(phase.date).to_numpy(dtype="datetime64[D]") - horizon[0]).astype(int)
            duration = (horizon[-1] - horizon[0]).astype(int) + 1
            phase["calendar_third"] = np.asarray(["early", "middle", "late"])[offset * 3 // duration]
            summarize(phase, ["calendar_third", "model"]).to_csv(self.outdir / "chronological_thirds.csv", index=False)
        paired_blocks(scores, reference).to_csv(self.outdir / "paired_14d.csv", index=False)
        return table


def summarize(scores, by):
    return scores.groupby(by, sort=False).agg(events=("event_id", "size"), positive_days=("date", "nunique"),
                                               mass_nll=("mass_nll", "mean"), hit_1=("hit_1", "sum"),
                                               hit_2p5=("hit_2p5", "sum")).reset_index()


def paired_blocks(scores, reference):
    """Pair event keys first, then bootstrap fixed 14-calendar-day blocks."""
    rows = []
    for split, split_scores in scores.groupby("split", sort=False):
        arms = {name: frame.set_index(KEYS).sort_index()[list(METRICS)]
                for name, frame in split_scores.groupby("model", sort=False)}
        priority = [reference, *(name for name in arms if name != reference)] if reference in arms else list(arms)
        for base, name in combinations(priority, 2):
            matched = arms[base].join(arms[name], how="inner", lsuffix="_base", rsuffix="_model", validate="one_to_one")
            if len(matched) != len(arms[base]) or len(matched) != len(arms[name]):
                raise ValueError(f"Event keys disagree for {base} vs {name} in {split}")
            dates = pd.to_datetime(matched.index.get_level_values("date"))
            block_id = (dates - dates.min()).days // 14
            for metric in METRICS:
                change = matched[metric + "_model"] - matched[metric + "_base"]
                blocks = change.groupby(block_id).agg(["sum", "size"]).to_numpy()
                select = np.random.default_rng(BOOTSTRAP_SEED).integers(len(blocks), size=(BOOTSTRAP_DRAWS, len(blocks)))
                total, count = blocks[select].sum(axis=1).T
                low, high = np.quantile(total / count, [0.025, 0.975])
                rows.append({"split": split, "model": name, "reference": base, "metric": metric,
                             "delta": change.mean(), "q025": low, "q975": high, "blocks": len(blocks)})
    return pd.DataFrame(rows, columns=["split", "model", "reference", "metric", "delta", "q025", "q975", "blocks"])
