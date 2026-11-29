"""Forward-locked, true-voxel 1208 point-transport diagnostic against Route 3."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np


HERE = Path(__file__).resolve().parent
PROJECTS = HERE.parents[2]
ARCHIVE = PROJECTS / "chazhi_st_event_process"
V4 = ARCHIVE / "results/v4_energy_attribution"
sys.path[:0] = [str(V4), str(ARCHIVE)]

from catalog import load_site
from frozen_v3 import FrozenComponents, energy_weight, load_frozen
from results.v3_marked_process.kernels import Components
from spatial import axis_mass


@dataclass(frozen=True)
class Candidate:
    """A specific change in the center, local geometry, or age weight."""

    name: str
    source: str = "none"
    fraction: float = 0.0
    widths: tuple[float, float, float] = (40.0, 40.0, 5.0)
    tau: float = 2.0


BUDGETS = (0.01, 0.025)
SHORTLIST = 5
SCORING_REPRESENTATION = "mean event NLL, same grid and canonical event coverage"
GRID = (
    Candidate("route3"),
    Candidate("advance_half", "advance", 0.5),
    Candidate("advance_full", "advance", 1.0),
    Candidate("advance_half_plus_xwide", "advance", 0.5, (50, 40, 5)),
    Candidate("recent_x_trend", "xtrend", 0.5),
    Candidate("recent_xyz_trend", "xyztrend", 0.5),
    Candidate("x_narrow_y_nominal", widths=(27, 40, 5)),
    Candidate("x_nominal_y_narrow", widths=(40, 27, 5)),
    Candidate("x_wide_y_narrow", widths=(52, 27, 5)),
    Candidate("xy_narrow", widths=(30, 30, 5)),
    Candidate("xy_wide", widths=(54, 54, 5)),
    Candidate("z_narrow", widths=(40, 40, 3.5)),
    Candidate("z_wide", widths=(40, 40, 7)),
    Candidate("advance_half_z_wide", "advance", 0.5, (40, 40, 7)),
    Candidate("recent_faster", tau=1.0),
    Candidate("recent_slower", tau=3.5),
    Candidate("advance_half_slower", "advance", 0.5, (40, 40, 5), 3.5),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_zyx(field, cells):
    """Exact dense budget membership using the original ZYX tie order."""
    flat = np.ascontiguousarray(field.transpose(2, 1, 0)).reshape(-1)
    indices = np.ravel_multi_index(cells[:, ::-1].T, field.shape[::-1])
    ranks = []
    for index in indices:
        larger = int(np.count_nonzero(flat > flat[index]))
        tied_before = int(np.count_nonzero(flat[:index] == flat[index]))
        ranks.append(larger + tied_before + 1)
    return np.array(ranks), [[int(rank <= math.floor(len(flat) * budget)) for budget in BUDGETS] for rank in ranks]


class Study:
    def __init__(self):
        self.site = load_site("1208")
        self.frozen = load_frozen(self.site)
        self.packet = V4 / "1208/model_state.json"
        self.route_scores = V4 / "1208/event_scores.csv"
        self.date_index = {date.isoformat(): i for i, date in enumerate(self.site.dates)}
        saved = json.loads((V4.parent / "v3_marked_process/1208/run_audit.json").read_text(encoding="utf-8"))
        self.chainage = np.array([float(row["chainage_m"]) if row["state"] == "used" else np.nan
                                  for row in saved["face"]["dates"]], dtype=float)
        assert all(np.allclose(np.diff(edges), 5) for edges in self.site.edges)
        assert asdict(self.frozen.settings["all"]) == {"sigma_xy": 40, "sigma_z": 5, "tau": 2, "prior_fraction": 0.05}
        self.cache = {}
        self.archived_mass_error = 0.0
        self.max_dense_focal_error = 0.0
        self.max_normalization_error = 0.0
        self.total_cells = math.prod(len(edge) - 1 for edge in self.site.edges)

    def locked_sources(self):
        return {"code_sha256": sha(Path(__file__)), "model_packet_sha256": sha(self.packet),
                "archive_score_sha256": sha(self.route_scores), "catalog": self.site.source_hashes,
                "original_frozen_settings": json.loads(json.dumps(self.frozen.input_audit))}

    def archived(self, split):
        rows = defaultdict(list)
        seen = set()
        expected = {"validation": 56, "evaluation": 105}[split]
        for row in read_csv(self.route_scores):
            if row["split"] != split or row["method"] != "raw_dynamic":
                continue
            key = (row["date"], row["event_id"])
            if key in seen:
                raise ValueError(f"Duplicate archive key {key}")
            seen.add(key)
            rows[row["date"]].append(row)
        assert len(seen) == expected
        return dict(sorted(rows.items()))

    def physical_centers(self, day, ids, candidate):
        point = self.site.xyz[ids].copy()
        if not len(ids) or candidate.source == "none":
            return point
        age = day - self.site.times[ids]
        assert (age > 0).all() and (age <= 9).all()
        if candidate.source == "advance":
            # All chainage snapshots have already been shifted back by two days.
            diff = self.chainage[day] - self.chainage[self.site.times[ids].astype(int)]
            move = np.where(np.isfinite(diff), np.clip(diff, 0, 40), 0)
            point[:, 0] += candidate.fraction * move
        else:
            # Damp the cloud's three-dimensional trend, fitted on strictly pre-issue events.
            weights = np.exp(-age / 4.0) * energy_weight(self.site.energy_j[ids])
            time_center = np.average(age, weights=weights)
            coord_center = np.average(point, axis=0, weights=weights)
            centered_time = age - time_center
            velocity = -np.sum((weights * centered_time)[:, None] * (point - coord_center), axis=0) / (
                np.dot(weights, centered_time ** 2) + 2 * weights.sum()
            )
            velocity = np.clip(velocity, [-8, -4, -1.25], [8, 4, 1.25])
            if candidate.source == "xtrend":
                velocity[1:] = 0
            point += candidate.fraction * age[:, None] * velocity
        for axis, edge in enumerate(self.site.edges):
            point[:, axis] = np.clip(point[:, axis], edge[0], edge[-1])
        return point

    def distribution(self, day, candidate):
        history = self.frozen.library.history_indices(day)
        ids = np.arange(history.start, history.stop)
        prior = self.frozen.library.prior["all"]
        if not len(ids):
            base = Components(*(axis[None, :] for axis in prior), np.ones(1), candidate.tau, np.array([-1]))
        else:
            key = (day, candidate.source, candidate.fraction, candidate.widths)
            if key not in self.cache:
                point = self.physical_centers(day, ids, candidate)
                self.cache[key] = tuple(np.vstack((background, axis_mass(edges, point[:, axis], width)))
                                        for axis, (edges, width, background) in enumerate(
                                            zip(self.site.edges, candidate.widths, prior, strict=True)))
            weights = np.exp(-(day - self.site.times[ids]) / candidate.tau) * energy_weight(self.site.energy_j[ids])
            weights = np.r_[0.05, 0.95 * weights / weights.sum()]
            base = Components(*self.cache[key], weights, candidate.tau, np.r_[-1, ids])
        conditional = self.frozen.mark_grid(day)
        norm = base.integrate_xz(conditional)
        assert 0 < norm < 1
        return FrozenComponents(base, conditional, norm)

    def infer(self, split, candidates, dense):
        out = []
        for number, (date, records) in enumerate(self.archived(split).items(), start=1):
            day = self.date_index[date]
            indices = np.flatnonzero((self.site.times >= day) & (self.site.times < day + 1)
                                     & (self.site.energy_j >= 10000))
            canonical = {str(self.site.event_ids[i]): tuple(self.site.voxels[i]) for i in indices}
            assert set(canonical) == {r["event_id"] for r in records}
            assert self.site.split[day] == split
            cells = np.array([[int(r[f"i{axis}"]) for axis in "xyz"] for r in records])
            assert all(tuple(cell) == canonical[r["event_id"]] for r, cell in zip(records, cells, strict=True))
            truth = np.array([float(row["mass_nll"]) for row in records])
            for candidate in candidates:
                distribution = self.distribution(day, candidate)
                event_mass = distribution.at_cells(cells)
                assert np.isfinite(event_mass).all() and (event_mass > 0).all()
                score = -np.log(event_mass)
                if candidate.name == "route3":
                    self.archived_mass_error = max(self.archived_mass_error, float(np.max(abs(score - truth))))
                if dense:
                    field = distribution.density_field()
                    field_mass = field[tuple(cells.T)]
                    self.max_normalization_error = max(self.max_normalization_error,
                                                       abs(float(field.sum(dtype=np.float64)) - 1.0))
                    self.max_dense_focal_error = max(self.max_dense_focal_error, float(np.max(abs(field_mass - event_mass))))
                    ranks, hits = rank_zyx(field, cells)
                else:
                    ranks, hits = [None] * len(cells), [(None, None)] * len(cells)
                for original, nll, rank, (hit1, hit25) in zip(records, score, ranks, hits, strict=True):
                    if candidate.name == "route3" and dense and split == "evaluation":
                        assert hit1 == int(original["hit_1"]) and hit25 == int(original["hit_2p5"])
                    out.append({"site": "1208", "cohort": "common", "split": split, "method": candidate.name,
                                "date": date, **{key: original[key] for key in ("event_id", "source_row", "ix", "iy", "iz", "voxel_volume_m3")},
                                "mass_nll": float(nll), "rank": rank, "hit_1": hit1, "hit_2p5": hit25})
            self.cache.clear()
            if dense and number % 10 == 0:
                print(f"{split} exact grids: {number} dates", flush=True)
        assert self.archived_mass_error < 2e-6, self.archived_mass_error
        assert self.max_normalization_error < 1e-6, self.max_normalization_error
        assert self.max_dense_focal_error < 1e-9, self.max_dense_focal_error
        return out


def summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(row)
    return sorted(({"method": method, "events": len(records),
                    "mass_nll": float(np.mean([r["mass_nll"] for r in records])),
                    "hit_1": sum(r["hit_1"] for r in records) if records[0]["hit_1"] is not None else None,
                    "hit_2p5": sum(r["hit_2p5"] for r in records) if records[0]["hit_2p5"] is not None else None}
                   for method, records in grouped.items()), key=lambda r: r["mass_nll"])


def paired(rows, name):
    anchor = [row for row in rows if row["method"] == "route3"]
    lookup = {(row["date"], row["event_id"]): row for row in rows if row["method"] == name}
    assert len(anchor) == len(lookup)
    dates = np.array([row["date"] for row in anchor], dtype="datetime64[D]")
    result = []
    for metric in ("mass_nll", "hit_1", "hit_2p5"):
        delta = np.array([lookup[(row["date"], row["event_id"])][metric] - row[metric] for row in anchor])
        record = {"method": name, "reference": "route3", "metric": metric, "events": len(delta),
                  "delta": float(delta.mean())}
        for label, blocks in (("14d", dates.astype(int) // 14), ("month", dates.astype("datetime64[M]"))):
            _, inverse = np.unique(blocks, return_inverse=True)
            counts = np.bincount(inverse)
            sums = np.bincount(inverse, weights=delta)
            random_blocks = np.random.default_rng(1186306).integers(len(sums), size=(5000, len(sums)))
            record[f"lower_{label}"], record[f"upper_{label}"] = np.quantile(
                sums[random_blocks].sum(1) / counts[random_blocks].sum(1), [0.025, 0.975])
        result.append(record)
    return result


def main():
    parser = ArgumentParser()
    parser.add_argument("stage", choices=("select", "evaluate"))
    options = parser.parse_args()
    study = Study()
    lock_path = HERE / "validation_lock.json"
    if options.stage == "select":
        analytic = summary(study.infer("validation", GRID, False))
        names = {row["method"] for row in analytic[:SHORTLIST]} | {"route3"}
        shortlist = [candidate for candidate in GRID if candidate.name in names]
        exact = summary(study.infer("validation", shortlist, True))
        baseline = next(row for row in exact if row["method"] == "route3")
        # Equal 1% count is acceptable; both methods use exactly the same physical budget.
        winner = next(row for row in exact if row["hit_1"] >= baseline["hit_1"])["method"]
        write_csv(HERE / "validation_analytic_grid.csv", analytic)
        write_csv(HERE / "validation_exact_shortlist.csv", exact)
        write_json(lock_path, {"candidate_grid": [asdict(c) for c in GRID], "winner": winner,
                               "shortlist": sorted(names), "stage": "validation then immutable evaluation",
                               "target": "min mean NLL without reduction in validation 1% hit count from incumbent",
                               "validation_sha256": {name: sha(HERE / name) for name in (
                                   "validation_analytic_grid.csv", "validation_exact_shortlist.csv")},
                               "sources": study.locked_sources()})
        print("LOCK", winner, baseline, "best exact", exact[0])
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["sources"] != study.locked_sources() or any(
                sha(HERE / name) != digest for name, digest in lock["validation_sha256"].items()):
            raise ValueError("Validation artifacts changed after lock")
        selected = [candidate for candidate in GRID if candidate.name in {"route3", lock["winner"]}]
        rows = study.infer("evaluation", selected, True)
        write_csv(HERE / "evaluation_events.csv", rows)
        result = summary(rows)
        write_csv(HERE / "evaluation_summary.csv", result)
        write_csv(HERE / "evaluation_pairs.csv", paired(rows, lock["winner"]))
        write_json(HERE / "audit.json", {"validation_lock_sha256": sha(lock_path), "events_per_arm": 105,
                                         "forecast_rank_order": "descending mass then ascending ZYX index",
                                         "archive_nll_max_error": study.archived_mass_error,
                                         "dense_focal_max_abs_error": study.max_dense_focal_error,
                                         "grid_sum_max_abs_error": study.max_normalization_error,
                                         "sha256_evaluation_events": sha(HERE / "evaluation_events.csv")})
        print("EVALUATION", result)


if __name__ == "__main__":
    main()
