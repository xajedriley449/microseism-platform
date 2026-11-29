"""Compare mixtures and nested physical-volume regions on archived cohorts."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ADAPTIVE = PROJECT.parent / "chazhi_st_adaptive_octree/adaptive_kde"
sys.path[:0] = [str(ADAPTIVE), str(PROJECT / "replacement_check")]
import run as frozen_run
from check_6306 import validate_inputs as report_assisted_inputs


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
BUDGETS = (("1", 0.01), ("2p5", 0.025))
KEYS = ["date", "event_id", "source_row", "ix", "iy", "iz"]
XYZ = ["ix", "iy", "iz"]


@dataclass(frozen=True)
class Grid:
    shape: tuple
    dz: np.ndarray
    area: float
    crossing: bool

    @classmethod
    def from_site(cls, site):
        dx, dy, dz = map(np.diff, site.edges)
        for widths in (dx, dy):
            np.testing.assert_allclose(widths, widths[0], rtol=0, atol=1e-11)
        return cls((len(dz), len(dy), len(dx)), dz, dx[0] * dy[0], site.name == "6306")

    @property
    def size(self):
        return math.prod(self.shape)

    @property
    def plane_size(self):
        return self.shape[1] * self.shape[2]

    @property
    def total(self):
        return self.plane_size * self.area * self.dz.sum()

    @property
    def uniform(self):
        return np.allclose(self.dz, self.dz[0], rtol=0, atol=1e-11)

    def density_rank(self, field):
        zyx = field.transpose(2, 1, 0)
        if not self.uniform:
            zyx = zyx.astype(np.float64) / self.dz[:, None, None]
        density = zyx.ravel()
        if self.uniform:
            cut = math.ceil if self.crossing else math.floor
            size = cut(BUDGETS[-1][1] * self.size)
        else:
            thickest = self.dz.max()
            thin_cells = np.count_nonzero(~np.isclose(self.dz, thickest, rtol=0, atol=1e-11)) * self.plane_size
            size = min(self.size, thin_cells + math.ceil(BUDGETS[-1][1] * self.total / (self.area * thickest)) + 2)
        threshold_pos = self.size - size
        threshold = np.partition(density, threshold_pos)[threshold_pos]
        above = np.flatnonzero(density > threshold)
        tied = np.flatnonzero(density == threshold)[:size - len(above)]
        ids = np.concatenate((above, tied))
        return ids[np.lexsort((ids, -density[ids]))]

    def region(self, ids, fraction):
        if self.uniform:
            cut = math.ceil if self.crossing else math.floor
            count = cut(fraction * self.size)
            return ids[:count], count / self.size
        prefix = np.r_[0.0, np.cumsum(self.area * self.dz[ids // self.plane_size])]
        if self.crossing:
            count = np.searchsorted(prefix, fraction * self.total, side="left")
        else:
            count = np.searchsorted(prefix, fraction * self.total, side="right") - 1
        if count > len(ids):
            raise ValueError("Ranked voxels do not reach the physical volume budget")
        return ids[:count], prefix[count] / self.total

    def volume(self, ids):
        return self.area * self.dz[ids // self.plane_size].sum()


def make_base_rows(site, keys_by_id, indices):
    ids = [str(site.event_ids[i]) for i in indices]
    rows = pd.DataFrame([keys_by_id[key] for key in ids])[KEYS]
    rows[KEYS[2:]] = rows[KEYS[2:]].astype(int)
    np.testing.assert_array_equal(rows[XYZ], site.voxels[indices])
    return rows


def expanded_events(site):
    days, targets = report_assisted_inputs()
    index = {str(key): i for i, key in enumerate(site.event_ids)}
    event_days = {day.isoformat(): i for i, day in enumerate(site.dates)}
    events = {event_days[day]: group.event_id.map(index).to_numpy(dtype=int) for day, group in targets.groupby("date")}
    return list(days.index), events


def load_archive(name):
    if name == "6306":
        path = PROJECT / "replacement_check/6306_events.csv"
    else:
        path = PROJECT / "results/events.csv"
    rows = pd.read_csv(path, dtype={"site": str, "event_id": str})
    if "site" in rows:
        rows = rows.loc[rows.site.eq(name)]
    return path, rows.loc[rows.space.isin(("v4_marked", "local_marked"))]


def check_archive(records, expected):
    for weight, arm in ((0, "v4_marked"), (1, "local_marked")):
        observed = records.loc[records.local_weight.eq(weight)]
        archived = expected.loc[expected.space.eq(arm)]
        aligned = observed.merge(archived, on=KEYS, suffixes=("_new", "_old"), validate="one_to_one")
        if not len(observed) == len(archived) == len(aligned):
            raise ValueError(f"Target archive mismatch for {arm}")
        for metric in ("mass_nll", "density_nll"):
            np.testing.assert_allclose(aligned[f"{metric}_new"], aligned[f"{metric}_old"], rtol=0, atol=1e-8)
        for label, _ in BUDGETS:
            field = f"hit_{label}"
            np.testing.assert_array_equal(aligned[f"{field}_new"], aligned[f"{field}_old"])
            metric = f"realized_{label}"
            if f"{metric}_old" in aligned:
                np.testing.assert_allclose(aligned[f"{metric}_new"], aligned[f"{metric}_old"], rtol=0, atol=1e-12)


def replay(site, frozen, keys_by_id, event_days, weights, alpha, split):
    grid = Grid.from_site(site)
    widths = frozen_run.bandwidths(frozen)
    results = []
    region_rows = []
    geometry = []
    for progress, (day, indices) in enumerate(event_days.items(), 1):
        keys = make_base_rows(site, keys_by_id, indices)
        cells = site.voxels[indices]
        targets = np.ravel_multi_index(cells[:, ::-1].T, grid.shape)
        volume = grid.dz[cells[:, 2]] * grid.area
        fields, xyz, history_weights = frozen_run.history(frozen, day)
        fixed = fields["raw_dynamic"]
        factors = frozen_run.scales_from_history(xyz, history_weights, widths, alpha)
        local = frozen_run.rescale_frozen(fixed, site, widths, factors)
        fixed_mass, local_mass = fixed.at_cells(cells), local.at_cells(cells)
        fixed_field, local_field = fixed.density_field(), local.density_field()
        for field, target_mass in ((fixed_field, fixed_mass), (local_field, local_mass)):
            np.testing.assert_allclose(field.sum(dtype=np.float64), 1, rtol=0, atol=2e-7)
            np.testing.assert_allclose(field[tuple(cells.T)], target_mass, rtol=2e-5, atol=1e-14)

        endpoint_regions = {}
        for weight in weights:
            if weight in (0, 1):
                field = (fixed_field, local_field)[int(weight)]
            else:
                field = fixed_field.astype(np.float64) * (1 - weight) + local_field.astype(np.float64) * weight
            ranking = grid.density_rank(field)
            mass_nll = -np.log((1 - weight) * fixed_mass + weight * local_mass)
            rows = keys.assign(local_weight=weight, mass_nll=mass_nll, density_nll=mass_nll + np.log(volume))
            regions = {}
            for label, fraction in BUDGETS:
                region, occupied = grid.region(ranking, fraction)
                regions[label] = region, occupied
                rows[f"hit_{label}"] = np.isin(targets, region).astype(int)
                rows[f"realized_{label}"] = occupied
            if weight in (0, 1):
                endpoint_regions[weight] = regions
            results.append(rows)

        core, core_volume = endpoint_regions[0]["1"]
        local_outer, _ = endpoint_regions[1]["2p5"]
        free = local_outer[~np.isin(local_outer, core)]
        nested_ids, outer_volume = grid.region(np.r_[core, free], BUDGETS[-1][1])
        if len(nested_ids) < len(core) or not np.array_equal(nested_ids[:len(core)], core):
            raise ValueError("Core is missing from the outer region")
        region_rows.append(keys.assign(hit_1=np.isin(targets, core).astype(int), realized_1=core_volume,
                                       hit_2p5=np.isin(targets, nested_ids).astype(int), realized_2p5=outer_volume))
        local_core, _ = endpoint_regions[1]["1"]
        geometry.append({"date": keys.date.iat[0], "domain_m3": grid.total,
                         "fixed_core_m3": grid.volume(core), "local_outer_m3": grid.volume(local_outer),
                         "nested_outer_m3": grid.volume(nested_ids),
                         "core_shared_with_local_core_m3": grid.volume(core[np.isin(core, local_core)]),
                         "core_beyond_local_outer_m3": grid.volume(core[~np.isin(core, local_outer)]),
                         "local_outer_removed_m3": grid.volume(local_outer[~np.isin(local_outer, nested_ids)])})
        if progress % 10 == 0 or progress == len(event_days):
            print(f"{site.name} {split}: {progress}/{len(event_days)} positive days", flush=True)
    return pd.concat(results, ignore_index=True), pd.concat(region_rows, ignore_index=True), pd.DataFrame(geometry)


def lock_selection(validation, output):
    scores = validation.groupby("local_weight", as_index=False).agg(events=("event_id", "size"),
                density_nll=("density_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"))
    minimum = scores.loc[scores.local_weight.eq(1), "hit_2p5"].item()
    density = scores.sort_values(["density_nll", "local_weight"], ascending=[True, False]).iloc[0]
    regions = scores.loc[scores.hit_2p5.ge(minimum)].sort_values(
        ["hit_1", "hit_2p5", "density_nll", "local_weight"], ascending=[False, False, True, False]).iloc[0]
    selection = {"validation_density": float(density.local_weight), "validation_budget": float(regions.local_weight)}
    scores.to_csv(output / "validation_candidates.csv", index=False)
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    return selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=frozen_run.SITES, required=True)
    name = parser.parse_args().site
    output = HERE / name
    output.mkdir(exist_ok=True)
    selection_path = ADAPTIVE / "results/selection.json"
    lock = json.loads(selection_path.read_text(encoding="utf-8"))
    if lock["files"] != frozen_run.source_fingerprints():
        raise ValueError("Existing KDE inputs do not match the frozen protocol")
    site, frozen, keys_by_id = frozen_run.get_site(name)
    alpha = lock["selected"][name]["local"]
    validation_days, validation_events = frozen_run.cohort(site, "validation")
    validation, nested_val, _ = replay(site, frozen, keys_by_id, validation_events, WEIGHTS, alpha, "validation")
    selection = lock_selection(validation, output)
    validation.to_csv(output / "validation_events.csv", index=False)
    nested_val.to_csv(output / "validation_nested.csv", index=False)
    print(f"{name} locked {selection}", flush=True)

    strict_days, strict_events = frozen_run.cohort(site, "evaluation")
    eval_days, eval_events = (expanded_events(site) if name == "6306" else (strict_days, strict_events))
    weights = sorted({0.0, 0.5, 1.0, *selection.values()})
    result, nested_eval, geometry = replay(site, frozen, keys_by_id, eval_events, weights, alpha, "evaluation")
    archive_path, expected = load_archive(name)
    check_archive(result, expected)
    for table in (nested_eval, result):
        table["in_strict"] = table.date.isin(strict_days).astype(int)
    result.to_csv(output / "evaluation_events.csv", index=False)
    nested_eval.to_csv(output / "evaluation_nested.csv", index=False)
    geometry.assign(in_strict=geometry.date.isin(strict_days).astype(int)).to_csv(output / "nested_geometry.csv", index=False)
    audit = {"site": name, "shape_xyz": [len(axis) - 1 for axis in site.edges], "validation_days": len(validation_days),
             "evaluation_days": len(eval_days), "strict_days": len(strict_days), "local_alpha": alpha,
             "validated_archive": str(archive_path.relative_to(PROJECT)), "archive_sha256": frozen_run.sha(archive_path),
             "protocol_sha256": frozen_run.sha(HERE / "方案.md"), "source_alpha_lock_sha256": frozen_run.sha(selection_path),
             "mixture_selection_sha256": frozen_run.sha(output / "selection.json")}
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(f"{name} endpoints match prior evaluations; saved {len(result)} rows", flush=True)


if __name__ == "__main__":
    main()
