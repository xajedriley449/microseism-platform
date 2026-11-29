"""Align the three locked 1208 spatial heads and restore missing true-volume hits on CPU."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT.parent
OUT = ROOT / "results/release_statistical_reference_v5"
ROUTE3 = PROJECTS / "chazhi_st_event_process"
ATTRIBUTION = ROUTE3 / "results/v4_energy_attribution"
STORED = ATTRIBUTION / "1208"
RELEASE = PROJECTS / "chazhi_st_release_benchmark/cohorts"
V4 = ROOT / "results/statistical_forecast_v4"
CATALOG = PROJECTS / "chazhi_1208_new6/data/source/events_local.csv"
sys.path[:0] = [str(ROUTE3), str(ATTRIBUTION)]

from catalog import load_site
from frozen_v3 import load_packet
from run_attribution import tight_volume

SITE = "1208"
COHORTS = {"validation": (31, 56), "evaluation": (120, 105)}
BUDGETS = {0.01: "1", 0.025: "2p5"}
V4_METHODS = {"matched_kde": "ab_matched", "recent_shift": "face_locked"}
METHODS = ("ab_matched", "all_unweighted", "face_locked")
COLUMNS = ("site", "split", "date", "event_id", "source_row", "ix", "iy", "iz",
           "energy_j", "energy_band", "explicit_blast", "x_m", "y_m", "z_m", "voxel_volume_m3",
           "space_method", "mass_nll", "mass", "density_nll", "hit_1", "realized_1", "hit_2p5", "realized_2p5",
           "event_type_hint")
SOURCE_PATHS = (
    Path(__file__).resolve(), OUT / "锁定方案.md", RELEASE / "days.csv", RELEASE / "events.csv",
    RELEASE / "manifest.json", CATALOG, ROUTE3 / "catalog.py", ROUTE3 / "spatial.py",
    ROUTE3 / "results/v3_marked_process/activity.py", ROUTE3 / "results/v3_marked_process/kernels.py",
    V4 / "spatial_1208_events.csv", V4 / "spatial_1208_days.csv", V4 / "spatial_1208_audit.json",
    V4 / "joint_selection.json", STORED / "event_scores.csv", STORED / "model_state.json",
    STORED / "run_audit.json",
    *(ATTRIBUTION / name for name in (
        "run_attribution.py", "frozen_v3.py", "benchmark.py", "cohorts.py", "predict_frozen.py")),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def snapshots(paths):
    return {p.relative_to(PROJECTS).as_posix(): digest(p) for p in paths}


def close(got, want, message, *, atol=1e-10, rtol=0):
    if not math.isclose(got, want, abs_tol=atol, rel_tol=rtol):
        raise ValueError(f"{message}: {got!r} differs from {want!r}.")


def voxel(row):
    return tuple(int(row[f"i{k}"]) for k in "xyz")


def key(row):
    return row["split"], row["date"], int(row["source_row"]), row["event_id"]


def validate_archives(site):
    manifest = read_json(RELEASE / "manifest.json")
    for file in ("days.csv", "events.csv"):
        if digest(RELEASE / file) != manifest["output_sha256"][file]:
            raise ValueError(f"Release cohort file changed: {file}.")
    for name, checksum in site.source_hashes.items():
        if checksum != manifest["source_sha256"][name]:
            raise ValueError(f"Frozen site load does not match the release source: {name}.")
    v4_audit = read_json(V4 / "spatial_1208_audit.json")
    for name, checksum in v4_audit["output_sha256"].items():
        if digest(V4 / name) != checksum:
            raise ValueError(f"Frozen v4 matched/shifted spatial output changed: {name}.")
    locked = read_json(V4 / "joint_selection.json")[SITE]["dynamic_space"]
    if locked != "recent_shift":
        raise ValueError(f"Expected the archived 1208 face-locked arm recent_shift, got {locked}.")
    archive_audit = read_json(STORED / "run_audit.json")
    if digest(STORED / "model_state.json") != archive_audit["model_state_sha256"]:
        raise ValueError("The frozen all-activity packet changed.")
    for name, checksum in archive_audit["run_code_sha256"].items():
        if digest(ATTRIBUTION / name) != checksum:
            raise ValueError(f"Frozen v4 implementation changed: {name}.")
    if (archive_audit["budgets"]["boundary"] != "floor cell count" or
            archive_audit["budgets"]["tie_order"] != "native ZYX flat order" or
            v4_audit["budget_rule"] != "whole 125 m³ cells, floor by count, descending log mass then flat ZYX index"):
        raise ValueError("The source true-volume ranking or tie conventions changed.")


def load_cohort(site):
    days = {}
    for row in read_csv(RELEASE / "days.csv"):
        if row["site"] != SITE or row["split"] not in COHORTS or row["event_process_strict"] != "1":
            continue
        n = int(row["target_cd_count"])
        if n != int(row["catalog_cd_records"]) or n != int(row["sos_cd_count"]) or row["target_ok"] != "1":
            raise ValueError(f"Frozen target count is inconsistent for {row['date']}.")
        day = row["split"], row["date"]
        if day in days:
            raise ValueError(f"Duplicate release date {day}.")
        days[day] = n
    v4 = {(r["split"], r["date"]): int(r["n_cd"]) for r in read_csv(V4 / "spatial_1208_days.csv")}
    catalog_n_cd = np.bincount(site.times[site.energy_j >= 10_000].astype(np.intp), minlength=len(site.dates))
    recovered = {(site.split[i], d.isoformat()): int(catalog_n_cd[i])
                 for i, d in enumerate(site.dates) if site.strict[i] and site.split[i] in COHORTS}
    if days != v4 or days != recovered:
        raise ValueError("Released strict days, v4 spatial days and the reconstructed site disagree.")
    for split, want in COHORTS.items():
        counts = [n for (part, _), n in days.items() if part == split]
        if (len(counts), sum(counts)) != want:
            raise ValueError(f"Release denominators changed for {split}.")
    source = {r["event_id"]: r for r in read_csv(CATALOG)}
    recovered_events = {str(e): i for i, e in enumerate(site.event_ids)}
    target = {}
    specs = {}
    for row in read_csv(RELEASE / "events.csv"):
        if row["site"] != SITE or row["is_cd"] != "1" or (row["split"], row["date"]) not in days:
            continue
        label = row["event_id"]
        raw = source[label]
        i = recovered_events[label]
        xyz = tuple(float(raw[name]) for name in ("local_x_m", "local_y_m", "z_m"))
        canonical = dict(zip("xyz", xyz, strict=True))
        box = tuple(min(len(edge) - 2, int(np.searchsorted(edge, x, side="right")) - 1)
                    for x, edge in zip(xyz, site.edges, strict=True))
        energy = float(raw["energy_j"])
        band = int(raw["energy_band"])
        blast = int(raw["event_type_hint"] == "explicit_blast_or_presplit")
        index = int(site.times[i])
        if not all(e[0] <= x <= e[-1] for e, x in zip(site.edges, xyz, strict=True)):
            raise ValueError(f"Event outside release domain: {label}.")
        if (raw["source_row"] != row["source_row"] or raw["timestamp"] != row["timestamp"] or
                raw["timestamp"][:10] != row["date"] or row["date"] != site.dates[index].isoformat() or
                row["split"] != site.split[index] or energy != float(row["energy_j"]) or energy != site.energy_j[i] or
                energy < 10000 or band != int(row["energy_band"]) or blast != int(row["explicit_blast"]) or
                tuple(site.xyz[i]) != xyz or box != voxel(row) or box != tuple(site.voxels[i])):
            raise ValueError(f"Source row, canonical position, energy, date or voxel differs for {label}.")
        k = key(row)
        if k in target:
            raise ValueError(f"Duplicate release event {k}.")
        volume = math.prod(float(e[j + 1] - e[j]) for e, j in zip(site.edges, box, strict=True))
        target[k] = dict(site=SITE, split=k[0], date=k[1], source_row=k[2], event_id=k[3],
                         ix=box[0], iy=box[1], iz=box[2], energy_j=energy, energy_band=band,
                         explicit_blast=blast, **{f"{axis}_m": value for axis, value in canonical.items()},
                         voxel_volume_m3=volume, event_type_hint=raw["event_type_hint"])
        specs[k] = index, box
    counts = Counter(k[:2] for k in target)
    if any(n != counts[k] for k, n in days.items()):
        raise ValueError("Canonical release event keys do not recover the full daily count denominator.")
    return days, target, specs


def budget_entry(target, suffix, hit, ratio, expected):
    if int(hit) not in (0, 1) or float(ratio) != expected:
        raise ValueError(f"Invalid physical budget ratio or hit: {hit}/{ratio}.")
    target[f"hit_{suffix}"] = int(hit)
    target[f"realized_{suffix}"] = float(ratio)


def load_v4(target, ratios):
    found = {name: {} for name in V4_METHODS.values()}
    for row in read_csv(V4 / "spatial_1208_events.csv"):
        if row["method"] not in V4_METHODS or float(row["budget"]) not in BUDGETS:
            continue
        method = V4_METHODS[row["method"]]
        k = key(row)
        spec = target[k]
        if (voxel(row) != voxel(spec) or int(row["energy_band"]) != spec["energy_band"] or
                float(row["cell_volume_m3"]) != spec["voxel_volume_m3"] or
                any(float(row[f"{axis}_m"]) != spec[f"{axis}_m"] for axis in "xyz")):
            raise ValueError(f"V4 continuous-coordinate event and physical volume mismatch at {k}.")
        density = float(row["density_nll"])
        loss = density - math.log(spec["voxel_volume_m3"])
        if not math.isfinite(loss) or loss <= 0:
            raise ValueError(f"Invalid {method} cell mass at {k}.")
        record = found[method].setdefault(k, dict(**spec, space_method=method, mass_nll=loss,
                                                  mass=math.exp(-loss), density_nll=density))
        close(density, record["density_nll"], f"V4 budget-independent density at {k}")
        budget = float(row["budget"])
        suffix = BUDGETS[budget]
        if f"hit_{suffix}" in record:
            raise ValueError(f"Duplicate v4 budget at {method}/{k}/{budget}.")
        budget_entry(record, suffix, row["hit"], row["realized_budget"], ratios[budget])
    for method, rows in found.items():
        if rows.keys() != target.keys() or any(r.keys() != set(COLUMNS) for r in rows.values()):
            raise ValueError(f"Frozen v4 source {method} does not provide complete paired scores.")
    return found


def load_unweighted(site, target, specs, ratios):
    packet = read_json(STORED / "model_state.json")
    if packet["audit"]["site_source_sha256"] != site.source_hashes:
        raise ValueError("Saved unweighted packet came from different 1208 catalogue sources.")
    frozen = load_packet(site, packet, np.full(len(site.dates), np.nan))
    archives = {}
    group_by_day = defaultdict(list)
    for row in read_csv(STORED / "event_scores.csv"):
        if row["method"] != "unweighted":
            continue
        k = key(row)
        spec = target[k]
        if k in archives or voxel(row) != specs[k][1] or float(row["energy_j"]) != spec["energy_j"]:
            raise ValueError(f"Frozen all-activity source row or voxel mismatch at {k}.")
        if float(row["voxel_volume_m3"]) != spec["voxel_volume_m3"]:
            raise ValueError(f"Frozen all-activity voxel volume mismatch at {k}.")
        loss, mass, density = (float(row[name]) for name in ("mass_nll", "mass", "density_nll"))
        if not math.isfinite(loss) or loss <= 0:
            raise ValueError(f"Invalid unweighted cell-mass NLL at {k}.")
        close(-math.log(mass), loss, f"Stored unweighted mass {k}")
        close(loss + math.log(spec["voxel_volume_m3"]), density, f"Stored unweighted density {k}")
        archives[k] = row, dict(**spec, space_method="all_unweighted", mass_nll=loss, mass=mass, density_nll=density)
        group_by_day[specs[k][0]].append(k)
    audit = dict(recomputed_days=len(group_by_day), archived_rows=len(archives),
                 hits_recovered_by_split=Counter(), archived_hits_verified_by_split=Counter(),
                 max_absolute_sparse_nll_error=0.0, max_absolute_probability_total_error=0.0,
                 source_method="unweighted", all_history_settings=packet["settings"]["all"],
                 prior_sha256_float64_le=packet["audit"]["prior_sha256_float64_le"]["all"],
                 missing_event_keys=[dict(split=k[0], date=k[1], source_row=k[2], event_id=k[3])
                                     for k in sorted(target.keys() - archives.keys())])
    for ordinal, (i, keys) in enumerate(sorted(group_by_day.items()), 1):
        cells = np.asarray([specs[k][1] for k in keys], dtype=np.intp)
        arm = frozen.components(i, "unweighted")
        history = frozen.library.history_indices(i)
        if arm.h_xz is not None or not np.array_equal(arm.base.source_indices[1:], np.arange(history.start, history.stop)):
            raise ValueError(f"The archived all-activity field gained an unexpected weight or support on {keys[0][1]}.")
        times = site.times[arm.base.source_indices[1:]]
        if not np.all((times >= i - 9) & (times < i)):
            raise ValueError("An all-activity history point falls outside the forecast window.")
        if len(times):
            settings = frozen.settings["all"]
            lag = np.exp(-(i - times) / settings.tau)
            weights = np.r_[settings.prior_fraction, (1 - settings.prior_fraction) * lag / lag.sum()]
            np.testing.assert_allclose(arm.base.weight, weights, atol=1e-15, rtol=0)
        probabilities = arm.at_cells(cells)
        field = arm.density_field()
        total_error = abs(float(field.sum(dtype=np.float64)) - 1)
        audit["max_absolute_probability_total_error"] = max(audit["max_absolute_probability_total_error"], total_error)
        if total_error > 3e-7 or field.min() <= 0:
            raise ValueError(f"Frozen all-activity volume field is not a positive unit mass: {keys[0][1]}.")
        np.testing.assert_allclose(field[tuple(cells.T)], probabilities, atol=1e-11, rtol=2e-5)
        hits = tight_volume(field, cells, site.edges, include_crossing=False)
        for j, k in enumerate(keys):
            source, row = archives[k]
            reconstructed = -math.log(float(probabilities[j]))
            close(reconstructed, row["mass_nll"], f"CPU all-activity replay {k}")
            audit["max_absolute_sparse_nll_error"] = max(
                audit["max_absolute_sparse_nll_error"], abs(reconstructed - row["mass_nll"]))
            for budget, suffix in BUDGETS.items():
                hit = int(hits[budget][0][j])
                ratio = float(hits[budget][1])
                old_hit, old_ratio = source[f"hit_{suffix}"], source[f"realized_{suffix}"]
                if bool(old_hit) != bool(old_ratio):
                    raise ValueError(f"Half-populated frozen budget score {k}/{suffix}.")
                if old_hit:
                    if hit != int(old_hit) or ratio != float(old_ratio):
                        raise ValueError(f"CPU unweighted replay does not reproduce the frozen budget hit {k}/{suffix}.")
                    audit["archived_hits_verified_by_split"][k[0]] += 1
                else:
                    audit["hits_recovered_by_split"][k[0]] += 1
                budget_entry(row, suffix, hit, ratio, ratios[budget])
        if ordinal % 15 == 0:
            print(f"1208 CPU full-volume unweighted replay {ordinal}/{len(group_by_day)} event days", flush=True)
    return {k: row for k, (_, row) in archives.items()}, audit


def main():
    site = load_site(SITE)
    all_paths = tuple(set(SOURCE_PATHS) | {PROJECTS / name for name in site.source_hashes})
    hashes = snapshots(all_paths)
    validate_archives(site)
    days, target, specs = load_cohort(site)
    if not all(np.array_equal(np.diff(axis), np.full(len(axis) - 1, 5.0)) for axis in site.edges):
        raise ValueError("1208 grid must retain the frozen equal-volume 5 m XYZ cells.")
    cells = math.prod(len(axis) - 1 for axis in site.edges)
    ratios = {fraction: math.floor(cells * fraction) / cells for fraction in BUDGETS}
    arms = load_v4(target, ratios)
    arms["all_unweighted"], rebuilt = load_unweighted(site, target, specs, ratios)
    if snapshots(all_paths) != hashes:
        raise ValueError("An input's SHA-256 changed during CPU replay.")
    output = OUT / "spatial_1208.csv"
    rows = []
    for k in sorted(target):
        for name in METHODS:
            row = arms[name].get(k)
            if row is not None:
                if row["hit_1"] > row["hit_2p5"]:
                    raise ValueError(f"True volume budget masks must be nested at {name}/{k}.")
                rows.append(row)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {split: {arm: sum(k[0] == split for k in values) for arm, values in arms.items()}
              for split in COHORTS}
    audit = {
        "site": SITE, "engine": "CPU", "source_sha256": hashes, "hashes_rechecked": True,
        "output_sha256": {output.name: digest(output)}, "methods": list(METHODS), "arm_source_names": {
            **{new: old for old, new in V4_METHODS.items()}, "all_unweighted": "unweighted"},
        "split_support": {split: {"days": n, "cd_events": events, "scored_events": counts[split]}
                          for split, (n, events) in COHORTS.items()},
        "event_key": "split/Beijing date/source row/event ID, continuous XYZ reindexed against shared edges",
        "grid_cell_volume_m3": 125, "grid_shape_xyz": [len(edge) - 1 for edge in site.edges],
        "grid_role": "full descriptive 1208 pilot XYZ rectangle", "budget_fractions": list(BUDGETS),
        "realized_budget": {str(k): v for k, v in ratios.items()},
        "budget_rule": "physical density descending, ZYX C-flat index ascending at ties; floor of the 125 m³ cells",
        "ranking_precision": "Frozen v4 uses float64 log mass, route 3 uses float32 mass on equal-volume cells.",
        "face_report_availability_verified": False, "support_checked": len(target), "output_rows": len(rows),
        "all_unweighted_replay": rebuilt,
    }
    (OUT / "spatial_1208_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(rows)} rows ({len(target)} canonical target events).", flush=True)


if __name__ == "__main__":
    main()

