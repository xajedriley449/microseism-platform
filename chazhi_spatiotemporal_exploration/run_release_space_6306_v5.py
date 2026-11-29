"""Align 6306 release spatial baselines and restore frozen small-budget scores."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.dont_write_bytecode = True
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np


ROOT = Path(__file__).resolve().parent
PROJECTS = ROOT.parent
OUT = ROOT / "results/release_statistical_reference_v5"
RELEASE = PROJECTS / "chazhi_st_release_benchmark"
ROUTE3 = PROJECTS / "chazhi_st_event_process"
ATTR = ROUTE3 / "results/v4_energy_attribution"
EAST = ATTR / "6306"
V4 = ROOT / "results/statistical_forecast_v4"
COHORT = RELEASE / "cohorts"
ASSISTED = RELEASE / "report_assisted_6306"
SITE = "6306"
ARMS = {"matched_kde": "ab_matched", "mix_fs": "face_locked"}
BUDGETS = {0.01: "1", 0.025: "2p5"}
KEY = ("split", "date", "event_id", "source_row")
XYZ = ("x_m", "y_m", "z_m")
CELL = ("ix", "iy", "iz")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def metadata(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def key(row):
    return tuple(row[field] for field in KEY)


def site_rows(path):
    return [row for row in read(path) if row["site"] == SITE]


def unique(rows, key_for):
    keyed = {key_for(row): row for row in rows}
    assert len(keyed) == len(rows), "Duplicate input key"
    return keyed


def select_cohort():
    shared_days = unique(site_rows(COHORT / "days.csv"), lambda r: (r["split"], r["date"]))
    strict = {k for k, row in shared_days.items() if row["event_process_strict"] == "1"}
    strict_totals = {
        split: (len(days), sum(int(shared_days[k]["target_cd_count"]) for k in days))
        for split in ("train", "validation", "evaluation")
        if (days := sorted(k for k in strict if k[0] == split))
    }
    assert strict_totals == {"train": (433, 415), "validation": (119, 33), "evaluation": (254, 137)}

    assistance = unique(site_rows(ASSISTED / "evaluation_days.csv"), lambda r: ("evaluation", r["date"]))
    assert set(assistance) == {k for k in shared_days if k[0] == "evaluation"} and len(assistance) == 383
    assisted = {k for k, r in assistance.items() if r["eligible_for_coverage_sensitivity"] == "1"}
    unknown = [k[1] for k,r in assistance.items() if r["issued_by_prior_history"] == "1" and k not in assisted]
    assert unknown == ["2023-02-10"]
    assert len(assisted) == 313 and sum(int(assistance[k]["observed_cd"]) for k in assisted) == 139
    assert {k for k in strict if k[0] == "evaluation"} <= assisted
    assert all(r["old_strict"] == shared_days[k]["event_process_strict"] for k,r in assistance.items())
    dates = {k for k in strict if k[0] == "validation"} | assisted

    events = unique([row for row in site_rows(COHORT / "events.csv")
                     if row["is_cd"] == "1" and (row["split"], row["date"]) in dates], key)
    date_counts = Counter(k[:2] for k in events)
    assert all(date_counts[k] == int(shared_days[k]["catalog_cd_records"]) for k in dates)
    assert all(date_counts[k] == int(shared_days[k]["target_cd_count"]) for k in strict if k in dates)
    assert all(date_counts[k] == int(assistance[k]["observed_cd"]) for k in assisted)
    assert {split: sum(k[0] == split for k in events) for split in ("validation", "evaluation")} == {
        "validation": 33, "evaluation": 139,
    }
    coverage = {
        "strict_days_events_by_split": strict_totals, "assisted_evaluation_days_events": (313,139),
        "assisted_additional_event_dates": sorted(k[1] for k in assisted - strict if date_counts[k]),
        "issued_assisted_dates_missing_target": unknown, "union_scored_dates": len(dates),
        "union_event_records": len(events),
    }
    return events, coverage


def common_event_fields(events, site):
    raw_path = PROJECTS / "chazhi_6306_new6/data/source/events_local.csv"
    raw_events = unique(read(raw_path), lambda r: r["event_id"])
    canonical_path = PROJECTS / "chazhi_6306_new6/results/new6_spatial_aligned_final_v1/canonical_event_keys.csv"
    canonical = unique(read(canonical_path), key)
    site_ids = {str(event_id): i for i,event_id in enumerate(site.event_ids)}
    assert len(site_ids) == len(site.event_ids)
    fields = {}
    for k,row in events.items():
        raw = raw_events[row["event_id"]]
        ix = site_ids[row["event_id"]]
        day = int(site.times[ix])
        assert row["split"] == str(site.split[day]) and row["date"] == str(site.dates[day])
        assert raw["timestamp"] == row["timestamp"] and raw["source_row"] == row["source_row"]
        energy = float(raw["energy_j"])
        assert energy == float(row["energy_j"]) == site.energy_j[ix] and energy >= 10000.0
        assert raw["energy_band"] == row["energy_band"] == canonical[k]["energy_band"]
        assert row["explicit_blast"] == str(int(site.explicit_blast[ix]))
        xyz = tuple(float(raw[column]) for column in ("local_x_m", "local_y_m", "z_m"))
        assert xyz == tuple(site.xyz[ix]) == tuple(float(canonical[k][col]) for col in XYZ)
        cell = tuple(min(int(np.searchsorted(axis, pos, side="right")) - 1, len(axis)-2)
                     for axis,pos in zip(site.edges,xyz,strict=True))
        assert cell == tuple(site.voxels[ix])
        assert cell == tuple(int(row[col]) for col in CELL) == tuple(int(canonical[k][col]) for col in CELL)
        volume = math.prod(np.diff(axis)[i] for axis,i in zip(site.edges,cell,strict=True))
        fields[k] = {
            "site": SITE, **dict(zip(KEY,k,strict=True)), **dict(zip(CELL,cell,strict=True)),
            "energy_j": energy, "energy_band": row["energy_band"], "explicit_blast": row["explicit_blast"],
            **dict(zip(XYZ,xyz,strict=True)), "voxel_volume_m3": volume,
        }
    return fields, (raw_path, canonical_path)


def assert_budget(hit, realized, budget, max_cell_fraction):
    assert hit in (0,1)
    assert budget - 1e-12 <= realized <= budget + max_cell_fraction + 1e-12


def read_matched_scores(common):
    path = V4 / "spatial_6306_events.csv"
    audit = metadata(V4 / "spatial_6306_audit.json")
    assert sha(path) == audit["output_sha256"][path.name]
    assert metadata(V4 / "joint_selection.json")[SITE]["dynamic_space"] == "mix_fs"
    scored = {}
    for row in read(path):
        source = row["method"]
        budget = float(row["budget"])
        k = key(row)
        if source not in ARMS or budget not in BUDGETS or k not in common:
            continue
        method = ARMS[source]
        event = common[k]
        assert tuple(int(row[col]) for col in CELL) == tuple(event[col] for col in CELL)
        assert all(float(row[col]) == event[col] for col in XYZ)
        assert row["energy_band"] == event["energy_band"]
        assert float(row["cell_volume_m3"]) == event["voxel_volume_m3"]
        density = float(row["density_nll"])
        mass_nll = density - math.log(event["voxel_volume_m3"])
        value = scored.setdefault((k,method), {"mass_nll": mass_nll, "mass": math.exp(-mass_nll), "density_nll": density})
        assert value["density_nll"] == density
        suffix = BUDGETS[budget]
        assert f"hit_{suffix}" not in value
        value.update({f"hit_{suffix}": int(row["hit"]), f"realized_{suffix}": float(row["realized_budget"])})
    assert set(scored) == {(k,method) for k in common for method in ARMS.values()}
    return scored


def read_frozen_unweighted(common, site, model, tight_volume):
    path = EAST / "event_scores.csv"
    candidates = [row for row in read(path) if row["method"] == "unweighted" and key(row) in common]
    archive = unique(candidates, key)
    assert archive.keys() == common.keys()
    event_days = defaultdict(list)
    for k in sorted(common):
        event_days[k[:2]].append(k)
    date_index = {str(date): i for i,date in enumerate(site.dates)}
    scores, restored = {}, Counter()
    largest_mass_error = 0.0
    largest_volume_error = 0.0
    max_normalization_error = 0.0
    compared_budgets = 0
    for progress, (day_key, events) in enumerate(event_days.items(), 1):
        split, issue = day_key
        day = date_index[issue]
        cells = np.asarray([tuple(common[k][col] for col in CELL) for k in events], dtype=int)
        state = model.components(day, "unweighted")
        assert state.h_xz is None and state.normalizer == 1.0
        history = model.library.history_indices(day)
        assert np.array_equal(state.base.source_indices[1:], np.arange(history.start, history.stop))
        assert np.all(site.times[state.base.source_indices[1:]] < day)
        probability = state.at_cells(cells)
        field = state.density_field()
        max_normalization_error = max(max_normalization_error, abs(float(field.sum(dtype=np.float64))-1))
        assert field.min() > 0 and max_normalization_error < 3e-7
        np.testing.assert_allclose(field[tuple(cells.T)], probability, rtol=2e-5, atol=1e-11)
        hits = tight_volume(field,cells,site.edges,include_crossing=True)
        for i,(k, mass) in enumerate(zip(events, probability, strict=True)):
            row = archive[k]
            event = common[k]
            assert tuple(int(row[col]) for col in CELL) == tuple(event[col] for col in CELL)
            assert float(row["energy_j"]) == event["energy_j"]
            volume = event["voxel_volume_m3"]
            assert float(row["voxel_volume_m3"]) == volume
            loss = float(row["mass_nll"])
            largest_mass_error = max(largest_mass_error, abs(loss + math.log(mass)))
            assert largest_mass_error < 1e-10
            assert abs(float(row["density_nll"]) - loss - math.log(volume)) < 1e-10
            assert abs(float(row["mass"]) - math.exp(-loss)) < 1e-15
            record = {col: float(row[col]) for col in ("mass_nll","mass","density_nll")}
            for budget,suffix in BUDGETS.items():
                hit_col, volume_col = f"hit_{suffix}", f"realized_{suffix}"
                hit_arr, realized = hits[budget]
                if row[hit_col]:
                    assert int(row[hit_col]) == int(hit_arr[i])
                    largest_volume_error = max(largest_volume_error, abs(float(row[volume_col])-realized))
                    assert largest_volume_error < 1e-12
                    record.update({hit_col: int(row[hit_col]), volume_col: float(row[volume_col])})
                    compared_budgets += 1
                else:
                    assert not row[volume_col]
                    record.update({hit_col: int(hit_arr[i]), volume_col: float(realized)})
                    restored[split] += 1
            scores[k, "all_unweighted"] = record
        if progress == 1 or progress % 30 == 0 or progress == len(event_days):
            print(f"6306 frozen unweighted: {progress}/{len(event_days)} scored event days", flush=True)
    assert dict(restored) == {"validation": 66} and compared_budgets == 278
    return scores, {
        "space_method": "all_unweighted", "archive_method": "unweighted",
        "history": "all in-domain events in the last nine complete days with frozen exponential time decay and static prior",
        "frozen_settings": {"sigma_xy": model.settings["all"].sigma_xy, "sigma_z": model.settings["all"].sigma_z,
                            "tau": model.settings["all"].tau, "prior_fraction": model.settings["all"].prior_fraction},
        "energy_or_dynamic_reweighting": False, "fields_rebuilt_event_days": len(event_days),
        "archived_mass_scores_reproduced": len(scores), "archived_hit_scores_reproduced": compared_budgets,
        "missing_hit_scores_restored_per_split": dict(restored),
        "max_mass_nll_replay_error": largest_mass_error, "max_realized_budget_replay_error": largest_volume_error,
        "max_abs_probability_sum_error": max_normalization_error,
    }


def run():
    sys.path[:0] = [str(ATTR), str(ROUTE3)]
    from catalog import load_site
    from frozen_v3 import load_packet
    from run_attribution import tight_volume

    manifest = metadata(COHORT / "manifest.json")
    for name in ("days.csv","events.csv"):
        assert sha(COHORT / name) == manifest["output_sha256"][name]
    archive_audit_path = EAST / "run_audit.json"
    archive_audit = metadata(archive_audit_path)
    packet_path = EAST / "model_state.json"
    assert sha(packet_path) == archive_audit["model_state_sha256"]
    for name in ("run_attribution.py","frozen_v3.py"):
        assert sha(ATTR / name) == archive_audit["run_code_sha256"][name]
    site = load_site(SITE)
    assert site.source_hashes == archive_audit["frozen_v3"]["site_source_sha256"]
    total_volume = math.prod(axis[-1]-axis[0] for axis in site.edges)
    assert total_volume == 301640276 and math.isclose(np.diff(site.edges[2])[-1], 0.93, abs_tol=1e-10)
    cohort, coverage = select_cohort()
    common, raw_paths = common_event_fields(cohort,site)
    source_paths = [
        Path(__file__), OUT / "锁定方案.md", *raw_paths, COHORT / "manifest.json", COHORT / "days.csv", COHORT / "events.csv",
        ASSISTED / "evaluation_days.csv", ASSISTED / "audit.json",
        V4 / "spatial_6306_events.csv", V4 / "spatial_6306_audit.json", V4 / "joint_selection.json",
        packet_path, archive_audit_path, EAST / "event_scores.csv",
        ATTR / "frozen_v3.py", ATTR / "run_attribution.py", ROUTE3 / "catalog.py", ROUTE3 / "spatial.py",
        ROUTE3 / "results/v3_marked_process/kernels.py", ROUTE3 / "results/v3_marked_process/activity.py",
        *(PROJECTS / filename for filename in site.source_hashes),
    ]
    source_sha = {path.resolve().relative_to(PROJECTS).as_posix(): sha(path) for path in source_paths}
    match = read_matched_scores(common)
    # The frozen unweighted arm does not access the supplied face series or mark coefficients.
    model = load_packet(site,metadata(packet_path),np.full(len(site.dates),np.nan))
    extra, frozen_audit = read_frozen_unweighted(common,site,model,tight_volume)
    match.update(extra)
    methods = ("ab_matched","all_unweighted","face_locked")
    result = []
    for k in sorted(common):
        for method in methods:
            score = match[k,method]
            for budget,suffix in BUDGETS.items():
                assert_budget(score[f"hit_{suffix}"], score[f"realized_{suffix}"], budget, 125/total_volume)
            assert score["hit_1"] <= score["hit_2p5"]
            result.append({**common[k],"space_method": method,**score})
    assert len(result) == len(match) == 516
    assert all(sha(PROJECTS / path) == digest for path,digest in source_sha.items())

    OUT.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix="release_6306_",dir=OUT) as temporary:
        folder = Path(temporary)
        csv_path = folder / "spatial_6306.csv"
        audit_path = folder / "spatial_6306_audit.json"
        with csv_path.open("w",encoding="utf-8-sig",newline="") as file:
            writer = csv.DictWriter(file,fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
        audit = {
            "status": "completed_and_verified", "site": SITE, "device": "cpu", "forecast_timezone": "Asia/Shanghai",
            "historical_report_release_verified": False, "coverage": coverage, "methods": methods,
            "retained_local_v4_rows": len(match)-len(extra), "coordinate_join": (*KEY,*CELL,*XYZ),
            "volume_m3": total_volume, "tail_z_m": float(np.diff(site.edges[2])[-1]),
            "budgets": list(BUDGETS), "budget_rule": "density descending, stable ZYX flat ties, include first whole crossing cell",
            "rank_implementation": "local v4 densities float64; route3 frozen mesh float32, physically ranked using float64",
            "all_unweighted_audit": frozen_audit, "score_rows": len(result),
            "source_sha256": source_sha, "output_sha256": {csv_path.name: sha(csv_path)},
            "fit_performed": False,
        }
        audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        for path in (csv_path,audit_path):
            path.replace(OUT / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
