"""Score v3-frozen marked XYZ fields against release-aligned spatial archives."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
SHARED = ROOT.parent / "chazhi_st_release_benchmark"
V3 = ROOT / "results" / "v3_marked_process"
sys.path.insert(0, str(ROOT))

from benchmark import load_benchmark
from catalog import load_site
from cohorts import build_cohorts, load_report_assisted
from frozen_v3 import load_frozen


ARMS = ("AB", "unweighted", "band", "rawJ", "v3_dynamic", "raw_dynamic", "placebo")
REFERENCES = {"6306": ("T_D2_refit",), "1208": ("XYZ_MS", "KDE_AB_40_5")}
ATTRIBUTION = (("unweighted", "AB"), ("band", "unweighted"), ("rawJ", "band"),
               ("raw_dynamic", "rawJ"), ("v3_dynamic", "unweighted"), ("rawJ", "placebo"))
BUDGETS = (0.01, 0.025)
SUFFIX = {0.01: "1", 0.025: "2p5"}
EVENT_METRICS = ("mass_nll", "density_nll", "hit_1", "hit_2p5")
DAILY_METRICS = ("count_nll", "space_nll_sum", "joint_nll")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, data):
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, default=convert, indent=2) + "\n", encoding="utf-8")


def write_rows(path, rows):
    if not rows:
        raise ValueError(f"Empty output {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def locks():
    checked = {}
    for lock in ("protocol_lock.json", "report_assisted_lock.json"):
        data = read_json(OUT / lock)
        if sha(OUT / data["protocol"]) != data["sha256"]:
            raise ValueError(f"Protocol lock changed: {lock}")
        checked[lock] = data
    return checked


def tight_volume(field, cells, edges, include_crossing):
    """Match the archived density ranking, with ZYX ties and each source's cut."""
    dx, dy, dz = map(np.diff, edges)
    if not np.allclose(dx, dx[0], rtol=0, atol=1e-11) or not np.allclose(dy, dy[0], rtol=0, atol=1e-11):
        raise ValueError("Grid lacks constant horizontal area")
    area = dx[0] * dy[0]
    zyx = field.transpose(2, 1, 0)
    keys = np.ravel_multi_index(cells[:, ::-1].T, zyx.shape)
    if np.allclose(dz, dz[0], rtol=0, atol=1e-11):
        rank = []
        for x, y, z in cells:
            level = field[x, y, z]
            rank.append(1 + np.count_nonzero(field > level) + np.count_nonzero(field[:, :, :z] == level)
                        + np.count_nonzero(field[:, :y, z] == level) + np.count_nonzero(field[:x, y, z] == level))
        floors = math.ceil if include_crossing else math.floor
        return {budget: (np.asarray(rank) <= floors(budget * field.size), floors(budget * field.size) / field.size)
                for budget in BUDGETS}
    density = (zyx.astype(np.float64) / dz[:, None, None]).ravel()
    plane_size = field.shape[0] * field.shape[1]
    total = area * plane_size * dz.sum()
    thick = dz.max()
    n_thin = np.count_nonzero(~np.isclose(dz, thick)) * plane_size
    size = min(field.size, n_thin + math.ceil(BUDGETS[-1] * total / (area * thick)) + 2)
    threshold = np.partition(density, field.size - size)[field.size - size]
    top = np.flatnonzero(density > threshold)
    tied = np.flatnonzero(density == threshold)[:size - len(top)]
    ids = np.r_[top, tied]
    ids = ids[np.lexsort((ids, -density[ids]))]
    cumulative = np.r_[0.0, np.cumsum(area * dz[ids // plane_size])]
    results = {}
    for budget in BUDGETS:
        if include_crossing:
            n = np.searchsorted(cumulative, budget * total, side="left")
        else:
            n = np.searchsorted(cumulative, budget * total, side="right") - 1
        results[budget] = (np.isin(keys, ids[:n]), cumulative[n] / total)
    return results


def reference_budget(archived, budget):
    value = archived.get(budget)
    return "" if value is None else value


def canonical_index(site):
    """Independently link our catalogue arrays to counted source rows and shared keys."""
    catalog_path = ROOT.parent / f"chazhi_{site.name}_new6" / "data" / "source" / "events_local.csv"
    source = {row["event_id"]: row for row in read_rows(catalog_path)}
    shared_path = SHARED / "cohorts" / "events.csv"
    shared = {row["event_id"]: row for row in read_rows(shared_path) if row["site"] == site.name}
    if set(shared) != set(site.event_ids):
        raise ValueError(f"Shared coordinate catalogue differs for {site.name}")
    for i, eid in enumerate(site.event_ids):
        row = shared[eid]
        coords = tuple(int(row[f"i{axis}"]) for axis in "xyz")
        if (coords != tuple(site.voxels[i]) or row["source_row"] != source[eid]["source_row"]
                or row["date"] != site.dates[int(site.times[i])].isoformat()
                or int(row["is_cd"]) != (site.energy_j[i] >= 10000)
                or not math.isclose(float(row["energy_j"]), site.energy_j[i], rel_tol=1e-12)):
            raise ValueError(f"Inconsistent shared event row {site.name}/{eid}")
    return shared, {str(path.relative_to(ROOT.parent)): sha(path) for path in (catalog_path, shared_path)}


def check_shared_days(site, cohort, n_cd):
    path = SHARED / "cohorts" / "days.csv"
    shared = {row["date"]: row for row in read_rows(path) if row["site"] == site.name}
    for i, day in enumerate(site.dates):
        row = shared[day.isoformat()]
        if (int(row["event_process_strict"]) != site.strict[i]
                or int(row["event_process_primary"]) != site.primary[i]
                or int(row["catalog_cd_records"]) != n_cd[i]
                or row["split"] != site.split[i]):
            raise ValueError(f"Shared day catalogue differs on {site.name}/{day}")
    for row in cohort.audit_rows:
        if row["frozen_strict"] and int(shared[row["date"]]["target_cd_count"]) != int(row["catalogue_cd_records"]):
            raise ValueError("Shared main C+D score target does not match")
    return {str(path.relative_to(ROOT.parent)): sha(path)}


def old_spatial_scores(site):
    aliases = {"matched_ab": "AB", "unweighted_kernel": "unweighted", "energy_kernel": "rawJ", "all_dynamic": "v3_dynamic"}
    path = V3 / site.name / "event_scores.csv"
    return {(row["date"], row["event_id"], aliases[row["method"]]): float(row["spatial_nll"])
            for row in read_rows(path) if row["method"] in aliases}, sha(path)


def compute_events(site, frozen, benchmark, cohort, report, source):
    cd = site.energy_j >= 10000
    days = site.times.astype(int)
    val = site.strict & (site.split == "validation")
    eval_events = np.unique(cohort.all_events if report is None else np.r_[cohort.all_events, report.events])
    selected = np.r_[np.flatnonzero(cd & val[days]), eval_events]
    day_events = defaultdict(list)
    for i in selected:
        day_events[days[i]].append(i)
    old, old_sha = old_spatial_scores(site)
    max_error, keys_reproduced, mesh_checks = 0.0, set(), 0
    rows = []
    for progress, (day, indices) in enumerate(sorted(day_events.items()), 1):
        issue = site.dates[day].isoformat()
        cells = site.voxels[indices]
        vol = np.prod([np.diff(axis)[cells[:, k]] for k, axis in enumerate(site.edges)], axis=0)
        models = frozen.day(day, ARMS)
        common = {"split": site.split[day], "date": issue, "in_common": int(cohort.strict[day]),
                  "in_history_only": int(cohort.history_only[day]),
                  "in_report_assisted": int(report is not None and report.scored[day]),
                  "in_all_positive": int(cohort.all_positive[day])}
        masses, hits, cached_fields = {}, {}, {}
        use_rank = site.split[day] == "evaluation"
        for arm in ARMS:
            model = models[arm]
            masses[arm] = -np.log(model.at_cells(cells))
            if not np.all(np.isfinite(masses[arm])):
                raise ValueError(f"Invalid event mass on {issue}/{arm}")
            if use_rank:
                base = {"v3_dynamic": "unweighted", "raw_dynamic": "rawJ"}.get(arm)
                field = model.density_field(base_field=cached_fields.pop(base, None))
                if arm in ("unweighted", "rawJ"):
                    cached_fields[arm] = field
                if not np.isclose(field.sum(dtype=np.float64), 1.0, atol=3e-7, rtol=0):
                    raise ValueError(f"Unnormalized XYZ field on {issue}/{arm}")
                np.testing.assert_allclose(field[tuple(cells.T)], np.exp(-masses[arm]), atol=1e-11, rtol=2e-5)
                hits[arm] = tight_volume(field, cells, site.edges, include_crossing=site.name == "6306")
                mesh_checks += 1
        for k, i in enumerate(indices):
            eid = str(site.event_ids[i])
            key = issue, eid
            record = {**common, "event_id": eid, "source_row": int(source[eid]["source_row"]),
                      "energy_j": site.energy_j[i], "ix": cells[k, 0], "iy": cells[k, 1], "iz": cells[k, 2],
                      "voxel_volume_m3": vol[k]}
            for arm in ARMS:
                mass = float(masses[arm][k])
                old_key = (*key, arm)
                if old_key in old:
                    max_error = max(max_error, abs(mass - old[old_key]))
                    keys_reproduced.add(old_key)
                budgets = {}
                for budget, suffix in SUFFIX.items():
                    if use_rank:
                        selected_cells, realized = hits[arm][budget]
                        budgets.update({f"hit_{suffix}": int(selected_cells[k]), f"realized_{suffix}": realized})
                    else:
                        budgets.update({f"hit_{suffix}": "", f"realized_{suffix}": ""})
                rows.append({**record, "method": arm, "mass_nll": mass, "mass": math.exp(-mass),
                             "density_nll": mass + math.log(vol[k]), **budgets})
            for arm in REFERENCES[site.name]:
                ref = benchmark.events[arm].get(key)
                if ref is None:
                    raise ValueError(f"Unpaired frozen reference {site.name}/{arm}/{key}")
                if tuple(cells[k]) != tuple(ref["voxel"]) or int(ref["source_row"]) != record["source_row"]:
                    raise ValueError(f"Inconsistent frozen grid or source row {site.name}/{arm}/{key}")
                mass = ref["mass_nll"]
                density = ref["density_nll"]
                if not math.isclose(density, mass + math.log(vol[k]), rel_tol=0, abs_tol=2e-8):
                    raise ValueError(f"Inconsistent frozen voxel measure {site.name}/{arm}/{key}")
                budgets = {}
                for budget, suffix in SUFFIX.items():
                    budgets.update({f"hit_{suffix}": reference_budget(ref["hits"], budget) if use_rank else "",
                                    f"realized_{suffix}": reference_budget(ref["realized"], budget) if use_rank else ""})
                rows.append({**record, "method": arm, "mass_nll": mass, "mass": math.exp(-mass),
                             "density_nll": density, **budgets})
        if progress % 40 == 0:
            print(f"{site.name}: scored {progress}/{len(day_events)} days with C+D targets", flush=True)
    if max_error > 1e-10 or keys_reproduced != set(old):
        raise ValueError(f"Frozen v3 predictions did not reproduce on {site.name} (error {max_error:.12g})")
    return rows, {"reproduced_v3_event_method_rows": len(keys_reproduced), "max_abs_mass_nll_error": max_error,
                  "validated_probability_fields": mesh_checks, "v3_event_scores_sha256": old_sha}


def compute_daily(site, benchmark, cohort, report, event_scores, n_cd):
    space = defaultdict(list)
    for row in event_scores:
        space[row["date"], row["method"]].append(row)
    subcohorts = {"common": (cohort.strict, benchmark.rates, benchmark.expected_counts)}
    if report is not None:
        subcohorts["report_assisted"] = (report.scored, benchmark.extended_rates, benchmark.extended_expected_counts)
    rows, skipped, benchmark_error = [], [], 0.0
    for name, (mask, rates, counts) in subcohorts.items():
        for index in np.flatnonzero(mask):
            issue = site.dates[index].isoformat()
            n = int(n_cd[index])
            if issue not in rates or issue not in counts:
                skipped.append({"cohort": name, "date": issue, "reason": "same_count_head_archive_missing"})
                continue
            if counts[issue] != n:
                raise ValueError(f"Count archive and known outcome disagree on {site.name}/{issue}")
            mu = rates[issue]
            count_score = mu - n * math.log(mu) + math.lgamma(n + 1)
            for arm in (*ARMS, *REFERENCES[site.name]):
                events = space[issue, arm]
                if n != len(events):
                    raise ValueError(f"Missing event for {site.name}/{issue}/{arm}")
                multiplicities = Counter((row["ix"], row["iy"], row["iz"]) for row in events)
                space_score = math.fsum(row["mass_nll"] for row in events)
                correction = math.fsum(math.lgamma(k + 1) for k in multiplicities.values()) - math.lgamma(n + 1)
                joint = count_score + space_score + correction
                ref = benchmark.daily.get(arm, {}).get(issue)
                if ref is not None:
                    discrepancy = max(abs(joint - ref["joint_nll"]), abs(count_score - ref["count_nll"]))
                    benchmark_error = max(benchmark_error, discrepancy)
                    if discrepancy > 2e-8:
                        raise ValueError(f"Archived daily score differs for {site.name}/{issue}/{arm}")
                rows.append({"cohort": name, "date": issue, "method": arm, "n_cd": n, "mu_cd": mu,
                             "count_nll": count_score, "space_nll_sum": space_score,
                             "factorial_correction": correction, "joint_nll": joint})
    if {row["cohort"] for row in skipped} & {"common"}:
        raise ValueError("The explicitly fixed common daily score denominator is incomplete")
    return rows, {"max_abs_archive_daily_error": benchmark_error, "unscoreable_archive_rows": skipped}


def groups_of_events(events):
    groups = defaultdict(dict)
    flags = {"common": "in_common", "history_only": "in_history_only", "all_positive": "in_all_positive",
             "report_assisted": "in_report_assisted"}
    for row in events:
        if row["split"] != "evaluation":
            continue
        for name, flag in flags.items():
            if row[flag]:
                groups[name, row["method"]][row["date"], row["event_id"]] = row
    return groups


def summarize(groups, metrics):
    rows = []
    for (cohort, arm), items in sorted(groups.items()):
        row = {"cohort": cohort, "method": arm, "n": len(items), "events": sum(rec.get("n_cd", 1) for rec in items.values())}
        for key in metrics:
            values = [rec[key] for rec in items.values() if rec[key] != ""]
            row[f"n_{key}"] = len(values)
            row[key] = float(np.mean(values)) if values else ""
        rows.append(row)
    return rows


def interval_blocks(keys, delta):
    # Identical paired keys use the same resamples across endpoints and cohorts.
    rng = np.random.default_rng(63061208)
    ordinals = np.asarray([date.fromisoformat(key[0]).toordinal() for key in keys])
    for kind, blocks in (("14_calendar_days", (ordinals - ordinals.min()) // 14),
                         ("calendar_month", [key[0][:7] for key in keys])):
        _, indexes = np.unique(blocks, return_inverse=True)
        sizes = np.bincount(indexes)
        sums = np.bincount(indexes, weights=delta)
        draws = rng.integers(len(sizes), size=(5000, len(sizes)))
        bootstrap = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        lower, upper = np.quantile(bootstrap, [0.025, 0.975]) if len(sizes) >= 4 else ("", "")
        yield kind, len(sizes), lower, upper


def paired(groups, pairs, metrics):
    rows = []
    for scope in sorted({name for name, _ in groups}):
        for arm, ref in pairs:
            left, right = groups[scope, arm], groups[scope, ref]
            if left.keys() != right.keys():
                raise ValueError(f"Uneven support on {scope}/{arm}/{ref}")
            keys = sorted(left)
            if "joint_nll" in metrics:
                for key in keys:
                    if not math.isclose(left[key]["joint_nll"] - right[key]["joint_nll"],
                                        left[key]["space_nll_sum"] - right[key]["space_nll_sum"], rel_tol=0, abs_tol=1e-10):
                        raise ValueError("Joint rank difference is not only spatial")
            for metric in metrics:
                eligible = [key for key in keys if left[key][metric] != "" and right[key][metric] != ""]
                if not eligible:
                    continue
                delta = np.array([left[key][metric] - right[key][metric] for key in eligible])
                for kind, n_blocks, low, high in interval_blocks(eligible, delta):
                    rows.append({"cohort": scope, "method": arm, "reference": ref, "metric": metric,
                                 "n": len(delta), "block": kind, "n_blocks": n_blocks,
                                 "delta": delta.mean(), "lo95": low, "hi95": high})
    return rows


def site_run(name, checked):
    path = OUT / name
    path.mkdir(exist_ok=True)
    site = load_site(name)
    frozen = load_frozen(site)
    benchmark = load_benchmark(site)
    cohort = build_cohorts(site)
    report = load_report_assisted(site) if name == "6306" else None
    source, source_hash = canonical_index(site)
    cd = site.energy_j >= 10000
    n_cd = np.bincount(site.times[cd].astype(int), minlength=len(site.dates))
    source_hash.update(check_shared_days(site, cohort, n_cd))
    print(f"{name}: fixed states, shared counts, and cohorts verified", flush=True)
    events, space_audit = compute_events(site, frozen, benchmark, cohort, report, source)
    daily, daily_audit = compute_daily(site, benchmark, cohort, report, events, n_cd)
    additional_pairs = tuple((model, ref) for ref in REFERENCES[name] for model in ARMS if model != "placebo")
    scopes = groups_of_events(events)
    by_date = defaultdict(dict)
    for row in daily:
        by_date[row["cohort"], row["method"]][row["date"],] = row
    write_rows(path / "event_scores.csv", events)
    write_rows(path / "event_summary.csv", summarize(scopes, (*EVENT_METRICS, "realized_1", "realized_2p5")))
    write_rows(path / "event_pairs.csv", paired(scopes, (*ATTRIBUTION, *additional_pairs), EVENT_METRICS))
    write_rows(path / "daily_scores.csv", daily)
    write_rows(path / "daily_summary.csv", summarize(by_date, ("mu_cd", *DAILY_METRICS)))
    write_rows(path / "daily_pairs.csv", paired(by_date, (*ATTRIBUTION, *additional_pairs), DAILY_METRICS))
    coverage_rows = []
    for row in cohort.audit_rows:
        day = row["day_index"]
        status = {"in_report_issued": "", "in_report_scored": ""}
        if report is not None:
            status = {"in_report_issued": int(report.issued[day]), "in_report_scored": int(report.scored[day])}
        value = benchmark.extended_rates.get(row["date"], "")
        coverage_rows.append({**row, **status, "archived_mu_cd": value})
    write_rows(path / "coverage_audit.csv", coverage_rows)
    if report is not None:
        write_rows(path / "report_assisted_evidence.csv", report.audit_rows)
        excluded = {item["event_id"]: item for item in cohort.excluded_events}
        cases = [{**excluded[row["event_id"]], **{key: row[key] for key in (
            "method", "mass", "mass_nll", "density_nll", "hit_1", "hit_2p5", "realized_1", "realized_2p5", "in_report_assisted"
        )}} for row in events if row["event_id"] in excluded]
        write_rows(path / "strict_excluded_events.csv", cases)
    packet = frozen.to_packet()
    write_json(path / "model_state.json", packet)
    write_json(path / "run_audit.json", {"site": name, "locks": checked, "frozen_v3": frozen.input_audit,
               "benchmarks": benchmark.audit, "cohorts": cohort.metadata,
               "report_assisted": None if report is None else report.metadata,
               "v3_reproduction": space_audit, "archived_daily_reproduction": daily_audit,
               "support_checks_sha256": source_hash, "model_state_sha256": sha(path / "model_state.json"),
               "run_code_sha256": {script.name: sha(script) for script in sorted(OUT.glob("*.py"))},
               "budgets": {"fractions": BUDGETS, "tie_order": "native ZYX flat order",
                           "boundary": "include first crossing" if name == "6306" else "floor cell count"},
               "fit_performed": False})
    print(f"{name}: wrote {len(events)} event scores and {len(daily)} daily scores", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=REFERENCES)
    args = parser.parse_args()
    checked = locks()
    for name in (args.site,) if args.site else REFERENCES:
        site_run(name, checked)


if __name__ == "__main__":
    main()
