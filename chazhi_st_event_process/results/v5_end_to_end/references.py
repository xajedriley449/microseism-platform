"""Strict historical scoring on shared release keys for neural and statistical references."""

from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np


OUT = Path(__file__).resolve().parent
PROJECTS = OUT.parents[2]
V4 = OUT.parent / "v4_energy_attribution"
ENCODER = PROJECTS / "chazhi_st_encoder_comparison/results/paired_v4_energy_groups"
STAT = PROJECTS / "chazhi_spatiotemporal_exploration/results/statistical_forecast_v4"
BUDGETS = ((0.01, "1", "1"), (0.025, "2p5", "2.5"))
MODELS = {
    "6306": ("T_D2_refit_HM", "ConvGRU_two_band_HM", "ConvGRU_four_band_HM", "matched_kde_stat", "mix_fs_stat"),
    "1208": ("XYZ_MS_HM", "fixed_AB_KDE_HM", "ConvGRU_two_band_HM", "ConvGRU_four_band_HM", "matched_kde_stat", "recent_shift_stat"),
}

sys.path.insert(0, str(V4))
from benchmark import load_benchmark


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path(path):
    return path.relative_to(PROJECTS).as_posix()


def _voxel(row):
    return tuple(int(row[f"i{axis}"]) for axis in "xyz")


def _volume(site, xyz):
    return math.prod(float(edge[i + 1] - edge[i]) for edge, i in zip(site.edges, xyz, strict=True))


def _add(index, key, value):
    if key in index:
        raise ValueError(f"Duplicate reference row: {key}")
    index[key] = value


def _equal(got, want, key, tol=2e-9):
    if not math.isclose(got, want, abs_tol=tol, rel_tol=0):
        raise ValueError(f"Reference value mismatch: {key} ({got} versus {want})")


def _target_index(labels, events):
    result = {}
    for day, n_cd in labels.items():
        index = {}
        for row in events.get(day, []):
            _add(index, row["event_id"], (int(row["source_row"]), _voxel(row)))
        if len(index) != n_cd:
            raise ValueError(f"Reference request got {len(index)} canonical keys for {day}, label is {n_cd}")
        result[day] = index
    return result


def _match_event(target, row):
    event_id = row["event_id"]
    if target.get(event_id) != (int(row["source_row"]), _voxel(row)):
        raise ValueError(f"Archived event geometry does not match {row['date']}/{event_id}")
    return event_id


def _result(mass, volume, hits, volumes, rule):
    if not math.isfinite(mass):
        raise ValueError("Nonfinite event mass NLL in archive")
    result = {"mass_nll": mass, "density_nll": mass + math.log(volume), "budget_rule": rule}
    for budget, suffix, _ in BUDGETS:
        result[f"hit_{suffix}"] = hits.get(budget)
        result[f"realized_{suffix}"] = volumes.get(budget)
    return result


def _add_method(method, rates, events, labels, targets, output_days, output_events):
    for day in sorted(rates.keys() & labels.keys()):
        mu, n = rates[day]
        if n != labels[day] or not (math.isfinite(mu) and mu > 0):
            raise ValueError(f"Archived rate has a different target or is invalid: {method}/{day}")
        day_events = events.get(day, {})
        if day_events.keys() != targets[day].keys():
            raise ValueError(f"Event support differs on an archived issue date: {method}/{day}")
        voxels = Counter(voxel for _, voxel in targets[day].values())
        factorial = math.fsum(math.lgamma(value + 1) for value in voxels.values()) - math.lgamma(n + 1)
        spatial = math.fsum(row["mass_nll"] for row in day_events.values())
        count = mu - n * math.log(mu) + math.lgamma(n + 1)
        _add(output_days, (method, day), {"n_cd": n, "mu_cd": mu, "count_nll": count,
                                         "spatial_nll_sum": spatial, "factorial_correction": factorial,
                                         "joint_nll": count + spatial + factorial})
        for event_id, row in day_events.items():
            _add(output_events, (method, day, event_id), row)


def _shared(benchmark, site_name, requested, targets, output_days, output_events):
    arms = (("T_D2_refit", "T_D2_refit_HM"),) if site_name == "6306" else (
        ("XYZ_MS", "XYZ_MS_HM"), ("KDE_AB_40_5", "fixed_AB_KDE_HM"),
    )
    rates = {day: (mu, benchmark.extended_expected_counts[day]) for day, mu in benchmark.extended_rates.items()}
    for arm, method in arms:
        events = defaultdict(dict)
        for (day, event), row in benchmark.events[arm].items():
            if day not in requested:
                continue
            if targets[day].get(event) != (row["source_row"], row["voxel"]):
                raise ValueError(f"Shared archived target geometry differs: {arm}/{event}")
            rule = "source_first_crossing_zyx" if site_name == "6306" else "source_complete_cells_zyx"
            if not row["hits"]:
                rule = "ensemble_tight_rank_unavailable"
            _add(events[day], event, _result(row["mass_nll"], row["volume_m3"], row["hits"], row["realized"], rule))
        _add_method(method, rates, events, requested, targets, output_days, output_events)
        for day, row in benchmark.daily[arm].items():
            if (method, day) in output_days:
                _equal(output_days[method, day]["joint_nll"], row["joint_nll"], (method, day))
    return rates


def _native_crossing(field, site, indices):
    """First volume crossing with the upstream order and stable ZYX ties."""
    x, y, z = [np.diff(axis) for axis in site.edges]
    if not (np.allclose(x, x[0]) and np.allclose(y, y[0])):
        raise ValueError("Benchmark requires constant XY cell area")
    plane = field.shape[1] * field.shape[2]
    volume_z = x[0] * y[0] * z
    total = plane * volume_z.sum()
    thick = volume_z.max()
    thin = np.count_nonzero(~np.isclose(volume_z, thick)) * plane
    shortlist_size = min(field.size, thin + math.ceil(BUDGETS[-1][0] * total / thick) + 1)
    section = (field / volume_z[:, None, None]).ravel()
    cutoff = field.size - shortlist_size
    threshold = np.partition(section, cutoff)[cutoff]
    greater = np.flatnonzero(section > threshold)
    ties = np.flatnonzero(section == threshold)[:shortlist_size - len(greater)]
    candidates = np.r_[greater, ties]
    candidates = candidates[np.lexsort((candidates, -section[candidates]))]
    cumulative = np.cumsum(volume_z[candidates // plane])
    flat_keys = np.ravel_multi_index(indices, field.shape)
    hits, actual = {}, {}
    for budget, _, _ in BUDGETS:
        edge = np.searchsorted(cumulative, budget * total, side="left")
        hits[budget] = np.isin(flat_keys, candidates[:edge + 1])
        actual[budget] = cumulative[edge] / total
    return hits, actual


def _convgru_crossing(folder, arm, site, rows_by_day, selection):
    index = {row["date"]: int(row["index"]) for row in _rows(folder / "issued_dates.csv")}
    digests, arrays, receipts, sha_by_seed = {}, {}, {}, {}
    for seed in (42, 43, 44):
        run = folder / "training" / f"{arm}_seed{seed}"
        receipt_path = run / "evaluation_receipt.json"
        receipt = _json(receipt_path)
        if (receipt["identity"]["arm"], receipt["identity"]["seed"], receipt["selection_sha256"], receipt["issue_count"]) != (
                arm, seed, selection, len(index)):
            raise ValueError(f"Wrong native evaluation receipt for {arm}/{seed}")
        dense = run / "all_issued_mass.npy"
        arrays[seed] = np.load(dense, mmap_mode="r", allow_pickle=False)
        if arrays[seed].shape != (len(index), *(len(axis) - 1 for axis in site.edges[::-1])):
            raise ValueError("Native 6306 ConvGRU 5m field has wrong shape")
        receipts[seed] = {"path": _path(dense), "receipt_sha256": _sha(receipt_path),
                          "archive_sha256_from_receipt": receipt["all_issued_mass_sha256"]}
        digests[seed] = hashlib.sha256()
    output = {}
    for day, targets in sorted(rows_by_day.items()):
        if not targets:
            continue
        fields = np.zeros(arrays[42].shape[1:], dtype=np.float64)
        for seed in (42, 43, 44):
            source = arrays[seed][index[day]]
            digests[seed].update(source)
            mass = np.asarray(source, dtype=np.float64)
            total = float(mass.sum())
            if not math.isfinite(total) or mass.min() < 0 or not math.isclose(total, 1, abs_tol=2e-5):
                raise ValueError(f"Invalid ConvGRU ensemble member {arm}/{seed}/{day}")
            fields += (mass / total) / 3
        event_ids = list(targets)
        indices = tuple(np.asarray([_voxel(targets[event])[::-1] for event in event_ids], dtype=int).T)
        probabilities = fields[indices]
        hits, actual = _native_crossing(fields, site, indices)
        for j, event in enumerate(event_ids):
            row = targets[event]
            volume = _volume(site, _voxel(row))
            density = float(row["density_nll"])
            mass = -math.log(probabilities[j])
            _equal(mass + math.log(volume), density, (day, arm, event), tol=2e-8)
            output[day, event] = _result(mass, volume, {q: int(value[j]) for q, value in hits.items()}, actual,
                                         "mmap_recomputed_first_crossing_zyx")
    for seed, digest in digests.items():
        sha_by_seed[seed] = {**receipts[seed], "scored_slices_sha256": digest.hexdigest(), "positive_days": len(rows_by_day)}
    return output, sha_by_seed


def _convgru(site, requested, targets, hm_rates, output_days, output_events, paths):
    folder = ENCODER / f"{site.name}_5m"
    days, spatial, selector, score_audit = [folder / file for file in (
        "daily_scores.csv", "event_scores.csv", "selection.json", "score_audit.json",
    )]
    paths.extend((days, spatial, selector, score_audit, folder / "training_protocol.json"))
    selection = _sha(selector)
    options = _json(selector)
    if options["stage"] != "validation_only" or options["evaluation_used_for_selection"]:
        raise ValueError("ConvGRU model selection has an invalid clock")
    score_eligible = set()
    if site.name == "6306":
        paths.append(folder / "issued_dates.csv")
    else:
        eligibility = folder / "issue_eligibility.csv"
        paths.extend((folder / "scoring_lock.json", eligibility))
        score_eligible = {row["date"] for row in _rows(eligibility) if row["pre_origin_eligible"] == "1"}
        if _json(score_audit)["selection_sha256"] != selection:
            raise ValueError("Wrong 1208 ConvGRU validation selection hash")
    count = math.prod(len(axis) - 1 for axis in site.edges)
    archive = _rows(spatial)
    dates = _rows(days)
    audit = {}
    for arm in ("two_band", "four_band"):
        method = f"ConvGRU_{arm}_HM"
        supported, hm_only_zeroes = {}, []
        for row in dates:
            day = row["date"]
            if row["method"] != arm or row["split"] != "evaluation" or day not in requested or day not in hm_rates:
                continue
            if row["issued"] == "True":
                _add(supported, day, row)
            elif day in score_eligible and requested[day] == 0 and int(row["events"]) == 0:
                # An eligible joint zero has no spatial likelihood contribution.
                # The upstream 1208 stream intentionally skipped its XYZ forward pass.
                _add(supported, day, row)
                hm_only_zeroes.append(day)
        rates = {}
        for day, row in supported.items():
            if int(row["events"]) != requested[day]:
                raise ValueError(f"ConvGRU daily heldout queue differs: {arm}/{day}")
            rates[day] = hm_rates[day]
        selected = defaultdict(dict)
        for row in archive:
            if row["method"] == arm and row["date"] in supported and row["split"] == "evaluation":
                key = _match_event(targets[row["date"]], row)
                _add(selected[row["date"]], key, row)
        native, memmap = {}, {}
        if site.name == "6306":
            native, memmap = _convgru_crossing(folder, arm, site, selected, selection)
        out = defaultdict(dict)
        for day, entries in selected.items():
            for event, row in entries.items():
                volume = _volume(site, _voxel(row))
                _equal(float(row["volume_m3"]), volume, (method, day, event, "cell volume"))
                if site.name == "6306":
                    entry = native[day, event]
                else:
                    hits, actual = {}, {}
                    for budget, _, column in BUDGETS:
                        limit = math.floor(budget * count)
                        hits[budget] = int(row[f"hit_{column}"] == "True")
                        if hits[budget] != (int(row["density_rank"]) <= limit):
                            raise ValueError(f"1208 native ConvGRU rank is inconsistent: {method}/{event}")
                        actual[budget] = limit / count
                    entry = _result(float(row["density_nll"]) - math.log(volume), volume, hits, actual,
                                    "native_streamed_ensemble_complete_cells_zyx")
                _add(out[day], event, entry)
        _add_method(method, rates, out, requested, targets, output_days, output_events)
        audit[method] = {"selection": _path(selector), "native_5m": True, "mmap": memmap,
                         "available_dates": len(rates), "positive_dates": len(selected),
                         "hm_only_zero_dates_without_spatial_inference": sorted(hm_only_zeroes)}
    return audit


def _statistical(site, requested, targets, output_days, output_events, paths):
    selector = STAT / "joint_selection.json"
    day_path = STAT / "joint_daily.csv"
    event_path = STAT / f"spatial_{site.name}_events.csv"
    timeline = STAT / f"spatial_{site.name}_days.csv"
    paths.extend((selector, day_path, event_path, timeline))
    spatial_selection = "mix_fs" if site.name == "6306" else "recent_shift"
    count_selection = "history9" if site.name == "6306" else "poisson"
    frozen = _json(selector)[site.name]
    if (frozen["dynamic_space"], frozen["selected_count"]) != (spatial_selection, count_selection):
        raise ValueError(f"Statistical validation selection changed for {site.name}")
    evaluation = _rows(day_path)
    spatial = _rows(event_path)
    for arm, spatial_method in (("selected_matched", "matched_kde"), ("selected_dynamic", spatial_selection)):
        method = spatial_method + "_stat"
        rates = {}
        archived = {}
        for row in evaluation:
            if (row["site"], row["split"], row["arm"]) != (site.name, "evaluation", arm) or row["date"] not in requested:
                continue
            if (row["count_method"], row["space_method"]) != (count_selection, spatial_method):
                raise ValueError(f"Statistical archived variant changed for {site.name}/{arm}")
            _add(rates, row["date"], (float(row["mu"]), int(row["n_cd"])))
            _add(archived, row["date"], float(row["joint_nll"]))
        working = defaultdict(dict)
        for row in spatial:
            if row["method"] != spatial_method or row["date"] not in rates or row["split"] != "evaluation":
                continue
            budget = float(row["budget"])
            if budget not in (BUDGETS[0][0], BUDGETS[1][0]):
                continue
            day = row["date"]
            event = _match_event(targets[day], row)
            _add(working[day].setdefault(event, {}), budget, row)
        events = defaultdict(dict)
        for day, event_rows in working.items():
            for event, scores in event_rows.items():
                if len(scores) != len(BUDGETS):
                    raise ValueError(f"Statistical tight volume archive incomplete for {event}")
                first, second = [scores[q] for q, _, _ in BUDGETS]
                vol = _volume(site, _voxel(first))
                density = float(first["density_nll"])
                for row in (first, second):
                    _equal(float(row["cell_volume_m3"]), vol, (day, event, "cell volume"))
                    _equal(float(row["density_nll"]), density, (day, event, "density"))
                rule = "source_first_crossing_zyx" if site.name == "6306" else "source_complete_cells_zyx"
                events[day][event] = _result(density - math.log(vol), vol,
                                              {q: int(row["hit"]) for q, row in scores.items()},
                                              {q: float(row["realized_budget"]) for q, row in scores.items()}, rule)
        _add_method(method, rates, events, requested, targets, output_days, output_events)
        for day, joint in archived.items():
            _equal(output_days[method, day]["joint_nll"], joint, (method, day), tol=3e-7)
    return {"validation_selected_count": count_selection, "validation_selected_dynamic_space": spatial_selection}


def load_references(site, labels_by_date, events_by_date):
    """Load supported fixed reference forecasts on requested canonical dates.

    The output daily key is (method, ISO date). The event key adds event_id.
    A reference absent on a requested date is omitted and logged in the audit.
    Event density ranks are absent only where the upstream ensemble has no field.
    """
    targets = _target_index(labels_by_date, events_by_date)
    benchmark = load_benchmark(site)
    references, events, source_paths = {}, {}, []
    hm_rates = _shared(benchmark, site.name, labels_by_date, targets, references, events)
    convgru_audit = _convgru(site, labels_by_date, targets, hm_rates, references, events, source_paths)
    stat_audit = _statistical(site, labels_by_date, targets, references, events, source_paths)
    support = {}
    for method in MODELS[site.name]:
        days = {day for name, day in references if name == method}
        scores = [record for (name, _, _), record in events.items() if name == method]
        support[method] = {"days": len(days), "events": len(scores), "missing_dates": sorted(labels_by_date.keys() - days),
                           "missing_tight_event_scores": sum(row["hit_1"] is None for row in scores),
                           "budget_rules": sorted({row["budget_rule"] for row in scores})}
    audit = {"source_sha256": {**benchmark.audit["source_sha256"],
                               **{_path(path): _sha(path) for path in sorted(set(source_paths))}},
             "shared": benchmark.audit, "convgru_native_5m": convgru_audit,
             "statistics": stat_audit, "support": support}
    return references, events, audit
