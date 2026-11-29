"""Read-only recalculation of the frozen Route 3 count and space contrasts."""

from collections import defaultdict
import csv
from datetime import date
import hashlib
import json
from math import exp, expm1, fsum, isclose, isfinite, lgamma, log
from pathlib import Path
import random


OUTPUT = Path(__file__).resolve().parent
PROJECTS = OUTPUT.parents[1]
ARCHIVE = PROJECTS / "chazhi_st_event_process/results/v5_end_to_end"
CANONICAL = PROJECTS / "chazhi_st_release_benchmark/cohorts/events.csv"
CANDIDATE = "own_raw_dynamic"
SCOPES = {
    "6306": {"common": (254, 137), "report_assisted": (313, 139)},
    "1208": {"common": (120, 105), "zero_stress_57": (57, 0), "zero_stress_56": (56, 0)},
}
REFERENCES = {
    "6306": ("T_D2_refit_HM", "ConvGRU_two_band_HM", "ConvGRU_four_band_HM", "mix_fs_stat"),
    "1208": ("XYZ_MS_HM", "fixed_AB_KDE_HM", "ConvGRU_two_band_HM", "recent_shift_stat"),
}
IDENTITY = ("source_row", "ix", "iy", "iz", "energy_j", "voxel_volume_m3")
COUNT_METRICS = ("count_nll", "absolute_error", "brier_ge1", "brier_ge2", "joint_nll")
SPACE_METRICS = ("mass_nll", "density_nll", "hit_1", "hit_2p5")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def same(a, b):
    return isclose(float(a), float(b), rel_tol=0, abs_tol=2e-8)


def add_key(index, key, value):
    require(key not in index, f"Repeated key {key}")
    index[key] = value


def read_site(site, targets, sources):
    folder = ARCHIVE / site
    audit_path = folder / "score_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8-sig"))
    for filename, expected in audit["forecast_exports_sha256"].items():
        require(digest(folder / filename) == expected, f"Frozen forecast checksum mismatch {site}/{filename}")
    source_files = ("all_daily.csv", "event_scores.csv", "window_audit.csv", "score_audit.json")
    for filename in source_files:
        path = folder / filename
        sources[path.relative_to(PROJECTS).as_posix()] = digest(path)

    forecasts = defaultdict(dict)
    for row in read_csv(folder / "all_daily.csv"):
        require(row["site"] == site, f"Wrong daily site {row}")
        if row["cohort"] in SCOPES[site]:
            add_key(forecasts[row["cohort"], row["method"]], row["date"], row)
    spatial = defaultdict(dict)
    for row in read_csv(folder / "event_scores.csv"):
        require(row["site"] == site, f"Wrong event site {row}")
        key = (row["date"], row["event_id"])
        expected = targets[site, *key]
        require(row["event_id"] and all(row[field] == expected[field] for field in IDENTITY[:-2]),
                f"Event catalogue mismatch {key}")
        require(same(row["energy_j"], expected["energy_j"]) and float(row["energy_j"]) >= 10000,
                f"Energy mismatch {key}")
        volume = float(row["voxel_volume_m3"])
        require(volume > 0 and same(row["density_nll"], float(row["mass_nll"]) + log(volume)),
                f"Density/mass conversion mismatch {key}")
        require(float(row["mass_nll"]) >= 0, f"Invalid voxel probability {key}")
        for suffix, requested in (("1", 0.01), ("2p5", 0.025)):
            hit = row[f"hit_{suffix}"]
            realized = row[f"realized_{suffix}"]
            if hit != "":
                excess = float(realized) - requested
                in_bounds = -1e-12 <= excess < 2e-6 if site == "6306" else -2e-6 < excess <= 1e-12
                require(hit in {"0", "1"} and in_bounds,
                        f"Unexpected coverage convention {key}")
            else:
                require(realized == "", f"Unexpected partial coverage data {key}")
        add_key(spatial[row["cohort"], row["method"]], key, row)

    windows = {row["date"]: row for row in read_csv(folder / "window_audit.csv")}
    for (scope, model), dates in forecasts.items():
        canonical_dates = forecasts[scope, CANDIDATE]
        require(dates.keys() == canonical_dates.keys(), f"Date support mismatch {site}/{scope}/{model}")
        expected_days, expected_events = SCOPES[site][scope]
        require(len(dates) == expected_days, f"Date count mismatch {site}/{scope}/{model}")
        events_by_day = defaultdict(list)
        for key, row in spatial[scope, model].items():
            require(key[0] in dates, f"Event without daily target {key}")
            require(all(same(row[field], spatial[scope, CANDIDATE][key][field]) for field in IDENTITY),
                    f"Candidate and reference event identity mismatch {key}")
            events_by_day[key[0]].append(row)
        if events_by_day:
            require(spatial[scope, model].keys() == spatial[scope, CANDIDATE].keys(),
                    f"Event key support mismatch {site}/{scope}/{model}")
        event_total = 0
        for when, row in dates.items():
            n = int(row["n_cd"])
            mu = float(row["mu_cd"])
            require(isfinite(mu) and mu > 0 and n >= 0, f"Invalid count forecast {site}/{scope}/{model}/{when}")
            require(n == int(canonical_dates[when]["n_cd"]) == int(windows[when]["known_cd_for_scoring"]),
                    f"Target disagrees with date audit {site}/{scope}/{model}/{when}")
            event_total += n
            count = mu - n * log(mu) + lgamma(n + 1)
            require(same(row["count_nll"], count), f"Poisson score mismatch {site}/{scope}/{model}/{when}")
            row["count_nll"] = count
            row["absolute_error"] = abs(mu - n)
            p1 = -expm1(-mu)
            p2 = p1 - mu * exp(-mu)
            require(same(row["brier_ge1"], (p1 - (n >= 1)) ** 2) and same(row["brier_ge2"], (p2 - (n >= 2)) ** 2),
                    f"Brier mismatch {site}/{scope}/{model}/{when}")
            if events_by_day:
                require(n == len(events_by_day[when]), f"Event list differs from count {site}/{scope}/{model}/{when}")
                by_voxel = defaultdict(int)
                for item in events_by_day[when]:
                    by_voxel[tuple(item[axis] for axis in ("ix", "iy", "iz"))] += 1
                factorial = fsum(lgamma(value + 1) for value in by_voxel.values()) - lgamma(n + 1)
                mass = fsum(float(item["mass_nll"]) for item in events_by_day[when])
                require(same(row["spatial_nll_sum"], mass) and same(row["factorial_correction"], factorial)
                        and same(row["joint_nll"], count + mass + factorial),
                        f"Voxel/total decomposition mismatch {site}/{scope}/{model}/{when}")
        require(event_total == expected_events, f"Wrong total event count {site}/{scope}/{model}")
    return forecasts, spatial


def quantile(ordered, probability):
    location = (len(ordered) - 1) * probability
    lower = int(location)
    return ordered[lower] + (location - lower) * (ordered[lower + 1] - ordered[lower])


def paired_intervals(dates, deltas):
    origin = date.fromisoformat(min(dates))
    for mode in ("14_day", "calendar_month"):
        groups = defaultdict(list)
        for when, delta in zip(dates, deltas, strict=True):
            key = when[:7] if mode == "calendar_month" else (date.fromisoformat(when) - origin).days // 14
            groups[key].append(delta)
        blocks = [(fsum(values), len(values)) for values in groups.values()]
        if mode == "calendar_month" and len(blocks) < 4:
            yield mode, len(blocks), None, None
            continue
        rng = random.Random(20261123)
        means = []
        for _ in range(5000):
            sample = rng.choices(blocks, k=len(blocks))
            means.append(fsum(v for v, _ in sample) / sum(n for _, n in sample))
        means.sort()
        yield mode, len(blocks), quantile(means, 0.025), quantile(means, 0.975)


def values(rows, metric, keys):
    if any(rows[key][metric] == "" for key in keys):
        return None
    return [float(rows[key][metric]) for key in keys]


def compare(site, scope, data, metrics, references, out_rows):
    candidate = data[scope, CANDIDATE]
    keys = sorted(candidate)
    if not keys:
        return
    for method in references:
        reference = data[scope, method]
        if not reference:
            continue
        require(candidate.keys() == reference.keys(), f"Incomplete pairing {site}/{scope}/{method}")
        for metric in metrics:
            ca, re = values(candidate, metric, keys), values(reference, metric, keys)
            if ca is None or re is None:
                out_rows.append({"site": site, "scope": scope, "reference": method, "metric": metric,
                                 "n": 0, "candidate": None, "baseline": None, "delta": None, "block": "unavailable",
                                 "n_blocks": None, "lo95": None, "hi95": None})
                continue
            deltas = [a - b for a, b in zip(ca, re, strict=True)]
            dates = [key[0] if isinstance(key, tuple) else key for key in keys]
            for block, number, lower, upper in paired_intervals(dates, deltas):
                out_rows.append({"site": site, "scope": scope, "reference": method, "metric": metric,
                                 "n": len(keys), "candidate": fsum(ca) / len(keys), "baseline": fsum(re) / len(keys),
                                 "delta": fsum(deltas) / len(keys), "block": block, "n_blocks": number,
                                 "lo95": lower, "hi95": upper})


def summarize(site, forecasts, spatial, out_rows):
    for (scope, method), rows in sorted(forecasts.items()):
        items = list(rows.values())
        scores = list(spatial[scope, method].values())
        mass = [float(row["mass_nll"]) for row in scores]
        hits = {}
        for name in SPACE_METRICS[2:]:
            hits[name] = sum(int(row[name]) for row in scores) if scores and all(row[name] != "" for row in scores) else None
        out_rows.append({"site": site, "scope": scope, "method": method, "N_date": len(items),
                         "N_cd": sum(int(row["n_cd"]) for row in items),
                         "expected_total": fsum(float(row["mu_cd"]) for row in items),
                         "count_nll": fsum(row["count_nll"] for row in items) / len(items),
                         "MAE": fsum(row["absolute_error"] for row in items) / len(items),
                         "space_mass_nll": fsum(mass) / len(mass) if mass else None, **hits})


def main():
    targets = {}
    for row in read_csv(CANONICAL):
        if row["is_cd"] == "1":
            add_key(targets, (row["site"], row["date"], row["event_id"]), row)
    sources = {CANONICAL.relative_to(PROJECTS).as_posix(): digest(CANONICAL)}
    pairs, summaries = [], []
    for site, scopes in SCOPES.items():
        forecasts, spatial = read_site(site, targets, sources)
        for scope in scopes:
            refs = REFERENCES[site] if scope in {"common", "report_assisted"} else (
                "own_history9", "own_advance_recent", "own_unscaled",
            )
            compare(site, scope, forecasts, COUNT_METRICS, refs, pairs)
            if scope in {"common", "report_assisted"}:
                compare(site, scope, spatial, SPACE_METRICS, refs, pairs)
        summarize(site, forecasts, spatial, summaries)
    write_csv(OUTPUT / "paired_metrics.csv", pairs)
    write_csv(OUTPUT / "cohort_model_metrics.csv", summaries)
    (OUTPUT / "source_audit.json").write_text(json.dumps({"sources_sha256": sources, "support": SCOPES,
                                                        "bootstrap_draws": 5000}, indent=2), encoding="utf-8")
    print(f"Validated frozen forecasts, {len(summaries)} method/cohort summaries, {len(pairs)} paired rows.")


if __name__ == "__main__":
    main()
