"""Read and audit released common-rate benchmarks without recomputing networks."""

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


PROJECTS = Path(__file__).resolve().parents[3]
RELEASE = PROJECTS / "chazhi_st_release_benchmark"
PILOT_1208 = PROJECTS / "chazhi_1208_new6"
BUDGETS = (0.01, 0.025, 0.05)
KDE_1208 = "KDE_AB_40_5"
T_6306 = "T_D2_refit"
T_1208 = "XYZ_MS"


@dataclass(frozen=True)
class Benchmark:
    rates: dict
    expected_counts: dict
    events: dict
    daily: dict
    extended_rates: dict
    extended_expected_counts: dict
    audit: dict


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def _unique(index, key, value):
    if key in index:
        raise ValueError(f"Duplicate benchmark key {key}")
    index[key] = value


def _agree(got, expected, call):
    if not math.isclose(got, expected, rel_tol=0, abs_tol=2e-10):
        raise ValueError(f"Benchmark mismatch at {call}: {got} versus {expected}")


def _event_index(site, archive):
    expected = {}
    days = Counter()
    for label, tick, energy, voxel in zip(site.event_ids, site.times, site.energy_j, site.voxels, strict=True):
        index = int(tick)
        day = site.dates[index].isoformat()
        if energy >= 1e4:
            days[day] += 1
            if site.split[index] in ("validation", "evaluation"):
                expected[day, str(label)] = tuple(map(int, voxel))
    catalog = {}
    for row in _rows(archive):
        if row["site"] != site.name or row["split"] not in ("validation", "evaluation") or row["is_cd"] != "1":
            continue
        key = (row["date"], row["event_id"])
        candidate = tuple(int(row[f"i{axis}"]) for axis in "xyz")
        if expected.get(key) != candidate:
            raise ValueError(f"Released event key or voxel does not match the frozen catalog: {key}")
        _unique(catalog, key, {"voxel": candidate, "source_row": int(row["source_row"]), "split": row["split"]})
    if catalog.keys() != expected.keys():
        raise ValueError(f"Different released catalog targets for {site.name}")
    return catalog, days


def _volume(site, voxel):
    return math.prod(float(edge[index + 1] - edge[index]) for edge, index in zip(site.edges, voxel, strict=True))


def _event_record(site, catalog, row, mass, density):
    key = (row["date"], row["event_id"])
    canonical = catalog[key]
    voxel = tuple(int(row[f"i{axis}"]) for axis in "xyz")
    if (canonical["source_row"], canonical["split"], canonical["voxel"]) != (int(row["source_row"]), row["split"], voxel):
        raise ValueError(f"Archived score identifies a different event or voxel: {key}")
    volume = _volume(site, voxel)
    _agree(mass + math.log(volume), density, key)
    return key, {**canonical, "mass_nll": mass, "density_nll": density, "volume_m3": volume,
                 "hits": {}, "realized": {}}


def _event_groups(scores):
    days = defaultdict(list)
    for (day, _), record in scores.items():
        days[day].append(record)
    return days


def _daily_check(row, records, expected, key):
    n, mu = row["n_cd"], row["mu_cd"]
    if n != expected or n != len(records) or not math.isfinite(mu) or mu <= 0:
        raise ValueError(f"Wrong daily count, support, or rate at {key}")
    space = math.fsum(record["mass_nll"] for record in records)
    groups = Counter(record["voxel"] for record in records)
    correction = math.fsum(math.lgamma(c + 1) for c in groups.values()) - math.lgamma(n + 1)
    count = mu - n * math.log(mu) + math.lgamma(n + 1)
    _agree(row["spatial_mass_nll"], space, key)
    _agree(row["count_nll"], count, key)
    _agree(row["factorial_correction"], correction, key)
    _agree(row["joint_nll"], space + count + correction, key)


def _6306(site, catalog, days, primary_dates, paths):
    event_path = RELEASE / "t_6306/event_scores.csv"
    joint_path = RELEASE / "t_6306/joint_daily.csv"
    hm_path = RELEASE / "hm_6306/daily.csv"
    paths.extend((event_path, joint_path, hm_path, RELEASE / "t_6306/protocol.json", RELEASE / "hm_6306/protocol.json"))
    events = {}
    for row in _rows(event_path):
        if (row["method"], row["view"], row["seed"]) != (T_6306, "XYZ", "mean_p"):
            continue
        budget = float(row["budget"])
        if budget not in BUDGETS:
            continue
        mass, density = float(row["mass_nll"]), float(row["density_nll"])
        key, entry = _event_record(site, catalog, row, mass, density)
        _agree(math.exp(-mass), float(row["mass"]), key)
        event = events.setdefault(key, entry)
        _agree(event["mass_nll"], mass, key)
        actual = float(row["realized_budget"])
        if not budget - 1e-12 <= actual <= budget + 125 / site.meta["volume_m3"] + 1e-12:
            raise ValueError(f"Archive's 6306 first-crossing budget is invalid: {key}/{budget}")
        _unique(event["hits"], budget, int(row["hit"]))
        _unique(event["realized"], budget, actual)
    if events.keys() != catalog.keys() or any(set(row["hits"]) != set(BUDGETS) for row in events.values()):
        raise ValueError("The 6306 ensemble mass and hit archive is incomplete")
    by_day = _event_groups(events)
    daily = {}
    hm = {}
    for row in _rows(hm_path):
        if (row["arm"], row["form"], row["seed"], row["split"]) == ("hm_d2_refit", "calibrated", "mean_mu", "evaluation"):
            day = row["date"]
            n = int(row["observed_cd"])
            mu = float(row["mu"])
            if n != days[day] or not math.isfinite(mu) or mu <= 0:
                raise ValueError(f"The extended archived D−2 HM rate has mismatched target on {day}")
            _unique(hm, day, (mu, n))
    for row in _rows(joint_path):
        if (row["count_method"], row["count_seed"], row["spatial_method"], row["spatial_seed"]) != (
                "hm_d2_refit", "mean_mu", T_6306, "mean_p"):
            continue
        day = row["date"]
        n, mu = int(row["observed_cd"]), float(row["mu"])
        spatial, count, joint = [float(row[key]) for key in ("spatial_mass_nll", "count_nll", "joint_nll")]
        correction = joint - spatial - count
        clean = {"split": "evaluation", "n_cd": n, "mu_cd": mu, "spatial_mass_nll": spatial,
                 "count_nll": count, "factorial_correction": correction, "joint_nll": joint}
        _daily_check(clean, by_day[day], days[day], (T_6306, day))
        if hm[day] != (mu, n):
            raise ValueError(f"6306 joint means and extended mean HM archive differ: {day}")
        _unique(daily, day, clean)
    if daily.keys() != primary_dates:
        raise ValueError("The 6306 strict joint benchmark dates differ from the frozen strict cohort")
    return {T_6306: events}, {T_6306: daily}, T_6306, hm, {
        "primary_rate": "t_6306/joint_daily.csv, hm_d2_refit, mean_mu, calibrated; T_D2_refit, mean_p",
        "extended_rate": "hm_6306/daily.csv, hm_d2_refit/calibrated/mean_mu; identical on all strict dates",
        "tight_budget_rule": "density; ZYX C-flat ties; include first crossing cell; true 0.93 m tail Z voxel",
    }


def _1208(site, catalog, days, primary_dates, paths):
    directory = RELEASE / "reference_1208"
    event_path = directory / "event_masses.csv"
    joint_path = directory / "ensemble_daily.csv"
    manifest_path = directory / "archive_manifest.json"
    kde_metrics = PILOT_1208 / "results/new6_kde_matched_ablation_v1/event_metrics.csv"
    budget_code = PILOT_1208 / "src/spatial_pilot_metrics.py"
    paths.extend((event_path, joint_path, manifest_path, kde_metrics, budget_code))
    manifest = _json(manifest_path)
    for path in (event_path, joint_path):
        if _digest(path) != manifest["output_sha256"][path.name]:
            raise ValueError(f"1208 archive content changed: {path.name}")
    for path in (kde_metrics, budget_code):
        rel = path.relative_to(PILOT_1208).as_posix()
        if path == kde_metrics and _digest(path) != manifest["source_sha256"][path.relative_to(PROJECTS).as_posix()]:
            raise ValueError("1208 fixed KDE score archive changed")
        if path == budget_code:
            kde_protocol = kde_metrics.with_name("protocol.json")
            if _digest(path) != _json(kde_protocol)["source_hashes"][rel]:
                raise ValueError("1208 KDE volume scorer changed")
            paths.append(kde_protocol)
    volume = float(manifest["cell_volume_m3"])
    total_cells = math.prod(len(edge) - 1 for edge in site.edges)
    if not all(math.isclose(float(edge[-1] - edge[0]), 5 * (len(edge) - 1)) for edge in site.edges) or volume != 125:
        raise ValueError("Expected uniform 5 m 1208 cells")
    evaluation_dates = primary_dates
    validation_dates = {day.isoformat() for i, day in enumerate(site.dates) if site.split[i] == "validation" and site.primary[i]}
    paired_dates = evaluation_dates | validation_dates
    eligible = {key for key in catalog if key[0] in paired_dates}
    events = {T_1208: {}, KDE_1208: {}}
    for row in _rows(event_path):
        arm = row["spatial_arm"]
        if arm not in events:
            continue
        mass = float(row["ensemble_voxel_mass_nll"])
        key, event = _event_record(site, catalog, row, mass, mass + math.log(volume))
        _unique(events[arm], key, event)
    if any(arm.keys() != eligible for arm in events.values()):
        raise ValueError("1208 archived event score keys do not match the frozen cohort")

    budget_columns = dict(zip(BUDGETS, ("hit_1", "hit_2_5", "hit_5"), strict=True))
    seen = set()
    for row in _rows(kde_metrics):
        if (row["arm"], row["seed"], row["view"]) != ("KDE", "baseline", "XYZ"):
            continue
        key = (row["date"], row["event_id"])
        if key in seen:
            raise ValueError(f"Duplicate 1208 fixed KDE tight score: {key}")
        seen.add(key)
        event = events[KDE_1208][key]
        if (int(row["source_row"]), row["split"]) != (event["source_row"], event["split"]):
            raise ValueError(f"Wrong event for 1208 KDE tight score: {key}")
        _agree(float(row["density_nll"]), event["density_nll"], key)
        for budget, column in budget_columns.items():
            if row[column] not in ("True", "False"):
                raise ValueError(f"Invalid tight hit: {key}/{column}")
            event["hits"][budget] = int(row[column] == "True")
            event["realized"][budget] = math.floor(total_cells * budget) / total_cells
    if seen != eligible:
        raise ValueError("1208 fixed KDE tight budget scores are incomplete")

    daily = {arm: {} for arm in events}
    event_days = {arm: _event_groups(records) for arm, records in events.items()}
    for row in _rows(joint_path):
        arm, day = row["spatial_arm"], row["date"]
        if arm not in daily or row["member"] != "ensemble":
            continue
        clean = {"split": row["split"], "n_cd": int(row["n_cd"]), "mu_cd": float(row["mu_cd"]),
                 "spatial_mass_nll": float(row["spatial_mass_nll"]), "count_nll": float(row["count_poisson_nll"]),
                 "factorial_correction": float(row["factorial_correction"]), "joint_nll": float(row["joint_voxel_poisson_nll"])}
        _daily_check(clean, event_days[arm][day], days[day], (arm, day))
        _unique(daily[arm], day, clean)
    if any(arm.keys() != paired_dates for arm in daily.values()):
        raise ValueError("1208 archived joint days do not match the frozen cohort")
    hm = {}
    for day in paired_dates:
        neural, kde = daily[T_1208][day], daily[KDE_1208][day]
        if any(neural[key] != kde[key] for key in ("mu_cd", "n_cd", "split", "count_nll", "factorial_correction")):
            raise ValueError(f"The 1208 XYZ_MS and fixed KDE do not share counts: {day}")
        hm[day] = (neural["mu_cd"], neural["n_cd"])
    return events, daily, T_1208, hm, {
        "primary_rate": "reference_1208/ensemble_daily.csv, mean HM; XYZ_MS and KDE_AB_40_5 share rate and cohort",
        "tight_budget_rule": "fixed KDE uses floor(number of cells * fraction); ZYX C-flat ties; all cells 125 m³",
        "tight_fields_unavailable": "XYZ_MS archive stores true event cell ensemble mass without complete joint density/rank; hit is intentionally missing",
    }


def load_benchmark(site):
    """Return evaluated count rates and canonical archived fields for a frozen catalog Site.

    Date keys use ISO strings. Event keys are (date, event_id), voxel order XYZ.
    Event records provide mass_nll, density_nll, hits and realized (float budgets).
    The count-rate extension for 6306 is the same calibrated HM on the saved
    383-date release calendar. Primary rates always come from joint archives.
    """
    if isinstance(site, str):
        from catalog import load_site
        site = load_site(site)
    if site.name not in ("6306", "1208"):
        raise ValueError(f"No benchmark for {site.name}")
    cohort_events = RELEASE / "cohorts/events.csv"
    paths = [cohort_events]
    catalog, days = _event_index(site, cohort_events)
    cohort = site.strict if site.name == "6306" else site.primary
    primary_dates = {day.isoformat() for i, day in enumerate(site.dates) if site.split[i] == "evaluation" and cohort[i]}
    loader = _6306 if site.name == "6306" else _1208
    events, daily, anchor, extra, audit = loader(site, catalog, days, primary_dates, paths)
    main = daily[anchor]
    rates = {day: main[day]["mu_cd"] for day in sorted(primary_dates)}
    targets = {day: main[day]["n_cd"] for day in rates}
    audit.update({
        "primary_days": len(rates), "primary_events": sum(targets.values()), "extended_days": len(extra),
        "event_keys": {name: dict(Counter(row["split"] for row in arm.values())) for name, arm in events.items()},
        "source_sha256": {path.relative_to(PROJECTS).as_posix(): _digest(path) for path in sorted(set(paths))},
    })
    return Benchmark(rates, targets, events, daily, {day: row[0] for day, row in extra.items()},
                     {day: row[1] for day, row in extra.items()}, audit)
