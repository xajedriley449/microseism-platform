"""Reconstruct aligned 5 m neural forecasts for the thesis decision from frozen archives."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent
ROOT = BENCHMARK.parent
ENERGY = ROOT / "chazhi_st_encoder_comparison/results/paired_v4_energy_groups/1208_5m"
OLD_1208 = BENCHMARK / "reference_1208"
T_6306 = BENCHMARK / "t_6306"
HM_6306 = BENCHMARK / "hm_6306/daily.csv"
ASSISTED = BENCHMARK / "report_assisted_6306/evaluation_days.csv"
CAT_DAYS = BENCHMARK / "cohorts/days.csv"
CAT_EVENTS = BENCHMARK / "cohorts/events.csv"
OLD_SYSTEMS = ("XYZ", "XYZ_M", "XYZ_MS")
NEW_SYSTEMS = {"two_band": "ConvGRU_two_band", "four_band": "ConvGRU_four_band"}
BUDGETS = (0.01, 0.025, 0.05, 0.10)
SOURCE_FILES = (
    HERE / "protocol.json", Path(__file__), CAT_DAYS, CAT_EVENTS, ASSISTED,
    T_6306 / "event_scores.csv", T_6306 / "joint_daily.csv", T_6306 / "protocol.json", T_6306 / "completion.json", HM_6306,
    OLD_1208 / "ensemble_daily.csv", OLD_1208 / "event_masses.csv", OLD_1208 / "paired_dates.csv",
    OLD_1208 / "archive_manifest.json", ENERGY / "event_scores.csv", ENERGY / "score_audit.json",
    ENERGY / "selection.json", ENERGY / "scoring_lock.json", ENERGY / "protocol.md",
)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(256 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def put(table, key, value):
    if key in table:
        raise ValueError(f"Duplicate key: {key}")
    table[key] = value


def close(left, right, where):
    if not math.isclose(left, right, rel_tol=0, abs_tol=2e-9):
        raise ValueError(f"Score mismatch at {where}: {left} versus {right}")


def save_json(name, value, *, frozen=False):
    path = HERE / name
    encoded = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if frozen and path.exists() and path.read_text(encoding="utf-8") != encoded:
        raise ValueError(f"Frozen record changed: {name}")
    path.write_text(encoded, encoding="utf-8")


def save_csv(name, result):
    if not result:
        raise ValueError(f"No rows for {name}")
    with (HERE / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def event_key(row):
    return row["date"], row["event_id"]


def axes(row):
    return tuple(int(row[f"i{axis}"]) for axis in "xyz")


def validate_event(row, catalogue):
    key = event_key(row)
    origin = catalogue[key]
    if (row["split"], int(row["source_row"]), axes(row)) != (origin["split"], int(origin["source_row"]), axes(origin)):
        raise ValueError(f"Different source event or XYZ voxel at {key}")
    return origin


def archive_integrity():
    manifest = json.loads((OLD_1208 / "archive_manifest.json").read_text(encoding="utf-8"))
    for name in ("ensemble_daily.csv", "event_masses.csv", "paired_dates.csv"):
        if sha(OLD_1208 / name) != manifest["output_sha256"][name]:
            raise ValueError(f"Historical 1208 archive changed: {name}")
    score = json.loads((ENERGY / "score_audit.json").read_text(encoding="utf-8"))
    if sha(ENERGY / "selection.json") != score["selection_sha256"]:
        raise ValueError("1208 ConvGRU selection is no longer identical to scoring reference")
    if sha(ENERGY / "scoring_lock.json") != score["score_lock_sha256"]:
        raise ValueError("1208 streaming scoring lock changed")
    for name, digest in score["per_day_event_receipts_sha256"].items():
        if sha(ENERGY / name) != digest:
            raise ValueError(f"Original ConvGRU scoring receipt changed: {name}")
    t_completion = json.loads((T_6306 / "completion.json").read_text(encoding="utf-8"))
    if not t_completion["completed"] or not t_completion["source_hashes_unchanged"]:
        raise ValueError("6306 exact refit completion not certified")
    return len(score["per_day_event_receipts_sha256"])


def match_stream_receipts():
    methods = set(NEW_SYSTEMS) | {f"{arm}_seed{seed}" for arm in NEW_SYSTEMS for seed in (42, 43, 44)}
    score = json.loads((ENERGY / "score_audit.json").read_text(encoding="utf-8"))
    merged, original = {}, {}
    for row in rows(ENERGY / "event_scores.csv"):
        if row["method"] in methods:
            put(merged, (*event_key(row), row["method"]), row)
    for name in score["per_day_event_receipts_sha256"]:
        for row in rows(ENERGY / name):
            if row["method"] in methods:
                put(original, (*event_key(row), row["method"]), row)
    if merged != original or len(original) != 1288:
        raise ValueError("Consolidated 1208 ConvGRU records differ from locked raw streaming receipts")
    return len(original)


def event_record(row, origin, method, mass_nll, volume, budget_rule, hits):
    if not math.isfinite(mass_nll) or mass_nll < 0 or volume <= 0:
        raise ValueError(f"Invalid voxel mass or cell volume: {event_key(row)}")
    x, y, z = axes(row)
    return {
        "site": origin["site"], "split": row["split"], "method": method, "date": row["date"],
        "event_id": row["event_id"], "source_row": int(row["source_row"]), "energy_j": float(origin["energy_j"]),
        "ix": x, "iy": y, "iz": z, "volume_m3": volume, "mass_nll": mass_nll,
        "density_nll": mass_nll + math.log(volume), "budget_rule": budget_rule,
        **{f"hit_{budget:g}": hits.get(budget, ("", ""))[0] for budget in BUDGETS},
        **{f"realized_{budget:g}": hits.get(budget, ("", ""))[1] for budget in BUDGETS},
    }


def events_1208(split, catalogue, expected):
    scores = {arm: {} for arm in (*OLD_SYSTEMS, *NEW_SYSTEMS.values())}
    for row in rows(OLD_1208 / "event_masses.csv"):
        if row["split"] != split or row["spatial_arm"] not in OLD_SYSTEMS:
            continue
        key = event_key(row)
        origin = validate_event(row, catalogue)
        seed_mean = math.fsum(math.exp(-float(row[f"seed{seed}_voxel_mass_nll"])) for seed in (42, 43, 44)) / 3
        mass = float(row["ensemble_voxel_mass_nll"])
        close(mass, -math.log(seed_mean), key)
        arm = row["spatial_arm"]
        put(scores[arm], key, event_record(row, origin, arm, mass, 125.0, "No ensemble whole-field rank archived", {}))
    replay = set()
    convgru_seeds = defaultdict(dict)
    for row in rows(ENERGY / "event_scores.csv"):
        if row["split"] != split:
            continue
        arm = row["method"]
        if arm not in NEW_SYSTEMS and arm != "history_frozen_xyz_ms_cnn" and "_seed" not in arm:
            continue
        key = event_key(row)
        origin = validate_event(row, catalogue)
        close(float(row["volume_m3"]), 125.0, key)
        mass = float(row["density_nll"]) - math.log(125.0)
        if arm == "history_frozen_xyz_ms_cnn":
            close(mass, scores["XYZ_MS"][key]["mass_nll"], key)
            replay.add(key)
            continue
        if "_seed" in arm:
            label, seed = arm.split("_seed")
            if label in NEW_SYSTEMS and seed in ("42", "43", "44"):
                put(convgru_seeds[(NEW_SYSTEMS[label], key)], seed, mass)
            continue
        hits = {}
        cells = 149 * 149 * 693
        for budget, column in zip(BUDGETS, ("hit_1", "hit_2.5", "hit_5", "hit_10"), strict=True):
            flag = row[column]
            if flag:
                if flag not in ("True", "False"):
                    raise ValueError(f"Unexpected hit label: {key}: {flag}")
                hits[budget] = (int(flag == "True"), math.floor(budget * cells) / cells)
        method = NEW_SYSTEMS[arm]
        put(scores[method], key, event_record(row, origin, method, mass, 125.0, "Complete voxels within cap", hits))
    if replay != expected or any(table.keys() != expected for table in scores.values()):
        raise ValueError(f"1208 spatial candidates disagree on {split} event support")
    for arm in NEW_SYSTEMS.values():
        for key, record in scores[arm].items():
            seeds = convgru_seeds[(arm, key)]
            if set(seeds) != {"42", "43", "44"}:
                raise ValueError(f"Three source seeds missing from {arm}, {key}")
            mean_mass = math.fsum(math.exp(-value) for value in seeds.values()) / 3
            close(record["mass_nll"], -math.log(mean_mass), key)
    return scores


def events_6306(catalogue):
    source = defaultdict(dict)
    for row in rows(T_6306 / "event_scores.csv"):
        if (row["method"], row["view"], row["seed"], row["split"]) != ("T_D2_refit", "XYZ", "mean_p", "evaluation"):
            continue
        key = event_key(row)
        origin = validate_event(row, catalogue)
        mass = float(row["mass_nll"])
        close(math.exp(-mass), float(row["mass"]), key)
        vol = 25 * (0.93 if int(row["iz"]) == 74 else 5.0)
        close(mass + math.log(vol), float(row["density_nll"]), key)
        budget = float(row["budget"])
        if budget in BUDGETS:
            put(source[key], budget, (row, origin, mass, vol))
    result = {}
    for key, budgets in source.items():
        if budgets.keys() != set(BUDGETS):
            raise ValueError(f"Incomplete 6306 XYZ event budget archive at {key}")
        row, origin, mass, vol = budgets[BUDGETS[0]]
        hits = {}
        for budget, (item, _, other, _) in budgets.items():
            close(mass, other, key)
            hits[budget] = (int(item["hit"]), float(item["realized_budget"]))
        result[key] = event_record(row, origin, "T_D2_refit", mass, vol, "Include first crossing cell", hits)
    return result


def day_score(site, cohort, split, method, date, n, mu, earthquakes, selected):
    if n != len(earthquakes) or not math.isfinite(mu) or mu <= 0:
        raise ValueError(f"Unknown day target or invalid mean: {site} {date} {method}")
    voxels = Counter((event["ix"], event["iy"], event["iz"]) for event in earthquakes)
    p_any = -math.expm1(-mu)
    p_multi = max(0.0, p_any - mu * math.exp(-mu))
    space = math.fsum(event["mass_nll"] for event in earthquakes)
    lfact = math.lgamma(n + 1)
    count = mu - n * math.log(mu) + lfact
    correction = math.fsum(math.lgamma(number + 1) for number in voxels.values()) - lfact
    return {"site": site, "cohort": cohort, "split": split, "method": method, "is_selected_neural": int(selected),
            "date": date, "n_cd": n, "mu_cd": mu, "count_nll": count, "spatial_mass_nll": space,
            "factorial_correction": correction, "joint_nll": count + space + correction,
            "p_ge1": p_any, "p_ge2": p_multi, "brier_ge1": (p_any - int(n >= 1)) ** 2,
            "brier_ge2": (p_multi - int(n >= 2)) ** 2}


def daily_scores(site, cohort, split, means, events, selected):
    by_method_day = defaultdict(list)
    for event in events:
        if event["date"] in means:
            by_method_day[event["method"], event["date"]].append(event)
    methods = sorted({event["method"] for event in events})
    return [day_score(site, cohort, split, method, d, n, mu, by_method_day[method, d], method == selected)
            for method in methods for d, (n, mu) in sorted(means.items())]


def build_1208(catalogue, calendar):
    eligible = {key[1]: row for key, row in calendar.items() if key[0] == "1208"
                and row["split"] in ("validation", "evaluation") and row["event_process_primary"] == "1"}
    validation_keys = {key for key, r in catalogue.items() if key[0] in eligible and r["split"] == "validation"}
    valid = events_1208("validation", catalogue, validation_keys)
    ordered = (*OLD_SYSTEMS, *NEW_SYSTEMS.values())
    scores = {arm: math.fsum(row["density_nll"] for row in valid[arm].values()) / len(validation_keys) for arm in ordered}
    selected = min(ordered, key=scores.get)
    save_json("validation_selection_1208.json", {"cohort_days": 31, "paired_events": len(validation_keys),
              "xyz_density_nll_by_arm": scores, "selected": selected,
              "selection_rule": "Lowest XYZ density NLL on common March validation events only"}, frozen=True)

    eval_keys = {key for key, r in catalogue.items() if key[0] in eligible and r["split"] == "evaluation"}
    evaluation = events_1208("evaluation", catalogue, eval_keys)
    mean_rates = {}
    archived = {}
    for row in rows(OLD_1208 / "ensemble_daily.csv"):
        arm, day = row["spatial_arm"], row["date"]
        if arm not in OLD_SYSTEMS or row["member"] != "ensemble":
            continue
        reference = eligible[day]
        n, mu = int(row["n_cd"]), float(row["mu_cd"])
        if n != int(reference["target_cd_count"]) or row["split"] != reference["split"]:
            raise ValueError(f"Frozen 1208 SOS target or split differs: {day}")
        if mean_rates.setdefault(day, (n, mu)) != (n, mu):
            raise ValueError(f"Different rate across 1208 spatial arms: {day}")
        put(archived, (arm, day), row)
    if mean_rates.keys() != eligible.keys():
        raise ValueError("Frozen 1208 HM and common catalogue support differ")
    events = []
    joint = []
    for split, parts, expected_days, expected_events in (("validation", valid, 31, 56), ("evaluation", evaluation, 120, 105)):
        means = {d: mean_rates[d] for d, row in eligible.items() if row["split"] == split}
        records = [row for arm in parts.values() for row in arm.values()]
        if len(means) != expected_days or sum(n for n, _ in means.values()) != expected_events:
            raise ValueError(f"Frozen 1208 expected support mismatch: {split}")
        events.extend(records)
        joint.extend(daily_scores("1208", "sos_frozen", split, means, records, selected))
    for row in joint:
        previous = archived.get((row["method"], row["date"]))
        if previous:
            for key, source in (("count_nll", "count_poisson_nll"), ("spatial_mass_nll", "spatial_mass_nll"),
                                ("factorial_correction", "factorial_correction"), ("joint_nll", "joint_voxel_poisson_nll")):
                close(row[key], float(previous[source]), (row["method"], row["date"], key))
    return joint, events, selected


def build_6306(catalogue, calendar):
    events = events_6306(catalogue)
    expected = {key for key, origin in catalogue.items() if origin["split"] == "evaluation"}
    if events.keys() != expected or len(events) != 139:
        raise ValueError("Expected all 139 native-grid 6306 evaluation event keys")
    hm = {}
    for row in rows(HM_6306):
        if (row["arm"], row["form"], row["seed"], row["split"]) == ("hm_d2_refit", "calibrated", "mean_mu", "evaluation"):
            put(hm, row["date"], (int(row["observed_cd"]), float(row["mu"])))
    archive = {}
    for row in rows(T_6306 / "joint_daily.csv"):
        if (row["count_method"], row["count_seed"], row["spatial_method"], row["spatial_seed"]) == (
                "hm_d2_refit", "mean_mu", "T_D2_refit", "mean_p"):
            put(archive, row["date"], row)
    strict = {key[1] for key, row in calendar.items() if key[0] == "6306" and row["split"] == "evaluation"
              and row["event_process_strict"] == "1"}
    if archive.keys() != strict or len(strict) != 254:
        raise ValueError("Archived neural/HM joint series does not cover the exact strict set")
    assisted = {}
    for row in rows(ASSISTED):
        if row["eligible_for_coverage_sensitivity"] == "1":
            day, n = row["date"], int(row["observed_cd"])
            if hm[day][0] != n or (row["target_count_basis"] == "raw_report_zero" and n != 0):
                raise ValueError(f"Report-assisted 6306 label differs from HM: {day}")
            put(assisted, day, hm[day])
    if not strict <= assisted.keys() or len(assisted) != 313 or sum(n for n, _ in assisted.values()) != 139:
        raise ValueError("Report-assisted target dates differ from audited 313-day support")
    output = []
    for cohort, means, n_expected in (("strict254", {d: hm[d] for d in strict}, 137), ("report_assisted313", assisted, 139)):
        if sum(n for n, _ in means.values()) != n_expected:
            raise ValueError(f"Wrong observed totals: {cohort}")
        result = daily_scores("6306", cohort, "evaluation", means, list(events.values()), "T_D2_refit")
        for row in result:
            previous = archive.get(row["date"])
            if previous:
                for key, original in (("mu_cd", "mu"), ("n_cd", "observed_cd"), ("count_nll", "count_nll"),
                                      ("spatial_mass_nll", "spatial_mass_nll"), ("joint_nll", "joint_nll")):
                    close(row[key], float(previous[original]), (row["date"], key))
        output.extend(result)
    return output, list(events.values())


def summarize(day_rows):
    groups = defaultdict(list)
    for row in day_rows:
        groups[(row["site"], row["cohort"], row["split"], row["method"], row["is_selected_neural"])].append(row)
    fields = ("mu_cd", "count_nll", "spatial_mass_nll", "joint_nll", "brier_ge1", "brier_ge2")
    return [dict(site=site, cohort=cohort, split=split, method=method, is_selected_neural=selected, days=len(group),
                 events=sum(row["n_cd"] for row in group), **{key: math.fsum(row[key] for row in group) / len(group) for key in fields})
            for (site, cohort, split, method, selected), group in sorted(groups.items())]


def main():
    receipts = archive_integrity()
    calendar = {(r["site"], r["date"]): r for r in rows(CAT_DAYS)}
    catalogue = {site: {} for site in ("6306", "1208")}
    for row in rows(CAT_EVENTS):
        if row["split"] in ("validation", "evaluation") and row["is_cd"] == "1":
            if float(row["energy_j"]) < 10000:
                raise ValueError("Catalogue C+D threshold mismatch")
            put(catalogue[row["site"]], event_key(row), row)
    joint_1208, marks_1208, selected = build_1208(catalogue["1208"], calendar)
    convgru_raw_rows = match_stream_receipts()
    joint_6306, marks_6306 = build_6306(catalogue["6306"], calendar)
    summary = summarize(joint_1208 + joint_6306)
    save_csv("daily_1208.csv", joint_1208)
    save_csv("events_1208.csv", marks_1208)
    save_csv("daily_6306.csv", joint_6306)
    save_csv("events_6306.csv", marks_6306)
    save_csv("summary.csv", summary)
    save_json("audit.json", {"convgru_streamed_day_receipts_verified": receipts,
        "convgru_streamed_event_rows_exact_match": convgru_raw_rows, "source_sha256": {
        str(path.relative_to(ROOT).as_posix()): sha(path) for path in SOURCE_FILES}, "output_sha256": {
            name: sha(HERE / name) for name in ("daily_1208.csv", "events_1208.csv", "daily_6306.csv", "events_6306.csv",
                                               "summary.csv", "validation_selection_1208.json")}})
    print(f"1208 selected {selected}. Wrote {len(joint_1208)} and {len(joint_6306)} paired day-method rows.")


if __name__ == "__main__":
    main()
