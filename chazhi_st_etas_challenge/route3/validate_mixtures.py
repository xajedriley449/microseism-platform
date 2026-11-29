"""Choose a Route 3 mixture by validation NLL, then score it on frozen evaluation keys."""

from collections import Counter, defaultdict
import json
from math import exp, fsum, lgamma, log
from pathlib import Path
import sys

from recompute_route3 import digest, paired_intervals, read_csv, require, same, write_csv


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE.parent / "results"
ROUTE = ROOT / "chazhi_st_event_process"
V5 = ROUTE / "results/v5_end_to_end"
V4 = ROUTE / "results/v4_energy_attribution"
HM_6306 = ROOT / "chazhi_st_release_benchmark/hm_6306/daily.csv"
PAPER_1208 = ROOT / "chazhi_1208_new6/results"
COUNT_1208 = PAPER_1208 / "new6_count_heads_v1/daily_predictions.csv"
SPACE_1208 = PAPER_1208 / "new6_kde_matched_ablation_v1/event_metrics.csv"
WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = {"42", "43", "44"}

sys.path[:0] = [str(V5), str(ROUTE)]
from catalog import load_site
from fit_rates import load_fit


def indexed(rows, keys):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in keys)
        require(key not in result, f"Duplicate archive key {key}")
        result[key] = row
    return result


def volume_mass(density_nll, volume):
    return exp(-float(density_nll)) * volume


def count_nll(mu, observed):
    return mu - observed * log(mu) + lgamma(observed + 1)


def averaged_seeds(rows, keys, compute, identity):
    groups = defaultdict(dict)
    for row in rows:
        key = tuple(row[field] for field in keys)
        require(row["seed"] in SEEDS and row["seed"] not in groups[key], f"Wrong frozen seed {key}")
        groups[key][row["seed"]] = (compute(row), row[identity])
    result = {}
    for key, by_seed in groups.items():
        require(set(by_seed) == SEEDS, f"Missing frozen seed {key}")
        entries = list(by_seed.values())
        require(len({target for _, target in entries}) == 1, f"Different seed identity {key}")
        result[key] = (fsum(value for value, _ in entries) / len(SEEDS), entries[0][1])
    return result


def validation_counts(site):
    catalog = load_site(site)
    forecasts, fit_state, _ = load_fit(catalog)
    validate = set(fit_state["validation_dates"])
    route_mu = {day.isoformat(): float(mu) for day, mu in zip(catalog.dates, forecasts["selected"], strict=True)
                if day.isoformat() in validate}
    if site == "6306":
        anchor = {(row["date"],): (float(row["mu"]), row["observed_cd"]) for row in read_csv(HM_6306)
                  if (row["split"], row["arm"], row["form"], row["seed"]) == (
                      "validation", "hm_d2_refit", "calibrated", "mean_mu") and row["date"] in validate}
    else:
        anchor = averaged_seeds((row for row in read_csv(COUNT_1208)
                                  if row["split"] == "validation" and row["method"] == "H0"),
                                 ("date",), lambda row: float(row["mu"]), "n_cd")
    require({day for day, in anchor} == validate, f"Different count validation date support {site}")
    expected_counts = Counter(catalog.dates[int(tick)].isoformat() for tick, energy in
                              zip(catalog.times, catalog.energy_j, strict=True) if energy >= 1e4)
    rows = []
    for (day,), (base, n) in sorted(anchor.items()):
        observed = int(n)
        require(observed == expected_counts[day], f"Different daily validation target {site}/{day}")
        rows.append((day, observed, base, route_mu[day]))
    observed = sum(row[1] for row in rows)
    require(observed == fit_state["validation_cd_events"], f"Different count validation totals {site}")
    observed_lock = fsum(count_nll(route, n) for _, n, _, route in rows) / len(rows)
    require(same(observed_lock, fit_state["selected"]["validation_nll_scaled"]),
            f"Frozen count validation likelihood mismatch {site}")
    return rows


def validation_space(site):
    raw = read_csv(V4 / site / "event_scores.csv")
    route = indexed((row for row in raw if (row["split"], row["method"]) == ("validation", "raw_dynamic")),
                    ("date", "event_id"))
    if site == "6306":
        selected = (row for row in raw if (row["split"], row["method"]) == ("validation", "T_D2_refit"))
        base = {key: (float(row["mass"]), row["source_row"]) for key, row in
                indexed(selected, ("date", "event_id")).items()}
    else:
        selected = (row for row in read_csv(SPACE_1208) if (row["split"], row["arm"], row["view"]) == (
            "validation", "XYZ", "XYZ"))
        base = averaged_seeds(selected, ("date", "event_id"), lambda row: volume_mass(row["density_nll"], 125.0),
                              "source_row")
    require(route.keys() == base.keys(), f"Different spatial validation event support {site}")
    data = []
    for (day, event), row in sorted(route.items()):
        mass, source = base[day, event]
        require(source == row["source_row"], f"Different validation event provenance {site}/{event}")
        data.append((day, event, mass, float(row["mass"])))
    return data


def evaluation_rows(table, site, scope, name, space=False):
    subset = [row for row in table if row["site"] == site and row["cohort"] == scope]
    keys = ("date", "event_id") if space else ("date",)
    route = indexed((row for row in subset if row["method"] == "route3"), keys)
    base = indexed((row for row in subset if row["method"] == name), keys)
    require(route.keys() == base.keys(), f"Different evaluation support {site}/{scope}/{name}")
    data = []
    for key, row in sorted(route.items()):
        anchor = base[key]
        if space:
            for field in ("source_row", "ix", "iy", "iz", "voxel_volume_m3"):
                require(same(row[field], anchor[field]), f"Different evaluation voxel {site}/{scope}/{key}")
            data.append((*key, exp(-float(anchor["mass_nll"])), exp(-float(row["mass_nll"]))))
        else:
            require(row["n_cd"] == anchor["n_cd"], f"Different evaluation count {site}/{scope}/{key}")
            data.append((*key, int(row["n_cd"]), float(anchor["mu"]), float(row["mu"])))
    return data


def scores(rows, weight, space):
    blended = [(1 - weight) * anchor + weight * candidate for _, _, anchor, candidate in rows]
    if space:
        require(all(0 < value <= 1 for value in blended), "Invalid mixed probability")
        return [-log(value) for value in blended]
    return [count_nll(value, item[1]) for item, value in zip(rows, blended, strict=True)]


def evaluate(site, part, base, validation, data, out):
    space = part == "space"
    validation_means = {w: fsum(scores(validation, w, space)) / len(validation) for w in WEIGHTS}
    selected = min(WEIGHTS, key=lambda w: (validation_means[w], w))
    for scope, rows in data.items():
        baseline = scores(rows, 0.0, space)
        for weight in WEIGHTS:
            estimate = scores(rows, weight, space)
            delta = [a - b for a, b in zip(estimate, baseline, strict=True)]
            intervals = {key: (lower, upper) for key, _, lower, upper in paired_intervals([r[0] for r in rows], delta)}
            out.append({"site": site, "part": part, "anchor": base, "scope": scope,
                        "route3_weight": weight, "chosen_by_validation": int(selected == weight),
                        "n_validation": len(validation), "n_evaluation": len(rows),
                        "validation_nll": validation_means[weight], "evaluation_nll": fsum(estimate) / len(rows),
                        "evaluation_delta_vs_anchor": fsum(delta) / len(rows),
                        "lo95_14d": intervals["14_day"][0], "hi95_14d": intervals["14_day"][1],
                        "lo95_month": intervals["calendar_month"][0], "hi95_month": intervals["calendar_month"][1]})


def main():
    count_path = RESULTS / "count_forecasts.csv"
    event_path = RESULTS / "event_forecasts.csv"
    sources = [HM_6306, COUNT_1208, SPACE_1208, count_path, event_path]
    for site in ("6306", "1208"):
        sources.extend((V4 / site / "event_scores.csv", V5 / site / "fit_lock.json", V5 / site / "fit_state.json"))
    hashes = {path: digest(path) for path in sources}
    count = read_csv(count_path)
    event = read_csv(event_path)
    output = []
    for site, count_base, space_base in (("6306", "HM_D2", "T_D2"), ("1208", "H0_thesis", "XYZ_thesis")):
        scopes = ("common", "report_assisted") if site == "6306" else ("common",)
        evaluate(site, "count", count_base, validation_counts(site),
                 {scope: evaluation_rows(count, site, scope, count_base) for scope in scopes}, output)
        evaluate(site, "space", space_base, validation_space(site),
                 {scope: evaluation_rows(event, site, scope, space_base, space=True) for scope in scopes}, output)
    require(all(digest(path) == sha for path, sha in hashes.items()), "Input archive changed during the run")
    write_csv(HERE / "mixture_scores.csv", output)
    manifest = {"selection": "Validation NLL only, exact ties go to smaller Route 3 weight.",
                "mixture": "Arithmetic blend of daily means or per-voxel probability masses.",
                "sources_sha256": {path.relative_to(ROOT).as_posix(): sha for path, sha in hashes.items()}}
    (HERE / "mixture_audit.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for row in output:
        if row["chosen_by_validation"]:
            print(row)


if __name__ == "__main__":
    main()
