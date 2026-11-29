"""Join independent frozen count predictions to v4 XYZ, then score against archives."""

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
from scipy.special import gammainc


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
V4 = HERE.parent / "v4_energy_attribution"
sys.path.insert(0, str(ROOT))

from catalog import load_site
from fit_rates import load_fit
from windows import load_windows


PRIMARY = "own_raw_dynamic"
OWN = {
    PRIMARY: ("selected", "raw_dynamic"),
    "own_unscaled": ("selected_unscaled", "raw_dynamic"),
    "own_recent": ("recent", "raw_dynamic"),
    "own_advance_recent": ("advance_recent", "raw_dynamic"),
    "own_history9": ("history9", "raw_dynamic"),
    "own_unweighted": ("selected", "unweighted"),
    "own_band": ("selected", "band"),
    "own_rawJ": ("selected", "rawJ"),
    "own_v3_dynamic": ("selected", "v3_dynamic"),
}
DIAGNOSTICS = ("own_unscaled", "own_recent", "own_advance_recent", "own_history9")
EXPECTED_BASELINES = {
    "6306": ("T_D2_refit_HM", "ConvGRU_two_band_HM", "ConvGRU_four_band_HM", "matched_kde_stat", "mix_fs_stat"),
    "1208": ("XYZ_MS_HM", "fixed_AB_KDE_HM", "ConvGRU_two_band_HM", "ConvGRU_four_band_HM",
             "matched_kde_stat", "recent_shift_stat"),
}
COUNT_METRICS = ("joint_nll", "count_nll", "spatial_nll_sum", "brier_ge1", "brier_ge2", "mu_cd")
EVENT_METRICS = ("mass_nll", "density_nll", "hit_1", "hit_2p5")
ROOT_COLUMNS = ("date", "n_cd", "mu_cd", "count_nll", "spatial_nll_sum", "factorial_correction", "joint_nll",
                "p_ge1", "p_ge2", "brier_ge1", "brier_ge2", "cum_observed_cd", "cum_forecast_cd")
BUDGET_RULES = {"source_first_crossing_zyx": "first_crossing_zyx",
                "mmap_recomputed_first_crossing_zyx": "first_crossing_zyx",
                "source_complete_cells_zyx": "complete_cells_zyx",
                "native_streamed_ensemble_complete_cells_zyx": "complete_cells_zyx"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No results for {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, payload):
    def convert(value):
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value).__name__)
    path.write_text(json.dumps(payload, ensure_ascii=False, default=convert, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def one(mapping, key, value):
    if key in mapping:
        raise ValueError(f"Duplicate forecast key {key}")
    mapping[key] = value


def close(a, b, context, atol=3e-8):
    if not math.isclose(a, b, rel_tol=0, abs_tol=atol):
        raise ValueError(f"{context}: {a} ≠ {b}")


def v4_own_space(site, labels):
    path = V4 / site.name
    audit = read_json(path / "run_audit.json")
    if (sha(path / "model_state.json") != audit["model_state_sha256"]
            or audit["frozen_v3"]["site_source_sha256"] != site.source_hashes or audit["fit_performed"]):
        raise ValueError(f"v4 state and current catalogue or hashes differ: {site.name}")
    for lock_name, content in audit["locks"].items():
        if read_json(V4 / lock_name) != content or sha(V4 / content["protocol"]) != content["sha256"]:
            raise ValueError(f"v4 protocol mismatch on {site.name}")
    source_path = ROOT.parent / f"chazhi_{site.name}_new6" / "data" / "source" / "events_local.csv"
    source_rows = {row["event_id"]: int(row["source_row"]) for row in read_csv(source_path)}
    native = defaultdict(dict)
    for event_pos in np.flatnonzero(site.energy_j >= 1e4):
        issue = site.dates[int(site.times[event_pos])].isoformat()
        if issue not in labels:
            continue
        event_id = str(site.event_ids[event_pos])
        x, y, z = map(int, site.voxels[event_pos])
        volume = math.prod(edge[i + 1] - edge[i] for edge, i in zip(site.edges, (x, y, z), strict=True))
        one(native[issue], event_id, {"event_id": event_id, "source_row": source_rows[event_id], "ix": x, "iy": y, "iz": z,
                                     "voxel_volume_m3": volume, "energy_j": float(site.energy_j[event_pos])})
    allowed = {spatial for _, spatial in OWN.values()}
    stored = defaultdict(dict)
    for row in read_csv(path / "event_scores.csv"):
        day, arm = row["date"], row["method"]
        # Only route-owned v4 fields enter this stage. Shared reference rows are ignored.
        if day not in labels or arm not in allowed:
            continue
        if row["split"] != "evaluation":
            raise ValueError(f"Illegal own-space archive split at {site.name}/{day}")
        event_id = row["event_id"]
        event = native[day][event_id]
        if any(int(row[key]) != event[key] for key in ("source_row", "ix", "iy", "iz")):
            raise ValueError(f"v4 event-grid disagreement for {site.name}/{event_id}")
        close(float(row["energy_j"]), event["energy_j"], "energy")
        close(float(row["voxel_volume_m3"]), event["voxel_volume_m3"], "volume")
        score = {key: float(row[key]) for key in ("mass_nll", "density_nll", "realized_1", "realized_2p5")}
        close(score["mass_nll"], -math.log(float(row["mass"])), "mass NLL")
        close(score["density_nll"], score["mass_nll"] + math.log(event["voxel_volume_m3"]), "density NLL")
        score.update({key: int(row[key]) for key in ("hit_1", "hit_2p5")})
        one(stored[arm, day], event_id, score)
    for day, n in labels.items():
        if len(native[day]) != n or any(stored[arm, day].keys() != native[day].keys() for arm in allowed):
            raise ValueError(f"Incomplete own-space event support on {site.name}/{day}")
    return native, stored, {"event_scores_sha256": sha(path / "event_scores.csv"),
                            "model_state_sha256": audit["model_state_sha256"], "v4_run_audit_sha256": sha(path / "run_audit.json"),
                            "catalog_sha256": sha(source_path), "space_selected": "raw_dynamic"}


def score_day(n, mean, spatial, corr):
    if not math.isfinite(mean) or mean <= 0:
        raise ValueError(f"Invalid positive Poisson rate {mean}")
    count = mean - n * math.log(mean) + math.lgamma(n + 1)
    p1, p2 = -math.expm1(-mean), float(gammainc(2, mean))
    return {"n_cd": n, "mu_cd": mean, "count_nll": count, "spatial_nll_sum": spatial,
            "factorial_correction": corr, "joint_nll": count + spatial + corr, "observed_ge1": int(n >= 1),
            "observed_ge2": int(n >= 2), "p_ge1": p1, "p_ge2": p2, "brier_ge1": (p1 - (n >= 1)) ** 2,
            "brier_ge2": (p2 - (n >= 2)) ** 2}


def correction(events):
    counts = Counter((row["ix"], row["iy"], row["iz"]) for row in events.values())
    return math.fsum(math.lgamma(n + 1) for n in counts.values()) - math.lgamma(len(events) + 1)


def own_forecasts(site, windows, native, spatial, rates):
    calendar = {key.isoformat(): i for i, key in enumerate(site.dates)}
    eligible = {day for window in windows.values() for day in window}
    forecasts, own_events = {}, {}
    for day in sorted(eligible):
        n = len(native[day])
        corr = correction(native[day])
        for method, (rate, arm) in OWN.items():
            spatial_rows = spatial[arm, day]
            split_space = math.fsum(row["mass_nll"] for row in spatial_rows.values())
            forecasts[method, day] = score_day(n, float(rates[rate][calendar[day]]), split_space, corr)
            if method not in DIAGNOSTICS:
                for event_id, score in spatial_rows.items():
                    own_events[method, day, event_id] = score
    return forecasts, own_events


def reference_forecasts(site, labels, native):
    # The independently fitted and scored route predictions already exist in memory here.
    from references import load_references
    daily, events, audit = load_references(site, labels, {day: list(rows.values()) for day, rows in native.items()})
    forecasts = {}
    for (method, day), row in daily.items():
        if method not in EXPECTED_BASELINES[site.name]:
            raise ValueError(f"Undeclared reference {method}")
        if day not in labels or row["n_cd"] != labels[day]:
            raise ValueError(f"Unpaired new reference {method}/{day}")
        n = labels[day]
        spatial = row["spatial_nll_sum"]
        corr = correction(native[day])
        rebuilt = score_day(n, row["mu_cd"], spatial, corr)
        hits_existing = [events[method, day, event_id] for event_id in native[day] if (method, day, event_id) in events]
        if len(hits_existing) != n:
            raise ValueError(f"No valid per-event archive for {method}/{day}")
        close(spatial, math.fsum(item["mass_nll"] for item in hits_existing), "union spatial NLL")
        for key in ("count_nll", "factorial_correction", "joint_nll"):
            close(rebuilt[key], row[key], f"{site.name}/{method}/{day}/{key}")
        forecasts[method, day] = rebuilt
    return forecasts, events, audit


def event_outputs(site, windows, native, score_lookup):
    groups = defaultdict(dict)
    rows = []
    for (arm, day, event_id), score in sorted(score_lookup.items()):
        if day not in native or event_id not in native[day]:
            raise ValueError(f"Reference forecast uses a different target key: {arm}/{day}/{event_id}")
        key_data = native[day][event_id]
        rule = "first_crossing_zyx" if site.name == "6306" else "complete_cells_zyx"
        source_rule = score.get("budget_rule", rule)
        event_scores = {name: score[name] if score.get(name) is not None else ""
                        for name in (*EVENT_METRICS, "realized_1", "realized_2p5")}
        for cohort, labels in windows.items():
            if day not in labels:
                continue
            row = {"site": site.name, "cohort": cohort, "method": arm, "date": day, **key_data, **event_scores,
                   "budget_rule": BUDGET_RULES.get(source_rule, source_rule), "source_budget_rule": source_rule}
            one(groups[cohort, arm], (day, event_id), row)
            rows.append(row)
    return groups, rows


def daily_outputs(site, windows, forecasts):
    groups = defaultdict(dict)
    rows = []
    for (arm, day), score in forecasts.items():
        for key, dates in windows.items():
            if day in dates:
                one(groups[key, arm], (day,), {"site": site.name, "cohort": key, "method": arm, "date": day, **score})
    for group in groups.values():
        n = 0
        mu = 0.0
        for key in sorted(group):
            row = group[key]
            n += row["n_cd"]
            mu += row["mu_cd"]
            row.update({"cum_observed_cd": n, "cum_forecast_cd": mu})
            rows.append(row)
    return groups, rows


def summarize(groups, metrics, event=False):
    for (cohort, method), group in sorted(groups.items()):
        rows = list(group.values())
        head = {"cohort": cohort, "method": method, "n": len(rows), "days": len({row["date"] for row in rows})}
        if not event:
            head.update({"observed_cd_total": sum(row["n_cd"] for row in rows),
                         "forecast_cd_total": math.fsum(row["mu_cd"] for row in rows),
                         "observed_days_ge1": sum(row["observed_ge1"] for row in rows),
                         "observed_days_ge2": sum(row["observed_ge2"] for row in rows)})
        for metric in metrics:
            values = [row[metric] for row in rows if row[metric] != ""]
            head[f"n_{metric}"] = len(values)
            head[metric] = float(np.mean(values)) if values else ""
        yield head


def bootstrap(keys, delta):
    rng = np.random.default_rng(63061208)
    ordinals = np.array([date.fromisoformat(key[0]).toordinal() for key in keys])
    for kind, labels in (("14_calendar_days", (ordinals - ordinals[0]) // 14),
                         ("calendar_month", [key[0][:7] for key in keys])):
        _, idx = np.unique(labels, return_inverse=True)
        sizes = np.bincount(idx)
        if len(sizes) < 4:
            yield kind, len(sizes), "", ""
            continue
        sums = np.bincount(idx, weights=delta)
        draw = rng.integers(len(sizes), size=(5000, len(sizes)))
        simulated = sums[draw].sum(axis=1) / sizes[draw].sum(axis=1)
        lower, upper = np.quantile(simulated, [0.025, 0.975])
        yield kind, len(sizes), lower, upper


def all_pairs(groups, metrics, site, event=False):
    published = [(PRIMARY, ref) for ref in EXPECTED_BASELINES[site]]
    attribution = [("own_band", "own_unweighted"), ("own_rawJ", "own_band"),
                   ("own_v3_dynamic", "own_unweighted"), (PRIMARY, "own_rawJ")]
    diagnostics = [] if event else [(PRIMARY, name) for name in DIAGNOSTICS]
    for cohort in sorted({key[0] for key in groups}):
        for method, reference in (*published, *attribution, *diagnostics):
            candidate, baseline = groups.get((cohort, method), {}), groups.get((cohort, reference), {})
            overlap = sorted(candidate.keys() & baseline.keys())
            for metric in metrics:
                keys = [key for key in overlap if candidate[key][metric] != "" and baseline[key][metric] != ""
                        and (not metric.startswith("hit_") or candidate[key]["budget_rule"] == baseline[key]["budget_rule"])]
                if not keys:
                    continue
                delta = np.array([candidate[key][metric] - baseline[key][metric] for key in keys])
                if not event and metric == "joint_nll":
                    for key, net in zip(keys, delta):
                        a, b = candidate[key], baseline[key]
                        if a["n_cd"] != b["n_cd"]:
                            raise ValueError(f"Different count truth on {cohort}/{key}")
                        close(net, a["count_nll"] - b["count_nll"] + a["spatial_nll_sum"] - b["spatial_nll_sum"],
                              f"Paired joint decomposition {cohort}/{key}")
                for block, n, lo, hi in bootstrap(keys, delta):
                    yield {"cohort": cohort, "method": method, "reference": reference, "metric": metric,
                           "n_candidate": len(candidate), "n_reference": len(baseline), "n_overlap": len(keys),
                           "block": block, "n_blocks": n, "delta": delta.mean(), "lo95": lo, "hi95": hi}


def run_site(name):
    site = load_site(name)
    out = HERE / name
    rates, state, fit_audit = load_fit(site)
    windows, support_rows, support_audit = load_windows(site)
    labels = {}
    for window in windows.values():
        for day, n in window.items():
            if day in labels and labels[day] != n:
                raise ValueError(f"Conflicting window truths on {name}/{day}")
            labels[day] = n
    native, spatial, spatial_audit = v4_own_space(site, labels)
    own_daily, own_events = own_forecasts(site, windows, native, spatial, rates)
    print(f"{name}: route-only predictions scored from frozen count and XYZ state", flush=True)
    baseline_daily, baseline_events, references_audit = reference_forecasts(site, labels, native)
    joint_daily, daily_rows = daily_outputs(site, windows, {**own_daily, **baseline_daily})
    joint_events, event_rows = event_outputs(site, windows, native, {**own_events, **baseline_events})
    coverage = []
    for cohort, support in windows.items():
        for arm in (PRIMARY, *EXPECTED_BASELINES[name]):
            scored = {key[0] for key in joint_daily.get((cohort, arm), {})}
            missing = sorted(support.keys() - scored)
            coverage.append({"cohort": cohort, "method": arm, "expected": len(support), "scored": len(scored),
                             "events_scored": sum(support[day] for day in scored), "unpaired_dates": ",".join(missing)})
    root_exports = {}
    for cohort in windows:
        group = joint_daily[cohort, PRIMARY]
        if len(group) != len(windows[cohort]):
            raise ValueError(f"Primary has incomplete support on {name}/{cohort}")
        export = [{key: row[key] for key in ROOT_COLUMNS} for _, row in sorted(group.items())]
        basename = "daily_scores.csv" if cohort == "common" else f"{cohort}_daily_scores.csv"
        write_csv(out / basename, export)
        root_exports[basename] = sha(out / basename)
    # Preserve the unknown report-assisted target as a separate issue-time prediction, never a score.
    if name == "6306":
        key = date(2023, 2, 10)
        assert key.isoformat() not in labels
        write_csv(out / "report_unknown_forecast.csv", [{"date": key.isoformat(), "n_cd": "",
                  "mu_cd": float(rates["selected"][site.dates.index(key)]), "reason": "target_observation_unverified"}])
    write_csv(out / "all_daily.csv", daily_rows)
    write_csv(out / "event_scores.csv", event_rows)
    write_csv(out / "daily_summary.csv", list(summarize(joint_daily, (*COUNT_METRICS, "p_ge1", "p_ge2"))))
    write_csv(out / "event_summary.csv", list(summarize(joint_events, (*EVENT_METRICS, "realized_1", "realized_2p5"), True)))
    write_csv(out / "daily_pairs.csv", list(all_pairs(joint_daily, COUNT_METRICS, name)))
    write_csv(out / "event_pairs.csv", list(all_pairs(joint_events, EVENT_METRICS, name, True)))
    write_csv(out / "comparison_support.csv", coverage)
    write_csv(out / "window_audit.csv", support_rows)
    write_json(out / "score_audit.json", {"site": name, "selected_rate_head": state["selected"], "fit_lock": fit_audit,
               "spatial": spatial_audit, "windows": support_audit, "reference_sources": references_audit,
               "primary_export_columns": ROOT_COLUMNS, "forecast_exports_sha256": root_exports,
               "comparison_support": coverage,
               "code_sha256": {path.name: sha(path) for path in sorted(HERE.glob("*.py"))},
               "references_loaded_after_own_forecasts": True, "space_used_as_count_input": False,
               "maximum_count_model_history_days": 9, "bootstrap": {"draws": 5000, "seed": 63061208}})
    print(f"{name}: {len(daily_rows)} date-method and {len(event_rows)} event-method scores written to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=EXPECTED_BASELINES)
    args = parser.parse_args()
    lock = read_json(HERE / "protocol_lock.json")
    if sha(HERE / lock["protocol"]) != lock["sha256"]:
        raise ValueError("The v5 protocol is no longer locked")
    for site in (args.site,) if args.site else EXPECTED_BASELINES:
        run_site(site)


if __name__ == "__main__":
    main()
