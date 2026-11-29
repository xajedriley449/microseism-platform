"""Admitted calendar histories and date-safe folds for the temporal increment tests."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fixed_protocol import primary_event_mask, threshold_for
from faces import load_all
from data import catalog


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent
OUTPUT = HERE / "next_experiments" / "temporal_increment" / "design"
ZHAOLOU_DAILY = WORKSPACE / "chazhi_st_cross_workface" / "zhaolou" / "daily_activity.csv"
REPORT_6306 = WORKSPACE / "chazhi_st_mining_pressure" / "daily_reports.csv"
PRODUCTION_6306 = WORKSPACE / "chazhi_6306_new6" / "data" / "reference" / "production_daily.csv"
LEDGER_1208 = WORKSPACE / "chazhi_1208_new6" / "data" / "source" / "daily_catalog.csv"
SOS_1208 = WORKSPACE / "chazhi_1208_new6" / "data" / "raw" / "monitoring" / "sos_observation_calendar.csv"
REPORT_LAG = 2
ENGINEERING_DAYS = 14
EVENT_DAYS = 7
MIN_AB_J = 100
EMBARGO = ENGINEERING_DAYS
BLOCK_DAYS = 14
FORWARD_DONORS = {"1208": ("6306",), "7304": ("6306", "1208", "7303")}


@dataclass(frozen=True)
class Plan:
    protocol: str
    target: str
    donors: tuple[str, ...]
    train_masks: dict[str, np.ndarray]
    target_mask: np.ndarray
    test_start: str
    training_exclusive_cutoff: str


def calendar_lags(site, window_days):
    """Dates as a [day, lag] array; oldest to newest, newest always D−2."""
    issue = np.asarray(site.dates, dtype="datetime64[D]")
    if np.isnat(issue).any() or (np.diff(issue) <= np.timedelta64(0, "D")).any():
        raise ValueError(f"Nonmonotone issue dates for {site.name}")
    lag = np.arange(REPORT_LAG + window_days - 1, REPORT_LAG - 1, -1)
    return issue[:, None] - lag.astype("timedelta64[D]")[None]


def history_indices(site, window_days=EVENT_DAYS):
    """Map requested history dates to the site calendar; −1 means outside it."""
    dates = np.asarray(site.dates, dtype="datetime64[D]")
    requested = calendar_lags(site, window_days)
    index = np.searchsorted(dates, requested)
    clipped = np.minimum(index, len(dates) - 1)
    return np.where(dates[clipped] == requested, index, -1)


def _zhaolou_table(site):
    table = pd.read_csv(ZHAOLOU_DAILY, dtype={"face": str, "date": str})
    return table.loc[table.face.eq(site.name)].set_index("date", verify_integrity=True)


def _daily_advances(site):
    if site.name in {"6306", "1208"}:
        source = PRODUCTION_6306 if site.name == "6306" else LEDGER_1208
        recorded = catalog.advance_values(catalog.read_csv(source), site.name)
        return pd.Series({date.isoformat(): value for date, value in recorded.items()}, dtype=float)
    values = pd.to_numeric(_zhaolou_table(site).daily_mean_m, errors="raise")
    if site.name == "7304":
        values = values.mask(values.index == "2025-03-15")
    return values


def engineering_history(site):
    """14 original daily increments [D−15..D−2], not reconstructed from rolling means."""
    dates = calendar_lags(site, ENGINEERING_DAYS)
    advances = _daily_advances(site).reindex(dates.ravel().astype(str)).to_numpy().reshape(dates.shape)
    advances = np.where(np.isfinite(advances) & (advances >= 0), advances, np.nan)
    check = np.column_stack([advances[:, -width:].sum(axis=1) for width in (1, 3, 7)])
    np.testing.assert_allclose(check, site.advance, rtol=1e-9, atol=1e-8, equal_nan=True,
                               err_msg=f"Daily archive disagrees with registered lags for {site.name}")
    return advances


def _keyed(path, fields, dates):
    return (pd.read_csv(path, dtype={"date": str}, usecols=("date", *fields))
            .set_index("date", verify_integrity=True).reindex(dates))


def _history_quality(site, recorded):
    dates = np.asarray(site.dates, dtype=str)
    coverage = np.full((len(dates), 2), "unknown", dtype="<U26")
    if site.name == "1208":
        ledger = _keyed(LEDGER_1208, ("catalog_status", "n_catalog", "n_cd", "sos_matches_cd"), dates)
        report = _keyed(SOS_1208, ("number_of_full_day_primary_reports", "matches_total_count", "matches_cd_count",
                                      "catalog_count", "catalog_cd_count", "report_count", "report_cd_count"), dates)
        any_report = report.number_of_full_day_primary_reports.ge(1)
        admitted = ledger.catalog_status.isin(["catalog_has_records", "report_confirmed_zero"])
        high = (any_report & admitted & ledger.sos_matches_cd.eq(True) & report.matches_cd_count.eq(True)
                & report.report_cd_count.eq(ledger.n_cd) & report.catalog_cd_count.eq(ledger.n_cd))
        low = (high & report.matches_total_count.eq(True) & report.report_count.eq(ledger.n_catalog)
               & report.catalog_count.eq(ledger.n_catalog))
        coverage[high.to_numpy(), 1] = "sos_exact_cd"
        coverage[low.to_numpy(), 0] = "sos_exact_total_and_cd"
        agreed_zero = (low & ledger.catalog_status.eq("report_confirmed_zero") & ledger.n_catalog.eq(0)).to_numpy()
        coverage[agreed_zero] = "sos_confirmed_zero"
        if (agreed_zero & (recorded > 0)).any():
            raise ValueError("1208 SOS-confirmed-zero conflicts with admitted catalogue records")
    elif site.name == "6306":
        coverage[recorded > 0] = "catalogue_presence_proxy"
        report = _keyed(REPORT_6306, ("source_row_count", "source_date_resolution", "report_max_energy_j",
                                      "report_total_count", "monitor_status_raw"), dates)
        explicit_zero = (report.source_row_count.eq(1) & report.source_date_resolution.eq("as_reported")
                         & report.report_max_energy_j.eq(0) & report.report_total_count.eq(0)
                         & report.monitor_status_raw.str.strip().eq("系统运行正常")).to_numpy()
        coverage[explicit_zero & (recorded == 0)] = "report_confirmed_zero"
    else:
        reports = _zhaolou_table(site).reindex(dates)
        coverage[reports.catalogue_total.gt(0).to_numpy()] = "catalogue_presence_proxy"
    return coverage


def event_daily(site):
    """Catalogue counts and state of their admissibility for each source date."""
    size = len(site.dates)
    high = primary_event_mask(site)
    ab = (site.event_energy >= MIN_AB_J) & ~high
    counts = np.column_stack([np.bincount(site.event_day[keep], minlength=size) for keep in (ab, high)]).astype(float)
    recorded = np.bincount(site.event_day, minlength=size)
    quality = _history_quality(site, recorded)
    counts[quality == "unknown"] = np.nan
    return counts, quality


def event_history(site):
    """[day,7,2] from actual catalogue, with separate date-quality masks per energy group."""
    counts, _ = event_daily(site)
    index = history_indices(site)
    return np.where((index >= 0)[:, :, None], counts[np.maximum(index, 0)], np.nan)


def history_table(site):
    engineering = engineering_history(site)
    history = event_history(site)
    eng_known = np.isfinite(engineering).sum(axis=1)
    history_known = np.isfinite(history).sum(axis=1)
    joint = np.isfinite(history).all(axis=2).sum(axis=1)
    front = np.isfinite(site.face_x + site.y_center + site.y_width) & (site.y_width > 0)
    return pd.DataFrame({"site": site.name, "date": np.asarray(site.dates, dtype=str), "day": np.arange(len(engineering)),
                         "eligible": site.eligible, "front_known": front, "threshold_j": threshold_for(site),
                         "engineering_known_days": eng_known, "engineering_full": eng_known == ENGINEERING_DAYS,
                         "engineering_state": np.select((eng_known == 0, eng_known == ENGINEERING_DAYS), ("none", "full"), default="partial"),
                         "history_ab_known_days": history_known[:, 0], "history_high_known_days": history_known[:, 1],
                         "history_both_known_days": joint, "history_full": joint == EVENT_DAYS,
                         "history_state": np.select((history_known.sum(axis=1) == 0, joint == EVENT_DAYS), ("none", "full"), default="partial")})


def _make_plan(sites, target, donors, protocol, guarded):
    eligible = np.asarray(sites[target].eligible, dtype=bool)
    start = str(sites[target].dates[np.flatnonzero(eligible)[0]])
    cutoff = str(np.datetime64(start, "D") - np.timedelta64(EMBARGO, "D")) if guarded else ""
    train = {}
    for name in donors:
        packet = sites[name]
        allowed = np.asarray(packet.eligible, dtype=bool).copy()
        if guarded:
            allowed &= np.asarray(packet.dates, dtype=str) < cutoff
        train[name] = allowed
    return Plan(protocol, target, tuple(donors), train, eligible.copy(), start, cutoff)


def whole_face_plans(sites):
    return {name: _make_plan(sites, name, tuple(key for key in sites if key != name), "whole_face", False) for name in sites}


def strict_plans(sites):
    return {name: _make_plan(sites, name, donors, "strict_forward", True) for name, donors in FORWARD_DONORS.items()}


def pick_case_days(table, count=3):
    """Spread archived target examples over the engineering calendar, without event/score selection."""
    known = table.loc[table.eligible & table.front_known, "day"].to_numpy(dtype=int)
    if len(known) <= count:
        return tuple(known.tolist())
    return tuple(known[np.rint(np.linspace(.10, .90, count) * (len(known) - 1)).astype(int)].tolist())


def _with_outcomes(site, table):
    counts = np.bincount(site.event_day[primary_event_mask(site)], minlength=len(site.dates))
    return table.assign(events=counts)


def _stats(rows):
    if rows.empty:
        return {"days": 0, "events": 0, "event_days": 0, "event_blocks_14d": 0, "first": "", "last": ""}
    phasing = (pd.to_datetime(rows.date) - pd.Timestamp(rows.date.iloc[0])).dt.days // BLOCK_DAYS
    return {"days": len(rows), "events": int(rows.events.sum()), "event_days": int(rows.events.gt(0).sum()),
            "event_blocks_14d": int(phasing[rows.events.gt(0)].nunique()),
            "first": str(rows.date.iloc[0]), "last": str(rows.date.iloc[-1])}


def _support(rows):
    return {"all": rows, "front_known": rows.loc[rows.front_known],
            "E14_full": rows.loc[rows.engineering_state.eq("full")],
            "E14_partial": rows.loc[rows.engineering_state.eq("partial")],
            "E14_none": rows.loc[rows.engineering_state.eq("none")],
            "H7_full": rows.loc[rows.history_state.eq("full")],
            "H7_partial": rows.loc[rows.history_state.eq("partial")],
            "H7_none": rows.loc[rows.history_state.eq("none")],
            "H7_high_full": rows.loc[rows.history_high_known_days.eq(EVENT_DAYS)],
            "E14_and_H7_full": rows.loc[rows.engineering_full & rows.history_full]}


def _issue_mask(plan, table, site):
    source = site in plan.donors
    held = np.zeros(len(table), dtype=bool)
    chosen = plan.train_masks[site] if source else plan.target_mask
    return table.assign(protocol=plan.protocol, target_face=plan.target, role="source" if source else "target",
                        source_train=chosen if source else held, target_score=held if source else chosen,
                        train_H7_matched=chosen & table.history_full if source else held,
                        score_H7_matched=held if source else chosen & table.history_full,
                        first_target_issue=plan.test_start, source_exclusive_cutoff=plan.training_exclusive_cutoff)


def _history_packet(path, site):
    engine, observed = engineering_history(site), event_history(site)
    daily, quality = event_daily(site)
    old = history_indices(site)
    old_quality = np.where((old >= 0)[:, :, None], quality[np.maximum(old, 0)], "outside_archive")
    np.savez_compressed(path, site=site.name, dates=np.asarray(site.dates, dtype=str), threshold_j=threshold_for(site),
                        advance_history_m=engine, advance_source_dates=calendar_lags(site, ENGINEERING_DAYS).astype(str),
                        event_history_counts=observed, event_history_source_dates=calendar_lags(site, EVENT_DAYS).astype(str),
                        event_history_day_indices=old, event_history_source_qualification=old_quality,
                        admitted_daily_counts=daily, daily_admission_qualification=quality,
                        channels=np.asarray([f"{MIN_AB_J}J_to_below_target_cutoff", "at_or_above_target_cutoff"]))
    return pd.DataFrame({"site": site.name, "date": np.asarray(site.dates, dtype=str),
                         "history_ab_count": daily[:, 0], "history_high_count": daily[:, 1],
                         "history_ab_admission": quality[:, 0], "history_high_admission": quality[:, 1]})


def main():
    sites = load_all()
    tables = {name: _with_outcomes(site, history_table(site)) for name, site in sites.items()}
    folder = OUTPUT / "face_history"
    folder.mkdir(parents=True, exist_ok=True)
    qualifications, availability = [], []
    for name, site in sites.items():
        qualifications.append(_history_packet(folder / f"{name}.npz", site))
        all_days = tables[name]
        for scope, part in _support(all_days.loc[all_days.eligible]).items():
            availability.append({"site": name, "threshold_j": threshold_for(name), "scope": scope, **_stats(part)})

    plans = (*whole_face_plans(sites).values(), *strict_plans(sites).values())
    masks, counts, definitions = [], [], {}
    for plan in plans:
        key = f"{plan.protocol}:{plan.target}"
        target = tables[plan.target].loc[plan.target_mask]
        source_days = {name: tables[name].loc[mask] for name, mask in plan.train_masks.items()}
        h7_cases = pick_case_days(target.loc[target.history_full])
        definitions[key] = {"target": plan.target, "donors": plan.donors, "target_first_issue": plan.test_start,
                            "source_exclusive_cutoff": plan.training_exclusive_cutoff or None,
                            "training_days_by_source": {name: _stats(part) for name, part in source_days.items()},
                            "display_engineering_dates": [str(sites[plan.target].dates[i]) for i in pick_case_days(target)],
                            "display_history_dates": [str(sites[plan.target].dates[i]) for i in h7_cases]}
        for role, name, rows in (("target", plan.target, target),
                                 *(("source", name, part) for name, part in source_days.items())):
            masks.append(_issue_mask(plan, tables[name], name))
            for scope, part in _support(rows).items():
                counts.append({"protocol": plan.protocol, "target": plan.target, "role": role, "site": name,
                               "threshold_j": threshold_for(name), "scope": scope, **_stats(part)})

    outputs = {"daily_availability": pd.concat(tables.values(), ignore_index=True),
               "daily_event_admissions": pd.concat(qualifications, ignore_index=True),
               "site_availability": pd.DataFrame(availability), "fold_masks": pd.concat(masks, ignore_index=True),
               "fold_support": pd.DataFrame(counts)}
    for file, table in outputs.items():
        table.to_csv(OUTPUT / f"{file}.csv", index=False)

    protocol = {
        "folds": definitions,
        "threshold_j": {name: threshold_for(name) for name in sites},
        "time": "Local Beijing calendar. Target D score interval is [D,D+1). Last engineering report and catalogue source dates are D−2 in both arms. Date gating assumes reports and catalogue were accessible by issue time; independent historical ingestion timestamps are unavailable.",
        "engineering": "Use original daily increments D−15…D−2, earliest first, and a mask per quantity. Keep date order and exact identical ingredients for E-summary and E-order. Direct reports take precedence for 1208, otherwise consistency-screened workbook. 6306 uses validated production ledger; 7303 analogue is missing, and 7304 excludes the audited 2025-03-15 source row. Verify the final one, three and seven entries reproduce the established summaries on every face. Never infer a daily sequence from a sparse 7303 front snapshot or overlapping sums.",
        "earthquake_history": "Use actual observed counts by historical catalogue date D−8…D−2. The AB channel covers E ≥100 J and below the site cutoff. The high channel covers E at least the site cutoff. Use the corresponding admitted target-fold catalogue/XY domain and existing explicit-blast exclusions. A count of zero means a reconciled zero or no qualifying record within its admitted daily coverage. Missing evidence remains NaN.",
        "earthquake_availability": {
            "6306": "Use in-domain catalogue presence proxy or confirmed zero from a unique, originally dated unchanged production report row, with M=N=0 and normal monitor status, only on catalogue-empty dates. Ordinary blank days are not zero. A record confirms some observation and does not prove full-day system availability.",
            "1208": "Use full-day SOS with exact agreement for raw catalogue C+D in the high channel; require exact raw total agreement as well for lower observed A+B. Explicitly reconciled SOS zeros qualify. Multi-channel H7 full requires both channels on all seven dates. Energy grades and blast exclusions come from the issued catalogue, not inferred by subtracting reported amounts.",
            "7303/7304": "Use raw archival daily catalogue positive presence as an observation proxy, with counts and position labels drawn from the audited workface domain. Blank dates are unverified observations and do not become numerical zeros. This is not independent monitored full-day coverage; explicit blast wording excluded and unknown labels retained.",
        },
        "cohorts": "Use common eligible target days for E-summary/E-order on both the complete and masked engineering sequences. H incremental scoring uses only the same paired dates with all seven slots admitted in both channels; full, partial and no history remain visible. Readiness is a scoring partition, not an outcome-derived model input. Out-of-catalogue and unknown history source dates remain missing.",
        "chronological_split": "The main retrospective leave-workface-out design trains on all three other workfaces, including overlapping or later dates where present. Strict chronology uses only 6306 for target 1208, and 6306, 1208 and 7303 for target 7304. Source issues must be strictly earlier than the first target-eligible issue minus 14 calendar days, preventing overlap of predictor windows in these folds. All target labels remain for scoring only.",
        "display_case_rule": "10th, 50th and 90th percentiles of the eligible archived engineering-front calendar; H figures additionally require complete H7 history. Never select by realized score or waveform outcomes.",
        "blocks": "14-day event-bearing time blocks relative to the first issue in the cohort; chronological and site domains are reported separately.",
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary = pd.DataFrame(availability)
    print(summary.loc[summary.scope.isin(["all", "E14_full", "H7_full", "E14_and_H7_full"])].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
