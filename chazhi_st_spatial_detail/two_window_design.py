"""Engineering masks for chronological transfer of a withheld advance sequence."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from fixed_protocol import primary_event_mask, threshold_for
from faces import load_all


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "next_experiments" / "two_window_design"
SPEED_THRESHOLD_M_DAY = 2.0
JOINT_SUPPORT_M_DAY = 0.25
EMBARGO_DAYS = 7
BLOCK_DAYS = 14
HELD_STATE = "slow_rapid"
STATES = ("slow_slow", "slow_rapid", "rapid_slow", "rapid_rapid")
WINDOW_COLUMNS = ("early_rate_m_day", "late_rate_m_day")
FOLDS = {"1208": ("6306",), "7304": ("6306", "1208")}


@dataclass(frozen=True)
class FoldPlan:
    target: str
    donors: tuple[str, ...]
    test_start: str
    embargo_cutoff: str
    training_exclusive_cutoff: str
    train_seen: dict[str, np.ndarray]
    train_withheld: dict[str, np.ndarray]
    target_mask: np.ndarray
    target_withheld_mask: np.ndarray
    target_joint_support: np.ndarray
    target_seen_support_distance: np.ndarray
    target_withheld_support_distance: np.ndarray


def window_covariates(site):
    """Return disjoint 4-day and 3-day means and the issue-time known masks."""
    advances = np.asarray(site.advance, dtype=float)
    if advances.shape != (len(site.dates), 3):
        raise ValueError(f"Unexpected advancement windows for {site.name}: {advances.shape}")
    late_sum, full_sum = advances[:, 1], advances[:, 2]
    early_sum = np.round(full_sum - late_sum, 9)
    known = np.isfinite(early_sum) & np.isfinite(late_sum) & (early_sum >= 0) & (late_sum >= 0)
    early = np.where(known, np.round(early_sum / 4.0, 9), np.nan)
    late = np.where(known, np.round(late_sum / 3.0, 9), np.nan)
    first = np.where(early >= SPEED_THRESHOLD_M_DAY, "rapid_", "slow_")
    second = np.where(late >= SPEED_THRESHOLD_M_DAY, "rapid", "slow")
    state = np.where(known, np.char.add(first, second), "missing")
    front_known = (np.isfinite(site.face_x) & np.isfinite(site.y_center) & np.isfinite(site.y_width)
                   & (site.y_width > 0))
    dates = np.asarray(site.dates, dtype="datetime64[D]")
    if np.isnat(dates).any() or (np.diff(dates) <= np.timedelta64(0, "D")).any():
        raise ValueError(f"Invalid issue calendar for {site.name}")
    eligible = np.asarray(site.eligible, dtype=bool)
    return pd.DataFrame({"site": site.name, "date": dates.astype(str), "day": np.arange(len(dates)),
                         "threshold_j": threshold_for(site), "eligible": eligible, "windows_known": known,
                         "front_known": front_known, "usable": eligible & known & front_known,
                         "advance_7d_m": full_sum, "advance_recent_3d_m": late_sum,
                         "early_rate_m_day": early, "late_rate_m_day": late, "state": state})


def _distance_table(target, train, test_mask, same_state):
    """Chebyshev distance in the two dimensional engineering rate space."""
    result = np.full(len(target), np.nan)
    for state in STATES:
        selected = test_mask & target.state.eq(state).to_numpy()
        if not selected.any():
            continue
        source = train.loc[train.state.eq(state)] if same_state else train
        if source.empty:
            result[selected] = np.inf
            continue
        coordinates = source[list(WINDOW_COLUMNS)].to_numpy()
        queries = target.loc[selected, list(WINDOW_COLUMNS)].to_numpy()
        result[selected] = cKDTree(coordinates).query(queries, p=np.inf)[0]
    return result


def build_plans(sites):
    """Freeze fit and scored issue masks without reading any event label."""
    columns = {name: window_covariates(site) for name, site in sites.items()}
    plans = {}
    for target, donors in FOLDS.items():
        frame = columns[target]
        target_mask = frame.usable.to_numpy()
        indices = np.flatnonzero(target_mask)
        if not len(indices):
            raise ValueError(f"No eligible issues with complete engineering windows for {target}")
        test_start = frame.date.iloc[indices[0]]
        embargo = str(np.datetime64(test_start, "D") - np.timedelta64(EMBARGO_DAYS, "D"))
        seen, withheld = {}, {}
        for donor in donors:
            rows = columns[donor]
            seen[donor] = (rows.usable & rows.date.lt(embargo)).to_numpy()
            withheld[donor] = seen[donor] & rows.state.ne(HELD_STATE).to_numpy()
            if not withheld[donor].any():
                raise ValueError(f"No remaining dated training issues for {donor} -> {target}")
        training = pd.concat([columns[donor].loc[seen[donor]] for donor in donors], ignore_index=True)
        held = target_mask & frame.state.eq(HELD_STATE).to_numpy()
        same_cell = _distance_table(frame, training, target_mask, same_state=True)
        withheld_distances = _distance_table(frame, training.loc[training.state.ne(HELD_STATE)],
                                             target_mask, same_state=False)
        plans[target] = FoldPlan(target, donors, test_start, embargo, embargo, seen, withheld, target_mask, held,
                                 target_mask & (same_cell <= JOINT_SUPPORT_M_DAY + 1e-9), same_cell, withheld_distances)
    return plans


def _events(site):
    labels = primary_event_mask(site)
    return np.bincount(site.event_day[labels], minlength=len(site.dates))


def pick_case_days(site, plan, state=HELD_STATE):
    """Use first/mid state date and first positive state date for visualization only."""
    if state not in STATES:
        raise ValueError(f"Unrecognized two-window state: {state}")
    mask = plan.target_withheld_mask if state == HELD_STATE else plan.target_mask & window_covariates(site).state.eq(state).to_numpy()
    days = np.flatnonzero(mask)
    if not len(days):
        return ()
    examples = {int(days[0]), int(days[len(days) // 2])}
    positives = days[_events(site)[days] > 0]
    if len(positives):
        examples.add(int(positives[0]))
    return tuple(sorted(examples))


def _summarize(frame, origin=None):
    if frame.empty:
        return {"days": 0, "events": 0, "positive_days": 0, "calendar_blocks_14d": 0,
                "event_blocks_14d": 0, "first_date": "", "last_date": ""}
    anchor = pd.Timestamp(frame.date.iloc[0] if origin is None else origin)
    days = (pd.to_datetime(frame.date) - anchor).dt.days // BLOCK_DAYS
    positive = frame.events.gt(0)
    return {"days": len(frame), "events": int(frame.events.sum()), "positive_days": int(positive.sum()),
            "calendar_blocks_14d": int(days.nunique()), "event_blocks_14d": int(days[positive].nunique()),
            "first_date": str(frame.date.iloc[0]), "last_date": str(frame.date.iloc[-1])}


def _window_audit(site):
    frame = window_covariates(site)
    dates = frame.date.to_numpy(dtype="datetime64[D]")
    offsets = {"early_start": 8, "early_end": 5, "late_start": 4, "late_end": 2}
    for key, lag in offsets.items():
        frame[key] = (dates - np.timedelta64(lag, "D")).astype(str)
    frame["events"] = _events(site)
    return frame


def _boundary_audit(site, frame):
    early = (site.advance[:, 2] - site.advance[:, 1]) / 4
    late = site.advance[:, 1] / 3
    unrounded = np.char.add(np.where(early >= SPEED_THRESHOLD_M_DAY, "rapid_", "slow_"),
                            np.where(late >= SPEED_THRESHOLD_M_DAY, "rapid", "slow"))
    changed = frame.usable & frame.state.ne(unrounded)
    columns = ["site", "date", "threshold_j", "events", *WINDOW_COLUMNS, "state"]
    return frame.loc[changed, columns].assign(unrounded_early_rate_m_day=early[changed],
                                              unrounded_late_rate_m_day=late[changed],
                                              unrounded_state=unrounded[changed])


def _fold_audit(plan, tables):
    rows = []
    for name in plan.donors:
        daily = tables[name]
        ready = daily.usable
        embargo = ready & daily.date.ge(plan.embargo_cutoff) & daily.date.lt(plan.test_start)
        rows.append(daily.assign(target_face=plan.target, role="source", train_seen=plan.train_seen[name],
                                 train_withheld=plan.train_withheld[name], target_issue=False,
                                 withheld_target_issue=False, embargo=embargo))
    target = tables[plan.target]
    rows.append(target.assign(target_face=plan.target, role="target", train_seen=False, train_withheld=False,
                              target_issue=plan.target_mask, withheld_target_issue=plan.target_withheld_mask,
                              embargo=False))
    return pd.concat(rows, ignore_index=True).assign(test_start=plan.test_start,
                                                   embargo_cutoff=plan.embargo_cutoff,
                                                   training_exclusive_cutoff=plan.training_exclusive_cutoff)


def _fold_support(plan, masks, target):
    cohort = target.loc[plan.target_mask].copy()
    cohort["target_face"] = plan.target
    cohort["seen_same_state_joint_support"] = plan.target_joint_support[plan.target_mask]
    cohort["nearest_seen_same_state_m_day"] = plan.target_seen_support_distance[plan.target_mask]
    cohort["nearest_withheld_eligible_m_day"] = plan.target_withheld_support_distance[plan.target_mask]
    cohort["near_available_after_withholding"] = cohort.nearest_withheld_eligible_m_day.le(JOINT_SUPPORT_M_DAY + 1e-9)

    cells = []
    for phase in ("train_seen", "train_withheld", "target_issue", "embargo"):
        for site, candidates in masks.groupby("site", sort=False):
            selected = candidates.loc[candidates[phase]]
            for state in STATES:
                cell = selected.loc[selected.state.eq(state)]
                cells.append({"target_face": plan.target, "site": site, "phase": phase,
                              "state": state, "threshold_j": threshold_for(site), **_summarize(cell)})

    joint = []
    for state in STATES:
        state_rows = cohort.loc[cohort.state.eq(state)]
        origin = None if state_rows.empty else state_rows.date.iloc[0]
        scopes = {"all_target": state_rows,
                  "seen_joint_supported": state_rows.loc[state_rows.seen_same_state_joint_support],
                  "seen_joint_unsupported": state_rows.loc[~state_rows.seen_same_state_joint_support],
                  "near_retained_after_omission": state_rows.loc[state_rows.near_available_after_withholding]}
        for scope, sample in scopes.items():
            joint.append({"target_face": plan.target, "state": state, "scope": scope,
                          "tolerance_m_day": JOINT_SUPPORT_M_DAY, **_summarize(sample, origin)})
    return cohort, cells, joint


def main():
    sites = load_all()
    plans = build_plans(sites)
    daily = {name: _window_audit(site) for name, site in sites.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    masks, supports, states, joint = [], [], [], []
    definitions = {}
    for name, plan in plans.items():
        fold_rows = _fold_audit(plan, daily)
        masks.append(fold_rows)
        support, state_rows, joint_rows = _fold_support(plan, fold_rows, daily[name])
        supports.append(support)
        states.extend(state_rows)
        joint.extend(joint_rows)
        summary = _summarize(support.loc[support.state.eq(HELD_STATE)])
        definitions[name] = {"donors": plan.donors, "threshold_j": threshold_for(name),
                             "donor_threshold_j": {donor: threshold_for(donor) for donor in plan.donors},
                             "test_start": plan.test_start, "embargo_cutoff_exclusive": plan.embargo_cutoff,
                             "training_exclusive_cutoff": plan.training_exclusive_cutoff,
                             "held_target_support": summary,
                             "display_case_dates": [str(sites[name].dates[index]) for index in pick_case_days(sites[name], plan)]}
        print(f"{name}: source cutoff {plan.training_exclusive_cutoff}, target {plan.test_start}; "
              f"{summary['days']} held days, {summary['events']} events, {summary['event_blocks_14d']} event blocks", flush=True)

    availability = []
    for name, table in daily.items():
        eligible = table.loc[table.eligible]
        diagnostics = {"catalogue_eligible": eligible, "eligible_advance_windows_known": eligible.loc[eligible.windows_known],
                       "eligible_front_known": eligible.loc[eligible.front_known], "eligible_usable": eligible.loc[eligible.usable]}
        availability.extend({"site": name, "threshold_j": threshold_for(name), "scope": scope, **_summarize(selected)}
                            for scope, selected in diagnostics.items())
    artifacts = {"daily_windows": pd.concat(daily.values(), ignore_index=True), "site_availability": pd.DataFrame(availability),
                 "fold_masks": pd.concat(masks, ignore_index=True), "source_target_state_support": pd.DataFrame(states),
                 "target_issue_joint_support": pd.concat(supports, ignore_index=True),
                 "joint_support_summary": pd.DataFrame(joint),
                 "floating_point_boundary_audit": pd.concat([_boundary_audit(site, daily[name]) for name, site in sites.items()],
                                                            ignore_index=True)}
    for title, data in artifacts.items():
        data.to_csv(OUTPUT / f"{title}.csv", index=False)

    protocol = {
        "folds": definitions,
        "advance": {"early": "D−8, D−7, D−6, D−5. Mean is (seven-day sum minus recent three-day sum) / 4.",
                    "late": "D−4, D−3, D−2. Mean is recent three-day sum / 3.",
                    "rapid_threshold_m_per_day_inclusive": SPEED_THRESHOLD_M_DAY,
                    "measurement": "Engineering advance aggregates enter only when both full windows are available. Treat negative inputs as unknown and round tiny arithmetic noise at nine decimal places. The slow class includes recorded zero advance; actual shutdown needs independent production status records.",
                    "boundary_check": "At 7304, binary arithmetic without normalization yields 57 held days and 51 events. Rounding preserves the intended inclusive 2.0 m/day threshold. Three dates with mathematically 2.0 early mean move to rapid_rapid, one with mathematically 2.0 late mean enters slow_rapid. The final cohort is 55 days and 48 events. See floating_point_boundary_audit.csv."},
        "held_state": HELD_STATE,
        "source_mask": "Train only on each chronological donor's frozen eligible issue days with both windows defined and a finite D−2 registered front. In omitted fits remove every source issue in the designated state from all fitting components.",
        "test_mask": "Keep all target-eligible engineering-known issue dates for auxiliary comparisons and report the designated state on identical target issues for both models. Target events enter the score and display only.",
        "embargo_calendar_days": EMBARGO_DAYS,
        "embargo": "Only source issues strictly before first usable target issue minus seven calendar days. For 1208, use 6306 before 2022-01-21; for 7304 use 6306 and 1208 before 2024-06-20. New source or target outcomes cannot adjust this rule.",
        "joint_support": {"reference": "Donor geometry/advance only within the established source window.",
                          "tolerance_m_per_day": JOINT_SUPPORT_M_DAY,
                          "distance": "Minimum over prior donor issues of the maximum absolute difference in two window means. Seen support requires a joint donor match in the same state. Nearest retained distance after omission is given separately across the other states.",
                          "use": "Diagnostic only, with no change to either train or test membership. Missing states, weak overlap and site/era differences are reported explicitly."},
        "event_blocks": "Nonoverlapping 14-day blocks anchored at the earliest evaluated issue of the state, matching the evaluation convention. The joint-support slices keep the full cohort's anchor.",
        "case_rule": "First chronological held issue, middle held issue, and first positive held issue where distinct. Display only.",
        "face_7303": "No comparable measured seven-day advance in the audited record. Excluded from this two-window experiment; it remains available for engineering-only methods that do not require both windows.",
    }
    (OUTPUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
