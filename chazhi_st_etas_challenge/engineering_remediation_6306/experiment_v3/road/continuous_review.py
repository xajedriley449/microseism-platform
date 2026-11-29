"""Nested equal-length review routes from two CAD-based starting points."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "experiment_v2" / "road"))
from replay_road_head import Catalog, archive, old

STEP = 25
BUDGETS = (100, 200, 300, 400)
BASES = ("equal_front", "coarse_history", "coarse_reference", "coarse_corrected")
FINE = ("fine_history", "fine_reference", "fine_corrected", "fine_blend", "fine_robust")
ORIGINAL = ("historical_rate", "reference", "corrected", "nearest_face")


def train_shape(roads, dates, faces, events):
    slots = int(max(road.length for road in roads) / STEP)
    count = np.zeros((2, slots), dtype=float)
    exposure = np.zeros_like(count)
    pieces = dict(iter(events.groupby("date")))
    for day, face in zip(dates, faces, strict=True):
        starts = old.original.start_arclength(roads, face)
        n, offs, _ = old.original.make_segments(roads, starts)
        for side in range(2):
            exposure[side, :4 * n[side]] += 1
        if day not in pieces:
            continue
        xy = pieces[day][["local_x_m", "local_y_m"]].to_numpy()
        side, s, d = old.original.project(roads, xy)
        member = old.original.membership(side, s, d, xy[:, 0], face, starts, n, offs, 50)
        valid = member >= 0
        local_bin = np.floor((s[valid] - starts[side[valid]]) / STEP).astype(int)
        np.add.at(count, (side[valid], local_bin), 1)
    # Smooth nearby positions without collapsing the side-specific frequency.
    expected = 0.0065 * np.exp(-np.arange(slots) / 8.0)
    shared = ((gaussian_filter1d(count.sum(axis=0), 1.2, mode="nearest") + 100 * expected) /
              (gaussian_filter1d(exposure.sum(axis=0), 1.2, mode="nearest") + 100))
    shape = ((gaussian_filter1d(count, 1.2, axis=1, mode="nearest") + 50 * shared) /
             (gaussian_filter1d(exposure, 1.2, axis=1, mode="nearest") + 50))
    return shape, {"train_days": len(dates), "counts_per_side": count.sum(axis=1).astype(int).tolist(),
                   "observed_by_bin": count.tolist(), "exposures_by_bin": exposure.tolist()}


def cdf(p):
    return np.r_[0.0, p.cumsum()]


def plans(profiles, budgets, stride=1, include_intermediate=False):
    """Optimize summed held-out budget scores; a larger allocation only extends either route."""
    solutions = {0: (0.0, 0, [])}
    targets = {budget // STEP for budget in budgets}
    sides = len(profiles[0][0]) - 1, len(profiles[0][1]) - 1
    for total in range(stride, max(targets) + 1, stride):
        updated = {}
        for a in range(max(0, total - sides[1]), min(sides[0], total) + 1, stride):
            b = total - a
            earlier = [solutions[prior] for prior in (a - stride, a) if prior in solutions]
            if not earlier:
                continue
            base, balance, path = max(earlier, key=lambda row: (row[0], row[1]))
            benefit = min(left[a] + right[b] for left, right in profiles)
            if total in targets:
                updated[a] = (base + benefit, balance - abs(a - b), [*path, [a, b]])
            else:
                updated[a] = (base, balance, [*path, [a, b]] if include_intermediate else path)
        solutions = updated
    path = max(solutions.values(), key=lambda row: (row[0], row[1]))[2]
    relevant = range(STEP, max(budgets) + 1, STEP) if include_intermediate else budgets
    assert len(path) == len(relevant) and all(sum(p) * STEP == b for p, b in zip(path, relevant))
    return np.array(path) * STEP


def per_side_profile(raw):
    total = sum(profile.sum() for profile in raw)
    return tuple(row / total for row in raw)


def wrap(profiles):
    return [tuple(cdf(row) for row in arm) for arm in profiles]


def shifted(profile, direction):
    shifted_rows = []
    for row in profile:
        move = np.zeros_like(row)
        if direction > 0:
            move[1:] = row[:-1]
        else:
            move[:-1] = row[1:]
        shifted_rows.append(0.6 * row + 0.4 * move)
    return per_side_profile(shifted_rows)


def mass_profiles(grid, data, idx, face, lengths, starts):
    side, arclen, d, x = grid
    adjusted = arclen - starts[side]
    slot = np.floor(adjusted / STEP).astype(int)
    cells = ((slot >= 0) & (slot < 4 * lengths[side]) & (x >= face))
    fields = {}
    for name in ("reference", "corrected"):
        weight = data[f"{name}_xy"][idx].ravel()
        for width in (25, 50, 100):
            raw = []
            for road in range(2):
                accepted = cells & (side == road) & (d <= width)
                raw.append(np.bincount(slot[accepted], weights=weight[accepted], minlength=4 * lengths[road]))
            fields[name, width] = per_side_profile(raw)
    return fields


def plan_day(lengths, original_rate, fine_rate, probability):
    prior = per_side_profile([fine_rate[i, :4 * n] for i, n in enumerate(lengths)])
    coarse = per_side_profile([np.repeat(original_rate[i, :n], 4) for i, n in enumerate(lengths)])
    native = probability["reference", 50]
    corrected = probability["corrected", 50]
    mix = tuple((a + b) / 2 for a, b in zip(prior, corrected))
    variants = [mix, shifted(mix, 1), shifted(mix, -1)]
    variants += [tuple((a + b) / 2 for a, b in zip(prior, probability["corrected", width]))
                 for width in (25, 100)]
    equal = [(steps // 2 // STEP * STEP, steps - steps // 2 // STEP * STEP) for steps in BUDGETS]
    assignments = {"equal_front": np.array(equal),
                   "coarse_history": plans(wrap([coarse]), BUDGETS, 4),
                   "coarse_reference": plans(wrap([native]), BUDGETS, 4),
                   "coarse_corrected": plans(wrap([corrected]), BUDGETS, 4)}
    fine_inputs = {"fine_history": [prior], "fine_reference": [native], "fine_corrected": [corrected],
                   "fine_blend": [mix], "fine_robust": variants}
    curves = {name: plans(wrap(arms), BUDGETS, include_intermediate=True) for name, arms in fine_inputs.items()}
    main_index = np.array(BUDGETS) // STEP - 1
    assignments.update({name: route[main_index] for name, route in curves.items()})
    return assignments, curves


def generate(roads, data, events, history100, history25):
    x = (data["x_edges"][1:] + data["x_edges"][:-1]) / 2
    y = (data["y_edges"][1:] + data["y_edges"][:-1]) / 2
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    coordinate_data = (*old.original.project(roads, xy), xy[:, 0])
    base = {item["date"]: item for item in old.road_fields(roads, data, events, 50, history100)}
    event_sets = dict(iter(events.groupby("date")))
    forecast = []
    for idx, (day, face) in enumerate(zip(data["dates"], data["face_x"], strict=True)):
        starts = old.original.start_arclength(roads, face)
        lengths, offset, segments = old.original.make_segments(roads, starts)
        profile = mass_profiles(coordinate_data, data, idx, face, lengths, starts)
        choice, detail = plan_day(lengths, history100, history25, profile)
        group = event_sets.get(day, events.iloc[:0]).sort_values("event_id")
        if list(group.event_id) != list(base[day]["event_ids"]):
            raise ValueError("Event IDs cannot be paired with the original benchmark")
        observed_xy = group[["local_x_m", "local_y_m"]].to_numpy()
        road, arclen, distance = old.original.project(roads, observed_xy)
        forecast.append({"date": day, "face": float(face), "starts": starts, "seg_lens": lengths,
                         "chosen": choice, "curves": detail, "obs_x": observed_xy[:, 0], "obs_side": road, "obs_s": arclen,
                         "obs_dist": distance, "event_ids": group.event_id.to_numpy(),
                         "previous": base[day]["orders"], "segments": segments})
    return forecast


def score(road, forecast, method, width=50, offset=0.0, mileage=BUDGETS):
    by_day, by_event = [[] for _ in mileage], [[] for _ in mileage]
    for row in forecast:
        shifted_face = row["face"] + offset
        starts = old.original.start_arclength(road, shifted_face) if offset else row["starts"]
        lengths, offsets, _ = old.original.make_segments(road, starts)
        sides = row["obs_side"]
        member = old.original.membership(sides, row["obs_s"], row["obs_dist"], row["obs_x"], shifted_face,
                                         starts, lengths, offsets, width)
        eligible = member >= 0
        origin_member = old.original.membership(sides, row["obs_s"], row["obs_dist"], row["obs_x"], row["face"],
                                                row["starts"], row["seg_lens"],
                                                np.array([0, row["seg_lens"][0]]), width)
        along = row["obs_s"] - row["starts"][sides]
        cumulative = {}
        actual_length = {}
        for budget in sorted(set(BUDGETS) | set(mileage)):
            if method.startswith("original_"):
                order = row["previous"][method.removeprefix("original_")][:budget // 100]
                prefix = np.zeros(2, dtype=int)
                for idx in order:
                    side, segment, _ = row["segments"][idx]
                    prefix[side] = max(prefix[side], (segment + 1) * 100)
                hit = eligible & np.isin(origin_member, order)
                length = int(prefix.sum())
            else:
                if budget in BUDGETS:
                    allocation = row["chosen"][method][BUDGETS.index(budget)]
                else:
                    allocation = row["curves"][method][budget // STEP - 1]
                hit = eligible & (along >= 0) & (along < allocation[sides])
                length = int(allocation.sum())
            cumulative[budget] = hit
            actual_length[budget] = length
        has = np.column_stack([cumulative[budget] for budget in BUDGETS])
        if has.size and np.any(np.diff(has.astype(int), axis=1) < 0):
            raise ValueError("Increasing length dropped a previously reviewed location")
        cost = 100 * (5 - has.sum(axis=1))
        cost[~eligible] = 0
        for i, budget in enumerate(mileage):
            hits = cumulative[budget]
            by_day[i].append({"date": row["date"], "all_events": len(hits), "eligible": int(eligible.sum()),
                              "hits": int(hits.sum()), "length_m": actual_length[budget],
                              "first_cost_m_sum": int(cost.sum())})
            by_event[i].extend({"date": row["date"], "event_id": event_id, "eligible": int(valid), "hit": int(hit)}
                               for event_id, valid, hit in zip(row["event_ids"], eligible, hits, strict=True))
    return [(pd.DataFrame(rows), pd.DataFrame(events)) for rows, events in zip(by_day, by_event, strict=True)]


def support_curve(roads, forecast, method, width, offset):
    hit = np.zeros(400 // STEP, dtype=int)
    eligible_total = 0
    for row in forecast:
        shifted_face = row["face"] + offset
        actual_starts = old.original.start_arclength(roads, shifted_face) if offset else row["starts"]
        number, offsets, _ = old.original.make_segments(roads, actual_starts)
        side = row["obs_side"]
        members = old.original.membership(side, row["obs_s"], row["obs_dist"], row["obs_x"], shifted_face,
                                          actual_starts, number, offsets, width)
        good = members >= 0
        eligible_total += int(good.sum())
        distance = row["obs_s"][good] - row["starts"][side[good]]
        covered = (distance >= 0) & (distance < row["curves"][method][:, side[good]])
        hit += covered.sum(axis=1)
    return {"targets": eligible_total, "budgets_m": list(range(STEP, 401, STEP)), "hits": hit.tolist(),
            "min_m_to_match_400": int((np.flatnonzero(hit == hit[-1])[0] + 1) * STEP)}


def calibrate(roads):
    source = Catalog(roads)
    chronology = pd.read_csv(old.COHORT).query("split == 'train' and eligible == 1 and d2_face_observed == 1").date
    catalogue = old.catalog()
    events = catalogue.loc[catalogue.event_id.isin(source.site.event_ids[source.site.energy_j >= 1e4])]
    prior100, audit100 = old.train_rates(roads, catalogue)
    prior25, audit25 = train_shape(roads, chronology, [source.face(day) for day in chronology], events)
    if sum(audit25["counts_per_side"]) != audit100["eligible_events"]:
        raise ValueError("Training survey support changed under the finer partition")
    data, eval_events = archive("validation")
    forecasts = generate(roads, data, eval_events, prior100, prior25)
    validation = {}
    for method in (*BASES, *FINE):
        stats = [old.stats(x) for x, _ in score(roads, forecasts, method)]
        validation[method] = {"hits": [row["hits"] for row in stats], "eligible": stats[0]["eligible"],
                              "first_cost_m_mean": stats[0]["first_cost_m_mean"]}
    cutoff = validation["coarse_history"]["hits"][-1]
    shortlist = [method for method in validation if validation[method]["hits"][-1] >= cutoff]
    order = sorted(shortlist, key=lambda name: validation[name]["first_cost_m_mean"])
    best_fine = sorted(FINE, key=lambda n: (validation[n]["hits"][-1] < cutoff, validation[n]["first_cost_m_mean"]))[0]
    lock = {"prior100": prior100.tolist(), "prior25": prior25.tolist(), "training": audit25,
            "validation": validation, "selected": order[0], "best_fine": best_fine, "validation_cutoff": cutoff}
    old.write_json(HERE / "locked.json", lock)
    return lock


def replay(roads, lock):
    data, events = archive("evaluation")
    prior100, prior25 = (np.array(lock[k]) for k in ("prior100", "prior25"))
    forecast = generate(roads, data, events, prior100, prior25)
    selected, best_fine = lock["selected"], lock["best_fine"]
    alternatives = [*BASES, *FINE, *("original_" + name for name in ORIGINAL)]
    output = []
    source_ranks = pd.read_csv(old.ENGINEERING / "road/road_sensitivity_summary.csv")
    for width, offset in ((50, 0.0), (25, 0.0), (100, 0.0), (50, -10.0), (50, 10.0)):
        scored = {method: score(roads, forecast, method, width, offset) for method in alternatives}
        section = []
        for method in alternatives:
            for i, (budget, (day, event)) in enumerate(zip(BUDGETS, scored[method], strict=True)):
                stats = {"method": method, "budget_m": budget, **old.stats(day),
                         "days_above_budget": int(day.length_m.gt(budget).sum())}
                if width == 50 and not offset and method in ("original_reference", "original_corrected", "original_nearest_face"):
                    from_archive = source_ranks.query("half_width_m == 50 and budget_m == @budget").iloc[0]
                    assert stats["hits"] == from_archive[f"{method.removeprefix('original_')}_hits"]
                if method in (selected, best_fine):
                    comparisons = {}
                    for base in ("equal_front", "coarse_history", "coarse_reference", "coarse_corrected",
                                 "original_historical_rate"):
                        other_day, other_event = scored[base][i]
                        comparisons[base] = old.paired(other_day, day, other_event, event)
                    stats["comparisons"] = comparisons
                section.append(stats)
        curves = {method: support_curve(roads, forecast, method, width, offset) for method in FINE}
        baseline_daily, baseline_event = scored["coarse_history"][BUDGETS.index(300)]
        benchmark = {}
        for method in (best_fine, "fine_blend", "fine_robust"):
            extra = (225, 250, 275)
            candidates = score(roads, forecast, method, width, offset, mileage=extra)
            benchmark[method] = {length: {"results": old.stats(daily),
                                          **old.paired(baseline_daily, daily, baseline_event, event)}
                                 for length, (daily, event) in zip(extra, candidates, strict=True)}
        output.append({"half_width_m": width, "face_shift_m": offset, "results": section,
                       "curves": curves, "intermediate_vs_coarse_300": benchmark})
    pd.DataFrame([{"date": item["date"], "method": method, "budget_m": budget, "south_m": a, "north_m": b}
                  for item in forecast for method, stages in item["chosen"].items()
                  for budget, (a, b) in zip(BUDGETS, stages, strict=True)]).to_csv(HERE / "routes_6306.csv", index=False)
    return {"locked_policy": selected, "best_fine": best_fine, "scenarios": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "evaluate"))
    args = parser.parse_args()
    roads, _, _ = old.original.read_road_edges()
    if args.stage == "calibrate":
        lock = calibrate(roads)
        print(json.dumps({key: lock[key] for key in ("selected", "best_fine", "validation")}, indent=2))
    else:
        lock = json.loads((HERE / "locked.json").read_text(encoding="utf-8"))
        result = replay(roads, lock)
        old.write_json(HERE / "results.json", result)
        for method in (*BASES, *FINE, *("original_" + name for name in ORIGINAL)):
            rows = [row for row in result["scenarios"][0]["results"] if row["method"] == method]
            print(method, [x["hits"] for x in rows], [round(x["mean_m_per_day"], 2) for x in rows])


if __name__ == "__main__":
    main()
