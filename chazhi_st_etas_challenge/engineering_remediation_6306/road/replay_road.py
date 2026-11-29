"""Validation-locked roadway review ranking and variable-mileage decisions."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta


HERE = Path(__file__).resolve().parent
ENGINEERING = HERE.parents[1] / "engineering_ppt_6306"
SHARED = HERE.parent / "shared"
WORKSPACE = HERE.parents[2]
COHORT = WORKSPACE / "chazhi_st_event_process/results/v3_marked_process/6306/cohort.csv"
MINING = WORKSPACE / "chazhi_6306_new6/data/reference/mining_positions_calibrated.csv"
MAIN_WIDTH = 50.0
WIDTHS = (25.0, MAIN_WIDTH, 100.0)
RANKERS = ("reference", "corrected", "nearest_face", "historical_rate",
           "reference_history", "corrected_history", "equal_fields")
BLOCKS = (1, 2, 3, 4)

sys.path.insert(0, str(ENGINEERING / "road"))
import analyse_road as original


def catalog():
    frame = pd.read_csv(original.CATALOGUE)
    frame["date"] = frame.timestamp.str[:10]
    return frame


def train_rates(roads, frame):
    sys.path.insert(0, str(WORKSPACE / "chazhi_st_event_process"))
    from catalog import load_site

    cohort = pd.read_csv(COHORT)
    train = cohort.loc[cohort.split.eq("train") & cohort.eligible.eq(1) &
                       cohort.d2_face_observed.eq(1)].set_index("date")
    positions = pd.read_csv(MINING).set_index("source_day")
    site = load_site("6306")
    source_dates = np.array([day.isoformat() for day in site.dates])[site.times.astype(int)]
    use_event = np.isin(source_dates, train.index) & (site.energy_j >= 1e4)
    usable = frame.loc[frame.event_id.isin(site.event_ids[use_event])]
    np.testing.assert_array_equal(usable.groupby("date").size().reindex(train.index, fill_value=0), train.n_cd)
    xy = usable[["local_x_m", "local_y_m"]].to_numpy()
    projected = original.project(roads, xy)
    piece = usable.groupby("date").indices
    slots = max(int(road.length // original.LENGTH_M) for road in roads)
    exposures = np.zeros((len(roads), slots), dtype=int)
    counts = np.zeros_like(exposures)
    for day in train.index:
        source = positions.loc[(pd.Timestamp(day) - pd.Timedelta(days=2)).date().isoformat()]
        if source.chainage_status != "reported_valid":
            raise ValueError(f"Invalid training D-2 reference for {day}")
        face = float(source.face_u_m)
        starts = original.start_arclength(roads, face)
        number, offsets, segments = original.make_segments(roads, starts)
        for road, number_of_segments in enumerate(number):
            exposures[road, :number_of_segments] += 1
        had = piece.get(day, np.empty(0, dtype=int))
        labels = original.membership(*(col[had] for col in projected), xy[had, 0], face, starts, number,
                                     offsets, MAIN_WIDTH)
        for label in labels[labels >= 0]:
            road, index, _ = segments[label]
            counts[road, index] += 1

    rates_pool = (counts.sum(axis=0) + 1.0) / (exposures.sum(axis=0) + 100.0)
    rates = (counts + 50.0 * rates_pool) / (exposures + 50.0)
    info = {"first_date": train.index.min(), "last_date": train.index.max(), "days": len(train),
            "all_catalog_events": len(usable), "eligible_events": int(counts.sum()),
            "counts": counts.tolist(), "exposures": exposures.tolist(), "rates": rates.tolist()}
    return rates, info


def road_fields(roads, data, events, width, historical_rates):
    dates = data["dates"].astype(str)
    events = events.sort_values(["date", "event_id"]).reset_index(drop=True)
    if not events.date.isin(dates).all() or not events.date.eq(events.timestamp.str[:10]).all():
        raise ValueError("Observation IDs and targets do not coincide")
    for name in ("reference", "corrected"):
        np.testing.assert_allclose(data[f"{name}_xy"].sum(axis=(1, 2)), 1.0, atol=1e-6)
    x = (data["x_edges"][1:] + data["x_edges"][:-1]) / 2.0
    y = (data["y_edges"][1:] + data["y_edges"][:-1]) / 2.0
    xy = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    cell_projection = original.project(roads, xy)
    event_xy = events[["local_x_m", "local_y_m"]].to_numpy()
    event_projection = original.project(roads, event_xy)
    pieces = events.groupby("date").indices
    forecasts = []
    for idx, (day, face) in enumerate(zip(dates, data["face_x"], strict=True)):
        starts = original.start_arclength(roads, face)
        number, offsets, segments = original.make_segments(roads, starts)
        members = original.membership(*cell_projection, xy[:, 0], face, starts, number, offsets, width)
        cell_kept = members >= 0
        labels = members[cell_kept]
        raw = {name: np.bincount(labels, data[f"{name}_xy"][idx].ravel()[cell_kept], minlength=len(segments))
               for name in ("reference", "corrected")}
        totals = {name: float(arr.sum()) for name, arr in raw.items()}
        if not all(mass > 0.0 for mass in totals.values()):
            raise ValueError(f"Empty roadway support on {day}")
        ref, cor = (raw[name] / totals[name] for name in ("reference", "corrected"))
        distance = np.array([abs(line.interpolate(0.5, normalized=True).x - face) for _, _, line in segments])
        proximity = np.exp(-distance / original.LENGTH_M)
        hist = np.array([historical_rates[side, rank] for side, rank, _ in segments])
        hist /= hist.sum()
        probabilities = {"reference": ref, "corrected": cor, "nearest_face": proximity / proximity.sum(),
                         "historical_rate": hist, "reference_history": (ref + hist) / 2.0,
                         "corrected_history": (cor + hist) / 2.0, "equal_fields": (ref + cor) / 2.0}
        orders = {name: np.lexsort((np.arange(len(segments)), distance, -prob))
                  for name, prob in probabilities.items()}
        avg_mass = np.mean(list(totals.values()))
        volume = {"reference": totals["reference"], "corrected": totals["corrected"], "nearest_face": avg_mass,
                  "historical_rate": avg_mass, "reference_history": totals["reference"],
                  "corrected_history": totals["corrected"], "equal_fields": avg_mass}
        expected = {name: data["mu"][idx] * volume[name] * prob[orders[name]]
                    for name, prob in probabilities.items()}
        labels_in_frame = pieces.get(day, np.empty(0, dtype=int))
        measured = original.membership(*(col[labels_in_frame] for col in event_projection),
                                       event_xy[labels_in_frame, 0], face, starts, number, offsets, width)
        forecasts.append({"date": day, "orders": orders, "expected": expected, "measured": measured,
                          "event_ids": events.event_id.to_numpy()[labels_in_frame]})
    return forecasts


def score(forecasts, ranker, blocks, threshold=None):
    rows, events = [], []
    for day in forecasts:
        order = day["orders"][ranker]
        rank = np.argsort(order)[np.maximum(day["measured"], 0)] + 1
        eligible = day["measured"] >= 0
        rank[~eligible] = 0
        length = blocks
        if threshold is not None:
            length = 2 + int((day["expected"][ranker][2:4] >= threshold).sum())
        hit = eligible & (rank <= length)
        rows.append({"date": day["date"], "all_events": len(rank), "eligible": int(eligible.sum()),
                     "hits": int(hit.sum()), "length_m": length * 100,
                     "first_cost_m_sum": int(np.minimum(rank, 5).sum()) * 100})
        events.extend({"date": day["date"], "event_id": event_id, "eligible": int(yes),
                       "rank": int(where), "hit": int(found)}
                      for event_id, yes, where, found in zip(day["event_ids"], eligible, rank, hit, strict=True))
    return pd.DataFrame(rows), pd.DataFrame(events)


def lock_rule(forecasts):
    rows = []
    for name in RANKERS:
        scores, _ = score(forecasts, name, 4)
        rows.append({"method": name, "hits": int(scores.hits.sum()), "eligible": int(scores.eligible.sum()),
                     "first_cost_m_sum": int(scores.first_cost_m_sum.sum())})
    if not rows[0]["eligible"]:
        raise ValueError("No validation roadway event eligible")
    selection = min(rows, key=lambda row: row["first_cost_m_sum"])["method"]
    corrected_400 = next(row["hits"] for row in rows if row["method"] == "corrected")
    hit_requirement = int(np.ceil(0.95 * corrected_400))
    adapted = {}
    for name in dict.fromkeys(("corrected", selection)):
        expected = np.concatenate([day["expected"][name][2:4] for day in forecasts])
        thresholds = [0.0, *np.nextafter(np.unique(expected), np.inf).tolist()]
        possible = []
        for threshold in thresholds:
            length = 0
            hits = 0
            for day in forecasts:
                n_select = 2 + int((day["expected"][name][2:4] >= threshold).sum())
                length += n_select * 100
                hits += np.isin(day["measured"], day["orders"][name][:n_select]).sum()
            if hits >= hit_requirement:
                possible.append((length, -int(hits), threshold))
        if possible:
            length, negative_hits, threshold = min(possible)
            adapted[name] = {"threshold": threshold, "validation_m": length,
                             "validation_hits": -negative_hits, "meets_target": True}
        else:
            scores, _ = score(forecasts, name, 4)
            adapted[name] = {"threshold": 0.0, "validation_m": int(scores.length_m.sum()),
                             "validation_hits": int(scores.hits.sum()), "meets_target": False}
    return {"rank_selection": selection, "validation_rank_cost": rows, "adaptive": adapted,
            "min_validation_hits_for_both": hit_requirement}


def stats(frame):
    return {"dates": len(frame), "events": int(frame.all_events.sum()), "eligible": int(frame.eligible.sum()),
            "hits": int(frame.hits.sum()), "meters": int(frame.length_m.sum()),
            "mean_m_per_day": float(frame.length_m.mean()),
            "first_cost_m_mean": float(frame.first_cost_m_sum.sum() / frame.eligible.sum())}


def paired(baseline, revised, baseline_events, revised_events):
    if not baseline.date.equals(revised.date) or not baseline.eligible.equals(revised.eligible):
        raise ValueError("Cannot pair different road measurement calendars")
    if not baseline_events.event_id.equals(revised_events.event_id):
        raise ValueError("Cannot pair road coverage for different event IDs")
    dates = pd.to_datetime(baseline.date)
    difference = (revised[["hits", "length_m", "first_cost_m_sum"]] -
                  baseline[["hits", "length_m", "first_cost_m_sum"]]).to_numpy()
    denominator = baseline.eligible.to_numpy()
    days = baseline.date.shape[0]
    scale = np.array([denominator.sum(), days, denominator.sum()])
    settings = (("14d", (dates - dates.iloc[0]).dt.days // 14), ("month", dates.dt.to_period("M")))
    intervals = {}
    for label, block in settings:
        _, codes = np.unique(block, return_inverse=True)
        per_block = np.stack([np.bincount(codes, weights=n) for n in difference.T], axis=1)
        block_eligible = np.bincount(codes, weights=denominator)
        block_days = np.bincount(codes)
        rng = np.random.default_rng(6306)
        indices = rng.integers(0, len(block_days), size=(20000, len(block_days)))
        eligible_n = block_eligible[indices].sum(axis=1)
        days_n = block_days[indices].sum(axis=1)
        take = eligible_n > 0
        denom = np.column_stack([eligible_n[take], days_n[take], eligible_n[take]])
        samples = per_block[indices[take]].sum(axis=1) / denom
        intervals[label] = np.quantile(samples, [0.025, 0.975], axis=0).T.tolist()
    gains = int(((revised_events.hit == 1) & (baseline_events.hit == 0)).sum())
    losses = int(((revised_events.hit == 0) & (baseline_events.hit == 1)).sum())
    n = int(denominator.sum())
    miss_upper = float(beta.ppf(0.95, losses + 1, n - losses)) if losses < n else 1.0
    return {"delta_columns": ["coverage", "mean_m_per_day", "mean_first_cost_m"],
            "delta": (difference.sum(axis=0) / scale).tolist(), "paired_95_ci": intervals,
            "gained_events": gains, "lost_events": losses,
            "upper_95_percent_loss_probability_independent_events": miss_upper}


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_calibration(roads, events):
    validation_path = SHARED / "validation_marginals.npz"
    validation_event_path = SHARED / "validation_events.csv"
    validation_data = dict(np.load(validation_path))
    validation_ids = pd.read_csv(validation_event_path)[["date", "event_id"]]
    validation_events = validation_ids.merge(events.drop(columns="date"), on="event_id", validate="one_to_one")
    if len(validation_data["dates"]) != 119 or len(validation_events) != 33:
        raise ValueError("Unexpected validation archive")
    historical, training = train_rates(roads, events)
    if training["last_date"] >= min(validation_data["dates"]):
        raise ValueError("Training overlaps validation")
    validation = road_fields(roads, validation_data, validation_events, MAIN_WIDTH, historical)
    rules = lock_rule(validation)
    rules.update({"training": training, "validation_days": len(validation), "validation_events": len(validation_events),
                  "validation_first_date": str(min(validation_data["dates"])),
                  "validation_last_date": str(max(validation_data["dates"])),
                  "validation_field_sha256": checksum(validation_path),
                  "validation_event_sha256": checksum(validation_event_path)})
    write_json(HERE / "locked_rule.json", rules)
    return rules


def run_evaluation(roads, lock):
    data = dict(np.load(original.MARGINALS))
    dates = data["dates"].astype(str)
    events = original.event_frame()
    if len(dates) != 254 or min(dates) <= lock["validation_last_date"]:
        raise ValueError("Historical test must follow the separate validation calendar")
    historical = np.array(lock["training"]["rates"])
    output, all_days, all_events = [], [], []
    parity = pd.read_csv(ENGINEERING / "road/road_sensitivity_summary.csv")
    chosen = lock["rank_selection"]
    for width in WIDTHS:
        forecasts = road_fields(roads, data, events, width, historical)
        fixed = {(name, blocks): score(forecasts, name, blocks) for name in RANKERS for blocks in BLOCKS}
        adaptive = {name: score(forecasts, name, 4, rule["threshold"]) for name, rule in lock["adaptive"].items()}
        results = [("fixed", name, blocks * 100, value) for (name, blocks), value in fixed.items()]
        results += [("adaptive", name, None, value) for name, value in adaptive.items()]
        for mode, name, limit_m, (daily, individual) in results:
            all_days.append(daily.assign(mode=mode, method=name, limit_m=limit_m, width=width))
            all_events.append(individual.assign(mode=mode, method=name, limit_m=limit_m, width=width))
            combined = {"width_m": width, "mode": mode, "method": name, "limit_m": limit_m, **stats(daily)}
            if mode == "fixed" and name in ("reference", "corrected", "nearest_face"):
                old = parity.loc[parity.budget_m.eq(limit_m) & parity.half_width_m.eq(width)].iloc[0]
                assert combined["hits"] == old[f"{name}_hits"] and combined["eligible"] == old.eligible
            if mode == "adaptive":
                for blocks in (3, 4):
                    base_daily, base_events = fixed[("corrected", blocks)]
                    combined[f"versus_fixed_corrected_{blocks * 100}"] = paired(
                        base_daily, daily, base_events, individual)
            output.append(combined)
        for challenger in dict.fromkeys(("corrected", chosen)):
            for blocks in BLOCKS:
                daily, individual = fixed[(challenger, blocks)]
                for name in ("reference", "nearest_face"):
                    base_daily, base_events = fixed[(name, blocks)]
                    output.append({"width_m": width, "mode": "fixed_pair", "method": challenger,
                                   "baseline": name, "limit_m": blocks * 100,
                                   **paired(base_daily, daily, base_events, individual)})
    pd.concat(all_days, ignore_index=True).to_csv(HERE / "daily_replay.csv", index=False)
    pd.concat(all_events, ignore_index=True).to_csv(HERE / "event_replay.csv", index=False)
    write_json(HERE / "road_remediation_results.json",
               {"lock_sha256": checksum(HERE / "locked_rule.json"), "historical_fields_sha256": checksum(original.MARGINALS),
                "provenance": "Same 254-date historical test used in the engineering review, after separate validation locking.",
                "dates": [str(min(dates)), str(max(dates))], "results": output})
    return [row for row in output if row["width_m"] == MAIN_WIDTH]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("calibrate", "evaluate"))
    args = parser.parse_args()
    roads, _, _ = original.read_road_edges()
    if args.action == "calibrate":
        output = run_calibration(roads, catalog())
    else:
        rules = json.loads((HERE / "locked_rule.json").read_text(encoding="utf-8"))
        output = run_evaluation(roads, rules)
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
