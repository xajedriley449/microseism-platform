"""Archive-only transfer check of the simpler roadway Poisson head in 1208."""
import json

import numpy as np
import pandas as pd

from replay_road_head import HERE, old, fit_count
from check_1208_geometry import SOURCE, read_roads
from replay_1208_road import geometry, history


def features(part):
    side = np.array([s for s, _, _ in part["segments"]], dtype=float)
    distance = np.log1p(np.array([i for _, i, _ in part["segments"]], dtype=float))
    return np.column_stack([side, distance, side * distance])


def main():
    registration = json.loads((SOURCE / "cad_registration.json").read_text(encoding="utf-8"))
    roads, _ = read_roads(registration)
    calendar = pd.read_csv(old.HERE / "1208_geometry_days.csv")
    targets = pd.read_csv(old.HERE / "1208_geometry_events.csv")
    parts = geometry(roads, calendar, targets)
    rates, counts, _ = history(parts)
    train = [part for part in parts if part["split"] == "train"]
    x = np.concatenate([features(part) for part in train])
    y = np.concatenate([np.bincount(part["measured"][part["measured"] >= 0],
                                   minlength=len(part["segments"])) for part in train])
    assert len(train) == 200 and y.sum() == counts.sum() == 13
    mean, scale = x.mean(axis=0), x.std(axis=0)
    beta = fit_count(((x - mean) / scale).clip(-4, 4), y)
    previous = json.loads((old.HERE / "1208_external_results.json").read_text(encoding="utf-8"))
    results = {}
    for split in ("validation", "evaluation"):
        replay = []
        for part in (piece for piece in parts if piece["split"] == split):
            x = ((features(part) - mean) / scale).clip(-4, 4)
            historical = np.array([rates[side, slot] for side, slot, _ in part["segments"]])
            dist = np.array([abs(line.interpolate(0.5, normalized=True).x - part["face"])
                             for _, _, line in part["segments"]])
            score = {"static_count": x @ beta, "historical_rate": historical, "nearest_face": -dist}
            orders = {name: np.lexsort((np.arange(len(dist)), dist, -rank)) for name, rank in score.items()}
            replay.append({**part, "orders": orders})
        scorebook = {(method, blocks): old.score(replay, method, blocks)
                     for method in score for blocks in (1, 2, 3, 4)}
        summary = []
        for (method, blocks), (daily, _) in scorebook.items():
            row = {"method": method, "budget_m": blocks * 100, **old.stats(daily)}
            summary.append(row)
            if split == "evaluation" and method != "static_count":
                past = next(p for p in previous["by_budget"] if p["method"] == method and p["review_m"] == blocks * 100)
                assert row["hits"] == past["hits"] and row["eligible"] == past["eligible"]
        results[split] = summary
    results.update({"local_train_dates": len(train), "local_train_events_in_corridor": int(y.sum()),
                    "baseline_reference_and_threeview": [row for row in previous["by_budget"]
                                                         if row["method"] in ("reference", "corrected")]})
    old.write_json(HERE / "1208_transfer.json", results)


if __name__ == "__main__":
    main()
