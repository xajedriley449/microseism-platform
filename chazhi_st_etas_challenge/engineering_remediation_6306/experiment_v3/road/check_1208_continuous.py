"""Transfer check for historical-rate route allocation using existing 1208 sources."""
import json

import numpy as np
import pandas as pd

from continuous_review import HERE, STEP, BUDGETS, old, train_shape, per_side_profile, plans, score, support_curve, wrap
from check_1208_geometry import SOURCE, read_roads
from replay_1208_road import geometry, history


def main():
    registration = json.loads((SOURCE / "cad_registration.json").read_text(encoding="utf-8"))
    roads, _ = read_roads(registration)
    calendar = pd.read_csv(old.HERE / "1208_geometry_days.csv").query("status == 'usable'")
    targets = pd.read_csv(old.HERE / "1208_geometry_events.csv")
    parts = geometry(roads, calendar, targets)
    rates100, _, _ = history(parts)
    train = calendar.loc[calendar.split.eq("train")]
    catalog = pd.read_csv(SOURCE / "events_local.csv").query("energy_j >= 10000").copy()
    catalog["date"] = catalog.timestamp.str[:10]
    rates25, diagnostics = train_shape(roads, train.date, train.face_x_m, catalog)
    if sum(diagnostics["counts_per_side"]) != 13 or len(train) != 200:
        raise ValueError("1208 roadway support has changed")
    forecasts = []
    part_by_day = {row["date"]: row for row in parts}
    catalog = catalog.set_index("event_id")
    for row in calendar.loc[calendar.split.eq("evaluation")].itertuples():
        part = part_by_day[row.date]
        runs = part["number"]
        hist100 = per_side_profile([np.repeat(rates100[i, :n], 4) for i, n in enumerate(runs)])
        hist25 = per_side_profile([rates25[i, :4 * n] for i, n in enumerate(runs)])
        curve = plans(wrap([hist25]), BUDGETS, include_intermediate=True)
        allocations = {"coarse_history": plans(wrap([hist100]), BUDGETS, 4),
                       "fine_history": curve[np.array(BUDGETS) // STEP - 1]}
        events = list(part["event_ids"])
        loc = catalog.loc[events, ["local_x_m", "local_y_m"]].to_numpy()
        side, s, d = old.original.project(roads, loc)
        matched = old.original.membership(side, s, d, loc[:, 0], part["face"], part["starts"], part["number"],
                                          part["offsets"], 50)
        np.testing.assert_array_equal(matched, part["measured"])
        original = np.array([rates100[i, n] for i, n, _ in part["segments"]])
        dist = np.array([abs(line.interpolate(0.5, normalized=True).x - part["face"]) for _, _, line in part["segments"]])
        order = np.lexsort((np.arange(len(dist)), dist, -original))
        forecasts.append({"date": row.date, "face": row.face_x_m, "starts": part["starts"], "seg_lens": runs,
                          "chosen": allocations, "curves": {"fine_history": curve},
                          "previous": {"historical_rate": order}, "segments": part["segments"],
                          "obs_x": loc[:, 0], "obs_side": side, "obs_s": s, "obs_dist": d, "event_ids": events})
    coarse = score(roads, forecasts, "coarse_history")
    fine = score(roads, forecasts, "fine_history")
    results = []
    old_choices = score(roads, forecasts, "original_historical_rate")
    for budget, (base, event_base), (new, event_new), (old_day, _) in zip(BUDGETS, coarse, fine, old_choices, strict=True):
        results.append({"budget_m": budget, "coarse": old.stats(base), "fine": old.stats(new),
                        "old_discrete": {**old.stats(old_day), "days_above_budget": int(old_day.length_m.gt(budget).sum())},
                        "fine_vs_coarse": old.paired(base, new, event_base, event_new)})
    output = {"fixed_budgets": results, "continuous_fine_history": support_curve(roads, forecasts, "fine_history", 50, 0.0)}
    old.write_json(HERE / "1208_route_results.json", output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
