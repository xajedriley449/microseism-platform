"""Compare existing frozen checkpoints and the matched baselines on identical units."""

from collections import defaultdict
from datetime import date
from math import log

from .catalog import CELL_M, ROOT, read_csv
from .run import OUT, bootstrap, write_csv


def count_rows():
    rows = []
    for row in read_csv(ROOT / "existing_1208_count" / "daily_6306.csv"):
        n = int(row["n_cd"])
        mu = float(row["h0_mu_ensemble"])
        rows.append({
            "date": date.fromisoformat(row["date"]), "n_cd": n, "model": "existing_frozen_H0",
            "count_nll": float(row["h0_ensemble_poisson_nll"]), "count_ae": abs(n - mu),
            "strict": not bool(row["blank_catalog_history_days"]),
        })
    return rows


def main():
    n_events = [
        row for row in read_csv(ROOT / "existing_6306_xy" / "event_metrics.csv")
        if row["arm"] == "6306_N_frozen_ensemble" and row["split"] == "evaluation"
    ]
    assert len(n_events) == len({r["event_id"] for r in n_events}) == 105
    source_event_keys = {(r["date"], r["event_id"]) for r in n_events}
    by_date = defaultdict(list)
    for row in n_events:
        by_date[row["date"]].append(row)
    primary = read_csv(OUT / "daily_predictions.csv")
    baseline_events = defaultdict(set)
    for row in read_csv(OUT / "event_metrics.csv"):
        if row["face"] == "1208":
            baseline_events[row["model"]].add((row["date"], row["event_id"]))
    count = count_rows()
    pairs = []
    for baseline in ("history9", "frozen_xy", "frozen_relative", "local_xy"):
        assert baseline_events[baseline] == source_event_keys
        n_by_day, base_by_day = [], []
        for r in primary:
            if r["face"] != "1208" or r["model"] != baseline:
                continue
            n = int(r["n_cd"])
            events = by_date[r["date"]]
            assert len(events) == n
            key = {"date": date.fromisoformat(r["date"]), "n_cd": n}
            n_by_day.append({
                **key, "model": "existing_frozen_N",
                # The original N export reports loss for density per square metre.
                "space_nll_sum": sum(float(e["density_nll"]) - log(CELL_M ** 2) for e in events),
                "hit_5%": sum(e["hit_5"] == "True" for e in events),
                "hit_10%": sum(e["hit_10"] == "True" for e in events),
            })
            base_by_day.append({**key, "model": baseline,
                                **{f: float(r[f]) for f in ("space_nll_sum", "hit_5%", "hit_10%")}})
        pairs.extend(bootstrap("1208", "primary", f"frozen_N_minus_{baseline}", n_by_day, base_by_day, {
            "xy_nll_per_cd": ("space_nll_sum", "event"), "hit_5%": ("hit_5%", "event"),
            "hit_10%": ("hit_10%", "event"),
        }))
        base_count = [{
            "date": date.fromisoformat(r["date"]), "model": baseline, "n_cd": int(r["n_cd"]),
            "count_nll": float(r["count_nll"]), "count_ae": float(r["count_ae"]),
        } for r in primary if r["face"] == "6306" and r["model"] == baseline]
        for sample, only_complete in (("primary", False), ("nonempty_9day_history", True)):
            dates = {r["date"] for r in count if not only_complete or r["strict"]}
            pairs.extend(bootstrap("6306", sample, f"frozen_H0_minus_{baseline}",
                [r for r in count if r["date"] in dates], [r for r in base_count if r["date"] in dates], {
                    "count_nll_per_day": ("count_nll", "day"), "mae_per_day": ("count_ae", "day"),
                }))
    write_csv("existing_checkpoint_paired.csv", pairs)


if __name__ == "__main__":
    main()
