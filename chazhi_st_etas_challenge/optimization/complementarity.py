"""Check whether the frozen three-view and Route 3 space forecasts have complementary successes."""

import csv
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
EVENTS = HERE.parent / "results/event_forecasts.csv"
REFERENCES = {"6306": "T_D2", "1208": "XYZ_MS_replayed"}


def main():
    with EVENTS.open(encoding="utf-8-sig", newline="") as stream:
        incoming = list(csv.DictReader(stream))
    summary = []
    for site, reference in REFERENCES.items():
        methods = {}
        for method in (reference, "route3"):
            rows = [row for row in incoming if (row["site"], row["cohort"], row["method"]) == (site, "common", method)]
            methods[method] = {(row["date"], row["event_id"]): row for row in rows}
            if len(methods[method]) != len(rows):
                raise ValueError(f"Duplicated observation key in {site}/{method}")
        if methods[reference].keys() != methods["route3"].keys():
            raise ValueError(f"Frozen models cover different observations at {site}")
        results = {"1%": Counter(), "2.5%": Counter(), "Mass NLL": Counter()}
        for key, three_view in methods[reference].items():
            route3 = methods["route3"][key]
            for field in ("source_row", "ix", "iy", "iz", "voxel_volume_m3"):
                if three_view[field] != route3[field]:
                    raise ValueError(f"Observation {field} mismatch at {site}/{key}")
            for budget, field in (("1%", "hit_1"), ("2.5%", "hit_2p5")):
                hits = int(float(three_view[field])), int(float(route3[field]))
                results[budget][hits] += 1
            p_t, p_r = float(three_view["mass_nll"]), float(route3["mass_nll"])
            results["Mass NLL"][p_t < p_r, p_r < p_t] += 1
        for metric, counter in results.items():
            summary.append({"site": site, "reference": reference, "metric": metric,
                            "n_events": len(methods[reference]), "three_view_only": counter[1, 0],
                            "route3_only": counter[0, 1], "both": counter[1, 1],
                            "neither_or_tied": counter[0, 0]})
    with (HERE / "complementarity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
