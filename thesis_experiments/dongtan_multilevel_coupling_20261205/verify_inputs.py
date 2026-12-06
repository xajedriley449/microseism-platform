"""Verify the existing donor catalogues and frozen 6306 evaluation cohorts."""

from collections import Counter
from csv import DictReader
from datetime import date
from hashlib import file_digest, sha256 as hash_bytes
import json
from pathlib import Path


OUTPUT = Path(__file__).resolve().parent
WORKSPACE = OUTPUT.parent
PROJECT = WORKSPACE / "chazhi_6306_new6"
STRICT = PROJECT / "results/strict_d2_history_100j_v1"
TRANSFER = WORKSPACE / "dongtan_followup_20261204/transfer/results"
ARCHIVES = Path("D:/workspace/python/data/dongtan")


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def band(energy):
    edges = (100, 1_000, 10_000, 100_000)
    return sum(energy >= edge for edge in edges)


def summaries():
    rows = read_rows(TRANSFER / "historical_catalogue_audit.csv")
    assert len(rows) == 9647 and len({row["event_id"] for row in rows}) == len(rows)
    assert len({tuple(row[key] for key in ("timestamp", "world_x_m", "world_y_m", "z_m", "energy_j"))
                for row in rows}) == len(rows)
    faces = {}
    for face in ("6304", "6305", "6303"):
        selected = [row for row in rows if row["face"] == face]
        mapped = [row for row in selected if row["in_map"] == "True"]
        days = sorted({row["day"] for row in mapped})
        span = (date.fromisoformat(days[-1]) - date.fromisoformat(days[0])).days + 1
        histogram = Counter(band(float(row["energy_j"])) for row in mapped)
        faces[face] = {"candidates": len(selected), "in_domain": len(mapped),
                       "first_event_day": days[0], "last_event_day": days[-1],
                       "event_days_in_domain": len(days), "days_without_records": span - len(days),
                       "energy_band_counts": [histogram[level] for level in range(5)]}
    assert sum(item["in_domain"] for item in faces.values()) == 9640
    assert [sum(item["energy_band_counts"][level] for item in faces.values()) for level in range(5)] == [
        448, 3336, 4788, 809, 259
    ]

    sets = {}
    baseline = read_rows(STRICT / "event_scores.csv")
    for key in ("validation", "evaluation"):
        cohort = [row for row in baseline if row["split"] == key and row["model"] == "KDE"]
        ids = {row["event_id"] for row in cohort}
        assert len(ids) == len(cohort)
        for model in ("three_view", "xy_yz"):
            paired = [row["event_id"] for row in baseline if row["split"] == key and row["model"] == model]
            assert len(paired) == len(ids) and set(paired) == ids
        sets[key] = {"events": len(ids), "D": sum(int(row["band"]) == 3 for row in cohort),
                     "event_dates": len({row["date"] for row in cohort}),
                     "id_digest": hash_bytes("\n".join(sorted(ids)).encode()).hexdigest()}
    assert [sets[key]["events"] for key in ("validation", "evaluation")] == [36, 139]
    assert [sets[key]["D"] for key in ("validation", "evaluation")] == [6, 10]

    extension = [row for row in read_rows(STRICT / "extension_93days/event_scores.csv") if row["model"] == "KDE"]
    assert len({row["event_id"] for row in extension}) == len(extension) == 10
    assert len({row["date"] for row in extension}) == 8 and sum(int(row["band"]) == 3 for row in extension) == 1
    return {"energy_edges_j": [100, 1_000, 10_000, 100_000], "historical_donors": faces,
            "target_6306_baseline": sets, "target_6306_extension": {"events": 10, "D": 1, "event_dates": 8},
            "scope": "Dates without a record do not establish monitoring uptime or zero incident rates."}


def main():
    result = summaries()
    prior_protocol = json.loads((TRANSFER / "protocol.json").read_text(encoding="utf-8"))
    for name in prior_protocol["sources_sha256"]:
        assert sha256(Path(name)) == prior_protocol["sources_sha256"][name], name
    frozen_protocol = json.loads((STRICT / "protocol.json").read_text(encoding="utf-8"))
    assert frozen_protocol["time_rule"] == "Catalog D−10…D−2, reports D−8…D−2"
    assert frozen_protocol["training_setup"]["history_cut"]["minimum_energy_j_inclusive"] == 100.0
    inputs = (ARCHIVES / "6303-1.xls", ARCHIVES / "6305.xls", TRANSFER / "historical_catalogue_audit.csv",
              TRANSFER / "monthly_cad_fronts.csv", PROJECT / "data/source/events_local.csv",
              PROJECT / "config/domain.json", STRICT / "protocol.json", STRICT / "event_scores.csv",
              STRICT / "extension_93days/event_scores.csv")
    result["selected_input_sha256"] = {str(path): sha256(path) for path in inputs}
    receipt = OUTPUT / "输入核验.json"
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified 9,640 in-domain donor records, 36/139 locked 6306 event IDs, and 10 extension IDs. {receipt}")


if __name__ == "__main__":
    main()
