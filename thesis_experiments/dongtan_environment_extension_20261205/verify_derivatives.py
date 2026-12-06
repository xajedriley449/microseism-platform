"""Check independent experiment branches against the same archived 6306 events."""

from csv import DictReader
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent / "chazhi_6306_new6"
STRICT = PROJECT / "results/strict_d2_history_100j_v1"
ENCODER = PROJECT / "results/d2_encoder_ablation"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(DictReader(file))


def keys(rows):
    return {(row["split"], row.get("event_id", row.get("id"))): row for row in rows}


def verify_model(table, name, archived, score="xyz_density_nll", subset=False):
    rows = [row for row in table if row["model"] == name]
    pairs = keys(rows)
    assert len(pairs) == len(rows)
    if subset:
        assert pairs.keys() <= archived.keys()
    else:
        assert pairs.keys() == archived.keys()
    errors = []
    for key, row in pairs.items():
        before = archived[key]
        assert all(row[column] == before[column] for column in ("date", "band", "hit_1pct", "hit_5pct"))
        errors.append(abs(float(row[score]) - float(before["xyz_density_nll"])))
    assert max(errors) < 1e-4
    return {"same_events": len(errors), "maximum_nll_error": max(errors), "coverage_mismatches": 0}


def numeric_group(table, model, split, value="xyz_density_nll"):
    selected = [row for row in table if row["model"] == model and row["split"] == split]
    return len(selected), np.mean([float(row[value]) for row in selected]), sum(int(row["hit_1pct"]) for row in selected)


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def verify_interaction(directory, base, compared):
    sources = read(directory / "scores.csv")
    receipt = json.loads((directory / "locked_weights.json").read_text(encoding="utf-8"))
    for chosen, scores in receipt["choices"].values():
        assert chosen == float(min(scores, key=lambda item: (scores[item], float(item))))
    for row in read(directory / "summary.csv"):
        filter_rows = [item for item in sources if item["split"] == row["split"] and
                       item["model"] == row["base_model"] and item["prior"] == row["prior"]]
        expected = {event["event_id"]: event for event in base if event["split"] == row["split"] and
                    event["model"] == row["base_model"]}
        assert {item["event_id"] for item in filter_rows} == expected.keys()
        assert len(filter_rows) == int(row["events"])
        assert abs(np.mean([float(item["nll"]) for item in filter_rows]) - float(row["density_nll"])) < 1e-12
        if row["prior"] == "none":
            assert float(row["alpha"]) == 0
            assert all(abs(float(item["nll"]) - float(expected[item["event_id"]]["nll"])) < 1e-12 for item in filter_rows)
        else:
            assert float(row["alpha"]) == receipt["choices"][row["base_model"]][0]
        for pct in (1, 5):
            assert sum(int(item[f"hit_{pct}pct"]) for item in filter_rows) == int(row[f"hits_{pct}pct"])
    return {"models": ["full", compared], "cohorts": [139, 10], "locked_weights_verified": True}


def main():
    archived = keys([row for row in read(STRICT / "event_scores.csv") if row["model"] == "three_view"])
    extra = keys([{**row, "split": "extension"} for row in read(STRICT / "extension_93days/event_scores.csv")
                  if row["model"] == "three_view"])
    assert len(archived) == 175 and len(extra) == 10
    network = HERE / "network/results"
    network_rows = read(network / "validation_event_scores.csv") + read(network / "evaluation_event_scores.csv")
    proofs = {"network_archive_baseline": verify_model(network_rows, "convgru", archived)}
    alternative = [row for row in network_rows if row["model"] == "lag_attention"]
    assert keys(alternative).keys() == archived.keys()
    n, mean, hit = numeric_group(network_rows, "lag_attention", "evaluation")
    checked = next(row for row in read(network / "summary.csv") if row["model"] == "lag_attention"
                   and row["split"] == "evaluation" and row["energy_group"] == "C+D")
    assert n == int(checked["events"]) == 139 and hit == int(checked["hit_1pct"])
    assert abs(mean - float(checked["xyz_density_nll"])) < 1e-12

    geo = HERE / "geology/results_v1"
    proofs["geology_archive_baseline"] = verify_model(read(geo / "event_scores.csv"), "baseline", archived | extra, "nll")
    ema = keys([row for cohort in ("validation", "evaluation") for row in read(ENCODER / f"{cohort}_event_scores.csv")
                if row["model"] == "ema"])
    for name, baseline in (("convgru", archived), ("selected", ema)):
        directory = HERE / "gnss" / f"results_{name}"
        table = read(directory / "event_scores.csv")
        proofs[f"gnss_{name}_archive_baseline"] = verify_model(table, "reference", baseline, subset=True)
        candidates = {row["model"] for row in table}
        cohort = keys([row for row in table if row["model"] == "reference"])
        assert len(cohort) == 158
        assert all(keys([row for row in table if row["model"] == model]).keys() == cohort.keys() for model in candidates)
        for group, result_filename in (("evaluation", "evaluation_C+D"), ("validation", "validation_C+D")):
            for row in read(directory / "summary.csv"):
                if row["cohort"] != result_filename:
                    continue
                size, value, hits = numeric_group(table, row["model"], group)
                assert size == int(row["event_n"]) and hits == int(row["hits_1pct"])
                assert abs(value - float(row["density_nll"])) < 1e-12
    ablation = HERE / "ablation/results"
    if (ablation / "event_scores.csv").is_file():
        ablation_rows = read(ablation / "event_scores.csv")
        proofs["ablation_archive_baseline"] = verify_model(ablation_rows, "full", archived | extra, "nll")
        for folder, comparison in (("front_prior_interaction", "no_front"), ("production_prior_followup", "no_production")):
            directory = HERE / "ablation" / folder
            if (directory / "summary.csv").is_file():
                proofs[folder] = verify_interaction(directory, ablation_rows, comparison)
    principal = [network / "summary.csv", geo / "summary.csv", HERE / "gnss/results_convgru/summary.csv",
                 HERE / "gnss/results_selected/summary.csv", ablation / "summary.csv",
                 HERE / "ablation/front_prior_interaction/summary.csv", HERE / "ablation/production_prior_followup/summary.csv"]
    proofs["result_sha256"] = {path.relative_to(HERE).as_posix(): digest(path) for path in principal if path.is_file()}
    (HERE / "结果核验.json").write_text(json.dumps(proofs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(proofs, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
