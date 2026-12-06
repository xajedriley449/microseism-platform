"""Independently check scores, frozen selections, and the common spatial grid."""

from hashlib import sha256
from math import isclose
from pathlib import Path
import json

import numpy as np

from verify_inputs import OUTPUT, PROJECT, STRICT, read_rows, sha256 as file_sha256


ENCODER = PROJECT / "results/d2_encoder_ablation"
COUPLING = OUTPUT / "coupling"
DONOR = OUTPUT / "donor/results"
BANDS = {"C+D": {2, 3}, "C": {2}, "D": {3}}
COHORTS = {"validation": 36, "evaluation": 139, "extension": 10}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_summary(row, events):
    assert len(events) == int(row["events"])
    assert len({item["event_id"] for item in events}) == len(events)
    assert isclose(np.mean([float(item["xyz_density_nll"]) for item in events]),
                   float(row["xyz_density_nll"]), abs_tol=1e-12, rel_tol=0)
    for budget in (1, 5):
        key = f"hit_{budget}pct"
        count = row.get(key, row.get(f"hits_{budget}pct"))
        assert sum(int(item[key]) for item in events) == int(count)


def verify_encoder(receipt):
    scores = {key: read_rows(ENCODER / f"{key}_event_scores.csv") for key in ("validation", "evaluation")}
    summary = read_rows(ENCODER / "summary.csv")
    lock = load_json(ENCODER / "selected_encoder.json")
    protocol = load_json(ENCODER / "protocol.json")
    for row in summary:
        split, name, group = row["split"], row["model"], row["energy_group"]
        events = [item for item in scores[split] if item["model"] == name and int(item["band"]) in BANDS[group]]
        verify_summary(row, events)
        if group == "C+D":
            event_hash = sha256("\n".join(sorted(item["event_id"] for item in events)).encode()).hexdigest()
            assert event_hash == receipt["target_6306_baseline"][split]["id_digest"]
    cv = {row["model"]: float(row["xyz_density_nll"]) for row in summary
          if row["split"] == "validation" and row["energy_group"] == "C+D" and row["model"] != "KDE"}
    assert cv == lock["validation_xyz_density_nll"]
    selected = min(cv, key=lambda name: (cv[name], protocol["trainable_parameters"][name], name))
    assert lock["selected_encoder"] == selected
    for model, hashes in lock["checkpoint_sha256"].items():
        path, prefix = (STRICT, "three_view") if model == "convgru" else (ENCODER, model)
        assert hashes == [file_sha256(path / "checkpoints" / f"{prefix}_seed{seed}.pt") for seed in protocol["seeds"]]
    return selected


def verify_prior():
    hashes = load_json(DONOR / "verified_outputs.json")
    for name, digest in hashes.items():
        assert file_sha256(DONOR / name) == digest
    domain = load_json(PROJECT / "config/domain.json")
    maps = ["geometry", "direct_cd", "multilevel_cd", "direct_d", "multilevel_d"]
    with np.load(DONOR / "prior_6306.npz", allow_pickle=False) as fields:
        for axis in ("x", "y"):
            expected = np.arange(domain[f"{axis}_min_m"], domain[f"{axis}_max_m"] + 5, 5)
            np.testing.assert_array_equal(fields[f"{axis}_edges"], expected)
        for name in maps:
            values = fields[name]
            assert values.shape == (domain["shape_xyz"][1], domain["shape_xyz"][0])
            assert np.isfinite(values).all() and (values > 0).all()
            assert abs(float(values.sum()) - 1) < 1e-8
    return len(maps)


def verify_coupling(path, expected_encoder):
    lock = load_json(path / "locked_weights.json")
    assert lock["encoder"] == expected_encoder
    assert lock["donor_prior_sha256"] == file_sha256(DONOR / "prior_6306.npz")
    val_scores = read_rows(path / "validation_weights.csv")
    for group, models in lock["selected"].items():
        for model, weight in models.items():
            if model == "baseline":
                assert weight == 0
                continue
            options = [row for row in val_scores if row["model"] == model and row["group"] == group]
            winner = min(options, key=lambda row: (float(row["xyz_density_nll"]), float(row["alpha"])))
            assert float(winner["alpha"]) == weight and winner["selected"] == "True"

    events = read_rows(path / "event_scores.csv")
    for row in read_rows(path / "summary.csv"):
        group = row["group"]
        raw_group = "C+D" if group == "C" else group
        selected = [item for item in events if item["split"] == row["split"] and item["model"] == row["model"]
                    and item["group"] == raw_group and int(item["band"]) in BANDS[group]]
        verify_summary(row, selected)
        base = {item["event_id"]: item for item in events if item["split"] == row["split"]
                and item["group"] == raw_group and item["model"] == "baseline" and int(item["band"]) in BANDS[group]}
        assert base.keys() == {item["event_id"] for item in selected}
        if group == "C+D":
            assert len(base) == COHORTS[row["split"]]
        if float(row["alpha"]) == 0:
            for item in selected:
                ref = base[item["event_id"]]
                assert all(ref[key] == item[key] for key in ("xyz_density_nll", "hit_1pct", "hit_5pct"))
    audit = load_json(path / "model_validation.json")["vertical_conditional_check"]
    return max(row["max_abs_vertical_conditional_change"] for row in audit)


def main():
    receipt = load_json(OUTPUT / "输入核验.json")
    selected = verify_encoder(receipt)
    max_errors = {
        "frozen_convgru": verify_coupling(COUPLING / "results_convgru", "convgru"),
        "validation_selected": verify_coupling(COUPLING / "results_selected", selected),
    }
    assert max(max_errors.values()) <= 1e-12
    reports = (ENCODER / "selected_encoder.json", ENCODER / "summary.csv",
               ENCODER / "extension_93days/summary.csv", DONOR / "summary.csv",
               COUPLING / "results_convgru/summary.csv", COUPLING / "results_selected/summary.csv")
    result = {"validation_selected_encoder": selected, "donor_maps_checked": verify_prior(),
              "maximum_change_in_p_z_given_xy": max_errors,
              "reports_sha256": {str(path): file_sha256(path) for path in reports}}
    (OUTPUT / "结果核验.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Verified all paired cohorts, locking, probability and numerical scores. Selected encoder = {selected}.")


if __name__ == "__main__":
    main()
