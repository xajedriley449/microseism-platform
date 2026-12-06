"""Verify the analysis outputs against archived pairs and main written conclusions."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def frame(name):
    return pd.read_csv(HERE / name)


def hash_file(path):
    digest = sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(directory, manifest):
    root = HERE / directory
    listed = json.loads((root / manifest).read_text(encoding="utf-8"))
    for key, value in listed.items():
        assert hash_file(root / key) == value
    return len(listed)


def main():
    audit = {}
    audit["transfer_hashed_outputs"] = verify_manifest("transfer/results", "verified_outputs.json")
    audit["relative_height_hashed_outputs"] = verify_manifest("transfer/relative_z", "checked_outputs.json")
    unet = frame("transfer/compact_unet/event_scores.csv")
    folds = unet.query("mode == 'fourfold_raw'")
    assert len(folds["face"].unique()) == 4
    assert all(str(x.face) not in x.donors.split(",") for x in folds[["face", "donors"]].drop_duplicates().itertuples())
    assert not folds.duplicated(["family", "face", "threshold", "model", "event_id"]).any()
    expected = folds.groupby(["face", "threshold", "family", "model"])[["model_nll", "ref_nll"]].mean().reset_index()
    expected["delta"] = expected["model_nll"] - expected["ref_nll"]
    keys = ["threshold", "family", "model"]
    observed_means = frame("transfer/compact_unet/fourfold_equal_face.csv").set_index(keys).sort_index()
    np.testing.assert_allclose(expected.groupby(keys)["delta"].mean(), observed_means["delta"], atol=1e-8, rtol=0)
    audit["compact_neural_fits"] = len(frame("transfer/compact_unet/training_receipt.csv"))
    audit["retrospective_face_holdouts"] = 4
    old = pd.read_csv(ROOT / "chazhi_6306_new6/results/strict_d2_history_100j_v1/summary.csv")
    old_base = old.query("split == 'evaluation' and model == 'three_view' and energy_group == 'C+D'").iloc[0]
    vertical = frame("vertical/results/summary.csv")
    full = vertical.query("split == 'evaluation' and group == 'C+D' and model == 'static'").iloc[0]
    np.testing.assert_allclose(full["nll_xyz"], old_base["xyz_density_nll"], atol=1e-8, rtol=0)
    assert tuple(full[["events", "hit_xyz_1pct", "hit_xyz_5pct"]]) == tuple(old_base[["events", "hits_1pct", "hits_5pct"]])
    np.testing.assert_allclose(vertical["nll_xyz"], vertical["nll_xy"] + vertical["nll_z_given_xy"], atol=1e-8, rtol=0)
    audit["vertical_density_decomposition_rows"] = len(vertical)
    for name in ("local_geology/roof_results/summary.csv", "local_geology/goaf_results/summary.csv"):
        result = frame(name)
        np.testing.assert_allclose(result["xyz_nll"], result["xy_nll"] + result["z_given_xy_nll"], atol=1e-8, rtol=0)
        audit[name] = len(result)
    events = frame("cross_view/results/event_scores.csv")
    assert not events.duplicated(["split", "event_id", "arm"]).any()
    np.testing.assert_allclose(events["xyz_nll"], events["xy_nll"] + events["z_given_xy_nll"], atol=1e-8, rtol=0)
    before = events.query("arm == 'baseline'").sort_values("event_id").set_index("event_id")
    after = events.query("arm == 'xz_yz_given_xy'").sort_values("event_id").set_index("event_id")
    assert before.index.equals(after.index)
    np.testing.assert_allclose(before["xy_nll"], after["xy_nll"], atol=1e-12, rtol=0)
    audit["cross_view_event_pairs"] = len(before)
    audit["cross_view_spatial_records"] = len(events)
    corrected = frame("cross_view/donor_plus_views/event_scores.csv")
    plain = corrected.query("arm == 'conditional_sections'").sort_values("event_id").set_index("event_id")
    merged = corrected.query("arm == 'source_and_conditional_sections'").sort_values("event_id").set_index("event_id")
    assert plain.index.equals(merged.index)
    np.testing.assert_allclose(plain["z_given_xy_nll"], merged["z_given_xy_nll"], atol=1e-12, rtol=0)
    audit["donor_depth_invariance_pairs"] = len(plain)
    count = frame("counts/results/summary.csv")
    joint = frame("cross_view/results/joint_daily_summary.csv")
    common = joint.merge(count.query("model == 'poisson'"), on=["split", "days"], suffixes=("_joint", "_standalone"), validate="many_to_one")
    np.testing.assert_allclose(common["count_nll_joint"], common["count_nll_standalone"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(common["joint_ordered_density_nll"], common["count_nll_standalone"] + common["space_density_nll_per_day"], atol=1e-10, rtol=0)
    audit["joint_score_reconstructed_rows"] = len(common)
    coverage = frame("daily/monitoring/coverage_summary.csv").set_index("cohort")
    matched = coverage.loc[coverage["days"].eq(383)].iloc[0]
    assert (int(matched["same_day_both_cd_days"]), int(matched["report_cd_only_days"]), int(matched["catalog_cd_only_days"])) == (107, 1, 0)
    audit["daily_main_label_agreements"] = 382
    (HERE / "全流程核验.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
