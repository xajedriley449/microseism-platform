"""Rank the validation-selected 1208 probability fields on the exact 5 m grid."""

from importlib import import_module
import json
import math
import sys

import numpy as np
import pandas as pd
import torch

from score import ADAPTIVE, HERE, KEYS, LOG_VOLUME, MANUSCRIPT, NEURAL, PROJECT, STAT_HOLDOUT, load_lock, sha, table


def frozen_models(checker, inputs, arm, checkpoints, protocol_hash):
    pilot = checker.pilot
    reports = json.loads((checker.SOURCE / "training/runs.json").read_text(encoding="utf-8-sig"))
    models = []
    for seed in pilot.SEEDS:
        label = f"{arm}_seed{seed}"
        path = pilot.checkpoint(checker.SOURCE, label, "best")
        saved = torch.load(path, map_location="cpu", weights_only=True)
        report = reports[label]
        if (saved["arm"], saved["seed"], saved["protocol_hash"], saved["epoch"]) != (
            arm, seed, protocol_hash, report["best_epoch"],
        ) or not report["complete"]:
            raise ValueError(f"Frozen checkpoint identity differs: {path}")
        model, initial_hash = pilot.initialize(arm, seed, inputs.device)
        if saved["initial_weights"] != initial_hash:
            raise ValueError(f"Frozen initialization differs: {path}")
        model.load_state_dict(saved["model"])
        models.append(model.eval())
        checkpoints[label] = sha(path)
    return models


def ensemble_field(arm, models, checker, inputs, day, old, cells, errors):
    result = np.zeros(inputs.data.shape, dtype=np.float64)
    error = 0.0
    for seed, model in zip(checker.pilot.SEEDS, models, strict=True):
        masses = np.exp(inputs.predict(model, arm, day), dtype=np.float64)
        masses /= masses.sum(dtype=np.float64)
        expected = old[f"seed{seed}_voxel_mass_nll"].to_numpy()
        nll = -np.log(masses[cells])
        error = max(error, float(abs(nll - expected).max()))
        np.testing.assert_allclose(nll, expected, atol=checker.NLL_ATOL, rtol=0)
        result += masses
    result /= len(models)
    np.testing.assert_allclose(-np.log(result[cells]), old.ensemble_voxel_mass_nll, atol=checker.NLL_ATOL, rtol=0)
    errors[arm] = max(errors.get(arm, 0.0), error)
    return result


def rank_hits(field, cells, budgets):
    flat = field.ravel()
    idx = np.ravel_multi_index(cells, field.shape)
    ranks = np.array([1 + np.count_nonzero(flat > flat[i]) + np.count_nonzero(flat[:i] == flat[i]) for i in idx])
    return {f"hit_{label}": ranks <= math.floor(flat.size * pct) for label, pct in budgets.items()}


def archived_ranks(arms):
    stats = table(STAT_HOLDOUT).replace({"method": {"v4_marked": "fixed", "local_marked": "local"}})
    xyz_ms = table(PROJECT / "replacement_check/1208_xyz_ms_event_scores.csv").assign(method="XYZ_MS")
    paper = table(MANUSCRIPT).assign(method="manuscript_90AB_10XYZ")
    keep = KEYS + ["method", *arms]
    return pd.concat([stats[keep], xyz_ms[keep], paper[keep]], ignore_index=True)


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Replay requires the original BF16 CUDA path")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True
    lock = load_lock()
    sys.path.insert(0, str(ADAPTIVE))
    adaptive = import_module("run")
    site, frozen, _ = adaptive.get_site("1208")
    # Each protected project has a distinct top-level catalog module.
    sys.modules.pop("catalog", None)
    sys.path.insert(0, str(PROJECT / "replacement_check"))
    checker = import_module("1208_xyz_ms_replay")
    pilot = checker.pilot
    protocol = json.loads((checker.SOURCE / "protocol.json").read_text(encoding="utf-8-sig"))
    for relative, digest in protocol["source_hashes"].items():
        if sha(checker.MAIN / relative) != digest:
            raise ValueError(f"Source protocol input changed: {relative}")
    device = torch.device("cuda")
    data = pilot.load_spatial_pilot(pilot.ROOT)
    inputs = pilot.ModelInputs(data, device)
    visits, sizes = pilot.cohorts(data)
    if sizes != protocol["split_sizes"] or len(visits["evaluation"]) != 65:
        raise ValueError("Neural prognosis cohort changed")
    _, stat_events = adaptive.cohort(site, "evaluation")
    if set(visits["evaluation"]) != {site.dates[i].isoformat() for i in stat_events}:
        raise ValueError("Statistical and neural evaluation days differ")
    day_to_stat_idx = {site.dates[i].isoformat(): i for i in stat_events}
    for axis, edges in zip("XYZ", site.edges, strict=True):
        np.testing.assert_array_equal(data.edges[axis], edges)

    fusion = {key: choice for key, choice in lock["choices"].items() if 0 < choice["neural_weight"] < 1}
    if any(choice["stat"] != "fixed" for choice in fusion.values()):
        raise ValueError("This holdout rank replay expects fixed-bandwidth nonzero candidates")
    checkpoint_hashes = {}
    models = {arm: frozen_models(checker, inputs, arm, checkpoint_hashes, protocol["sha256"])
              for arm in {choice["neural"] for choice in fusion.values()}}
    NE = table(NEURAL).query("site == '1208' and split == 'evaluation'")
    expected = table(HERE / "evaluation_event_density_nll.csv")
    errors = {}
    fields = []
    for number, day in enumerate(visits["evaluation"], 1):
        target = data.days[day]
        cells = tuple(target.cd_zyx.T)
        day_rows = expected[expected.date.eq(day)].set_index("event_id").loc[list(target.cd_event_ids)]
        np.testing.assert_array_equal(day_rows[["iz", "iy", "ix"]], target.cd_zyx)
        stat_day = day_to_stat_idx[day]
        fixed = frozen.day(stat_day, ("raw_dynamic",))["raw_dynamic"]
        dense_fixed = fixed.density_field().transpose(2, 1, 0)
        np.testing.assert_allclose(dense_fixed.sum(dtype=np.float64), 1, rtol=0, atol=2e-7)
        np.testing.assert_allclose(-np.log(dense_fixed[cells].astype(float)) + LOG_VOLUME, day_rows.fixed, atol=2e-5, rtol=0)
        for name, spec in fusion.items():
            arm = spec["neural"]
            old = NE[NE.date.eq(day) & NE.spatial_arm.eq(arm)].set_index("event_id").loc[list(target.cd_event_ids)]
            np.testing.assert_array_equal(day_rows[["source_row", "ix", "iy", "iz"]], old[["source_row", "ix", "iy", "iz"]])
            combined = ensemble_field(arm, models[arm], checker, inputs, day, old, cells, errors)
            if arm == "XYZ":
                fields.append(day_rows.reset_index()[KEYS].assign(method=arm, **rank_hits(combined, cells, checker.BUDGETS)))
            weight = spec["neural_weight"]
            combined *= weight
            combined += (1 - weight) * dense_fixed.astype(np.float64)
            np.testing.assert_allclose(combined.sum(dtype=np.float64), 1, atol=2e-7, rtol=0)
            nll = -np.log(combined[cells]) + LOG_VOLUME
            np.testing.assert_allclose(nll, day_rows[name], atol=2e-5, rtol=0)
            errors[name] = max(errors.get(name, 0.0), float(abs(nll - day_rows[name]).max()))
            fields.append(day_rows.reset_index()[KEYS].assign(method=name, **rank_hits(combined, cells, checker.BUDGETS)))
        for key in [key for key in inputs.histories if key[0] == day]:
            del inputs.histories[key]
        inputs.targets.pop(day, None)
        inputs.mining.pop(day, None)
        if number % 10 == 0 or number == 65:
            print(f"1208 dense replay {number}/65", flush=True)

    hit_cols = [f"hit_{label}" for label in checker.BUDGETS]
    records = pd.concat([archived_ranks(hit_cols), *fields], ignore_index=True)
    additional = [records[records.method.eq(choice["stat"])].assign(method=name)
                  for name, choice in lock["choices"].items() if choice["neural_weight"] == 0]
    records = pd.concat([records, *additional], ignore_index=True)
    records[hit_cols] = records[hit_cols].astype(int)
    if records.duplicated(KEYS + ["method"]).any() or not records.groupby("method").size().eq(105).all():
        raise ValueError("Rank archive must contain 105 unique events for each method")
    paper = records[records.method.eq("manuscript_90AB_10XYZ")].set_index(KEYS)[hit_cols]
    pairs = []
    for name, hits in records.groupby("method"):
        data_hits = hits.set_index(KEYS).loc[paper.index, hit_cols]
        for budget in hit_cols:
            delta = data_hits[budget] - paper[budget]
            pairs.append({"arm": name, "budget": budget.removeprefix("hit_"), "hits": data_hits[budget].sum(),
                          "gained_vs_manuscript": (delta > 0).sum(), "lost_vs_manuscript": (delta < 0).sum()})
    records.to_csv(HERE / "evaluation_event_hits.csv", index=False)
    pd.DataFrame(pairs).to_csv(HERE / "evaluation_hit_pairs.csv", index=False)
    audit = {"holdout_days": 120, "positive_days": 65, "events": 105, "checkpoints_sha256": checkpoint_hashes,
             "max_absolute_nll_error": errors, "volumes_m3": {label: math.floor(np.prod(data.shape) * pct) * 125
                                                                for label, pct in checker.BUDGETS.items()},
             "selection_sha256": sha(HERE / "selection.json"), "tie_rule": "ZYX C-order"}
    (HERE / "rank_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
