"""Score frozen native-grid residual forecasts on the common 1208 leave-out window."""

import json
import math

import numpy as np
import pandas as pd
from scipy.special import gammaln
import torch

from train_eval import (AXES, BUDGETS, DISPLAY, HERE, KEYS, LOG_VOLUME, MAIN, PROJECT, SEEDS, VIEWS,
                        Encoder, Prior, correction, data_context, features, json_write, marginals, sha)


def table(path):
    return pd.read_csv(path, dtype={"site": str, "event_id": str})


def read_models(device):
    lock = json.loads((HERE / "training_lock.json").read_text(encoding="utf-8"))
    for file, key in (("协议.md", "protocol_sha256"), ("train_eval.py", "script_sha256"),
                      ("prior_lock.json", "prior_sha256"), ("frozen_models.pt", "models_sha256")):
        if sha(HERE / file) != lock[key]:
            raise ValueError(f"Frozen training input changed: {file}")
    state = torch.load(HERE / "frozen_models.pt", map_location="cpu", weights_only=True)
    encoders, heads = {}, {}
    for seed in SEEDS:
        modules = torch.nn.ModuleDict({view: Encoder() for view in VIEWS}).to(device)
        modules.load_state_dict(state[seed]["encoder"])
        encoders[seed] = modules.eval().requires_grad_(False)
        heads[seed] = {arm: state[seed][arm]["weight"].to(device) for arm in DISPLAY}
    choices = {str(seed): {arm: {k: state[seed][arm][k] for k in ("chosen_epoch", "validation_nll")}
                          for arm in DISPLAY} for seed in SEEDS}
    return lock, encoders, heads, choices


def rank_density(field, cells):
    flat = field.ravel()
    keys = np.ravel_multi_index(cells.T, field.shape)
    ranks = [1 + np.count_nonzero(flat > flat[key]) + np.count_nonzero(flat[:key] == flat[key]) for key in keys]
    return {f"hit_{label}": np.asarray(ranks) <= math.floor(flat.size * fraction) for label, fraction in BUDGETS.items()}


@torch.no_grad()
def corrected_factors(data, day, prior, encoders, heads, device):
    projected = {view: torch.as_tensor(array, dtype=torch.float32, device=device)
                 for view, array in marginals(prior).items()}
    factors = {arm: {view: np.zeros(data.view_shapes[view], dtype=np.float64) for view in views}
               for arm, views in DISPLAY.items()}
    for seed, encoder in encoders.items():
        planes = features(data, encoder, day, device)
        for arm, views in DISPLAY.items():
            for view in views:
                factors[arm][view] += correction(planes[view], projected[view], heads[seed][arm]).cpu().numpy()
    return {arm: {view: factor / len(SEEDS) for view, factor in planes.items()} for arm, planes in factors.items()}


def dense_correction(prior, cells, planes):
    lift = {"XY": lambda p: p[None, :, :], "XZ": lambda p: p[:, None, :], "YZ": lambda p: p[:, :, None]}
    tilt = sum(lift[view](factor) for view, factor in planes.items()) / len(planes)
    mass_multiplier = sum(factor[tuple(cells[:, AXES[view]].T)] for view, factor in planes.items()) / len(planes)
    return prior * tilt, mass_multiplier


def scores(device):
    lock, encoders, heads, choices = read_models(device)
    site, face, by_id, indices, data = data_context()
    if lock["catalog_sha256"] != site.source_hashes:
        raise ValueError("Source catalogue no longer agrees with training lock")
    prior = Prior(site, face, json.loads((HERE / "prior_lock.json").read_text(encoding="utf-8")))
    days = data.splits["evaluation"]
    if len(days) != 120 or sum(data.days[day].n_cd for day in days) != 105:
        raise ValueError("Unexpected leave-out support")
    out = []
    largest_error = 0.0
    for number, day in enumerate((d for d in days if data.days[d].n_cd), 1):
        target = data.days[day]
        cells = target.cd_zyx
        keys = pd.DataFrame([by_id[event] for event in target.cd_event_ids])[KEYS]
        keys[KEYS[2:]] = keys[KEYS[2:]].astype(int)
        np.testing.assert_array_equal(keys[["iz", "iy", "ix"]], cells)
        stat = prior.day(indices[day])
        exact = stat.at_cells(cells[:, ::-1])
        base = np.ascontiguousarray(stat.density_field().transpose(2, 1, 0))
        per_event = {"prior": exact}
        hit = {"prior": rank_density(base, cells)}
        for arm, planes in corrected_factors(data, day, stat, encoders, heads, device).items():
            dense, event_multiplier = dense_correction(base, cells, planes)
            np.testing.assert_allclose(dense.sum(dtype=np.float64), 1.0, rtol=0, atol=3e-7)
            per_event[arm] = exact * event_multiplier
            hit[arm] = rank_density(dense, cells)
            from_dense = dense[tuple(cells.T)]
            error = float(np.max(np.abs(np.log(from_dense) - np.log(per_event[arm]))))
            largest_error = max(largest_error, error)
            if error > 2e-5:
                raise ValueError(f"{day} {arm}: full-grid and exact event scores differ ({error})")
        for arm, mass in per_event.items():
            out.append(keys.assign(arm=arm, density_nll=-np.log(mass) + LOG_VOLUME, **hit[arm]))
        if number % 10 == 0 or number == 65:
            print(f"1208 full grid {number}/65", flush=True)
    archive = PROJECT / "replacement_check"
    old_thesis = table(archive / "1208_xyz_mixture_events.csv").assign(arm="thesis_mix")
    old_xyz = table(archive / "1208_xyz_ms_event_scores.csv").assign(arm="XYZ_MS")
    old_local = table(archive / "1208_wider_budget_events.csv").query("method == 'local_marked'").assign(arm="old_local")
    old_local["density_nll"] = old_local.mass_nll + LOG_VOLUME
    columns = KEYS + ["arm", "density_nll", *[f"hit_{budget}" for budget in BUDGETS]]
    scored = pd.concat([*out, old_thesis[columns], old_xyz[columns], old_local[columns]], ignore_index=True)
    scored = scored.loc[:, columns]
    anchor = scored.query("arm == 'prior'").set_index(KEYS).sort_index().index
    for _, part in scored.groupby("arm"):
        pd.testing.assert_index_equal(part.set_index(KEYS).sort_index().index, anchor)
    json_write("evaluation_audit.json", {"events": 105, "positive_days": 65, "calendar_days": len(days),
                                        "grid_zyx": list(data.shape), "original_head": "H0 three-seed mean",
                                        "largest_full_grid_event_nll_delta": largest_error,
                                        "checkpoint_choices": choices,
                                        "reference_hashes": {name: sha(archive / name) for name in (
                                            "1208_xyz_mixture_events.csv", "1208_xyz_ms_event_scores.csv",
                                            "1208_wider_budget_events.csv")}})
    return days, scored


def joint_scores(days, scored):
    original_rate = table(MAIN / "results/new6_count_heads_v1/daily_predictions.csv")
    h0 = original_rate.query("split == 'evaluation' and method == 'H0'").groupby("date").agg(
        mu=("mu", "mean"), count=("n_cd", "first"), seeds=("seed", "nunique"))
    h0 = h0.reindex(days)
    if not h0.seeds.eq(3).all() or h0["count"].sum() != 105:
        raise ValueError("Archived H0 rates do not match leave-out calendar")
    h0["count_nll"] = h0.mu - h0["count"] * np.log(h0.mu) + gammaln(h0["count"] + 1)
    occupancy = scored.query("arm == 'prior'").groupby(["date", "ix", "iy", "iz"]).size()
    correction_by_day = gammaln(occupancy + 1).groupby(level="date").sum() - gammaln(h0["count"] + 1)
    h0["factorial"] = correction_by_day.fillna(0)
    observed = scored.query("arm == 'prior'").groupby("date").size().reindex(days, fill_value=0)
    np.testing.assert_array_equal(observed, h0["count"])
    output = []
    for arm, group in scored.groupby("arm"):
        spatial = (group.density_nll - LOG_VOLUME).groupby(group.date).sum().reindex(days, fill_value=0)
        out = h0.copy()
        out["arm"] = arm
        out["spatial_nll"] = spatial
        out["joint_nll"] = h0.count_nll + spatial + h0.factorial
        output.append(out.rename_axis("date").reset_index())
    return pd.concat(output, ignore_index=True)


def intervals(frame, metric, keys, positive_only):
    wide = frame.pivot(index=keys, columns="arm", values=metric)
    dates = pd.to_datetime(wide.index.get_level_values("date"))
    result = []
    comparisons = [(candidate, ref) for candidate in ("dual", "triple") for ref in ("prior", "thesis_mix", "old_local")]
    comparisons.append(("triple", "dual"))
    for kind, labels in (("month", dates.month), ("14d", (dates - pd.Timestamp("2023-04-01")).days // 14)):
        _, index = np.unique(labels, return_inverse=True)
        counts = np.bincount(index)
        draw = np.random.default_rng(12086306).integers(len(counts), size=(10000, len(counts)))
        weights = counts[draw].sum(axis=1)
        for candidate, reference in comparisons:
            delta = wide[candidate] - wide[reference]
            sums = np.bincount(index, weights=delta)
            samples = sums[draw].sum(axis=1) / weights
            lo, hi = np.quantile(samples, [0.025, 0.975])
            result.append({"metric": metric, "candidate": candidate, "reference": reference, "blocks": len(counts),
                           "block_rule": kind, "denominator": len(wide), "unit": "event" if positive_only else "day",
                           "delta": delta.mean(), "lower": lo, "upper": hi})
    return pd.DataFrame(result)


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the frozen feature replay")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    days, scored = scores(torch.device("cuda"))
    hit = [f"hit_{k}" for k in BUDGETS]
    scored[hit] = scored[hit].astype(int)
    joint = joint_scores(days, scored)
    summary = scored.groupby("arm").agg({"density_nll": "mean", **{col: "sum" for col in hit}})
    summary["joint_nll"] = joint.groupby("arm").joint_nll.mean()
    scored.to_csv(HERE / "event_scores.csv", index=False)
    joint.to_csv(HERE / "daily_scores.csv", index=False)
    summary.to_csv(HERE / "summary.csv")
    paired = pd.concat([intervals(scored, "density_nll", ["date", "event_id"], True),
                        intervals(joint, "joint_nll", ["date"], False)], ignore_index=True)
    paired.to_csv(HERE / "paired.csv", index=False)
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
