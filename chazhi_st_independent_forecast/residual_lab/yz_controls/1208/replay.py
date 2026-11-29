"""Fit and score a controlled aligned or placebo YZ residual on frozen 1208 dual fields."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
ORIG = HERE.parents[1] / "1208"
sys.path.insert(0, str(ORIG))
from evaluate import joint_scores, rank_density, read_models
from train_eval import BUDGETS, KEYS, LOG_VOLUME, SEEDS, Prior, correction, data_context, features, marginals, sha


ARMS = ("aligned", "shifted", "scrambled")
COMPARE = (("aligned", "dual"), ("aligned", "shifted"), ("aligned", "scrambled"),
           ("shifted", "dual"), ("scrambled", "dual"), ("aligned", "triple"),
           ("aligned", "thesis_mix"), ("aligned", "old_local"))
EPOCHS = 25


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def shifted_features(f, day):
    rng = np.random.default_rng(12080630 + date.fromisoformat(day).toordinal())
    nz, ny, n_features = f.shape
    low = (nz // 4, ny // 4)
    offsets = tuple(int(rng.integers(a, end - a + 1)) for a, end in zip(low, (nz, ny), strict=True))
    ids = torch.as_tensor(rng.permutation(nz * ny), device=f.device)
    return {"aligned": f, "shifted": f.roll(offsets, dims=(0, 1)).contiguous(),
            "scrambled": f.reshape(-1, n_features)[ids].reshape(f.shape)}


@torch.no_grad()
def reference_day(prior, indices, data, day, device):
    state = prior.day(indices[day])
    cells = data.days[day].cd_zyx
    projected = {label: torch.as_tensor(p, dtype=torch.float32, device=device) for label, p in marginals(state).items()}
    outcome = torch.as_tensor(state.at_cells(cells[:, ::-1]), dtype=torch.float64, device=device)
    dense = np.ascontiguousarray(state.density_field().transpose(2, 1, 0))
    return torch.as_tensor(dense, device=device), cells, outcome, projected


@torch.no_grad()
def dual_seed(data, evidence, models, seed, day, device):
    base, cells_np, p0_target, projected = evidence
    encoders, heads = models
    views = features(data, encoders[seed], day, device)
    w = heads[seed]["dual"]
    xy = correction(views["XY"], projected["XY"], w).double()
    xz = correction(views["XZ"], projected["XZ"], w).double()
    z, y, x = torch.as_tensor(cells_np, device=device).T
    dense = base * (xy.unsqueeze(0) + xz.unsqueeze(1)) / 2
    target = p0_target * (xy[y, x] + xz[z, x]) / 2
    yz = dense.sum(dim=2)
    yz = yz / yz.sum()
    return dense, (target, yz.to(torch.float32), shifted_features(views["YZ"], day), z, y)


def yz_loss(day, arm, w):
    dual_mass, projected, maps, z, y = day
    factor = yz_factor(maps[arm], projected, w)
    return -(dual_mass * factor[z, y]).log().sum() + len(dual_mass) * LOG_VOLUME


def yz_factor(feats, projected, weights):
    tilt = torch.tanh(feats @ weights).exp()
    return tilt * (projected.sum() / (tilt * projected).sum())


def fit_head(train, valid, arm, seed, device):
    w = torch.zeros(8, device=device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=0.05)
    train_events = sum(len(day[0]) for day in train)
    valid_events = sum(len(day[0]) for day in valid)
    history = []
    best = None
    for epoch in range(EPOCHS + 1):
        if epoch:
            opt.zero_grad()
            for day in train:
                (yz_loss(day, arm, w) / train_events).backward()
            (0.05 * w.square().mean()).backward()
            opt.step()
        with torch.no_grad():
            fit_nll = sum(float(yz_loss(day, arm, w)) for day in train) / train_events
            val_nll = sum(float(yz_loss(day, arm, w)) for day in valid) / valid_events
        if not np.isfinite([fit_nll, val_nll]).all():
            raise ValueError("Nonfinite training or validation score")
        if best is None or val_nll < best["validation_nll"]:
            best = {"validation_nll": val_nll, "epoch": epoch, "w": w.detach().cpu().clone()}
        history.append({"arm": arm, "seed": seed, "epoch": epoch, "fit_nll": fit_nll, "validation_nll": val_nll})
    print(f"1208 {arm} seed {seed} epoch {best['epoch']}, val NLL {best['validation_nll']:.6f}", flush=True)
    return best, history


def context(device):
    base_lock, networks, heads, _ = read_models(device)
    site, face, keys, indices, data = data_context()
    if site.source_hashes != base_lock["catalog_sha256"]:
        raise ValueError("Canonical catalog no longer agrees with the frozen dual models")
    baseline = Prior(site, face, json.loads((ORIG / "prior_lock.json").read_text(encoding="utf-8")))
    return baseline, data, keys, indices, (networks, heads)


def fit(device):
    prior, data, _, indices, models = context(device)
    adapt_days = [day for day in data.splits["validation"] if data.days[day].n_cd]
    fit_days = [day for day in adapt_days if day <= "2023-03-15"]
    val_days = [day for day in adapt_days if day > "2023-03-15"]
    if sum(data.days[d].n_cd for d in fit_days) != 34 or sum(data.days[d].n_cd for d in val_days) != 22:
        raise ValueError("March windows changed")
    cache = {seed: {} for seed in SEEDS}
    for day in adapt_days:
        evidence = reference_day(prior, indices, data, day, device)
        for seed in SEEDS:
            dense, parts = dual_seed(data, evidence, models, seed, day, device)
            del dense
            cache[seed][day] = parts
    trained, histories, choices = {}, [], {}
    for seed in SEEDS:
        trained[seed] = {}
        choices[str(seed)] = {}
        for arm in ARMS:
            trained[seed][arm], losses = fit_head([cache[seed][d] for d in fit_days],
                                                  [cache[seed][d] for d in val_days], arm, seed, device)
            histories.extend(losses)
            choices[str(seed)][arm] = {k: v for k, v in trained[seed][arm].items() if k != "w"}
    torch.save(trained, HERE / "heads.pt")
    pd.DataFrame(histories).to_csv(HERE / "fit_scores.csv", index=False)
    write_json("protocol_lock.json", {"protocol_sha256": sha(HERE / "协议.md"), "script_sha256": sha(Path(__file__)),
                                        "dual_lock_sha256": sha(ORIG / "training_lock.json"),
                                        "head_sha256": sha(HERE / "heads.pt"), "choices": choices})


def model_marker_weights(device):
    lock = json.loads((HERE / "protocol_lock.json").read_text(encoding="utf-8"))
    paths = ((HERE / "协议.md", "protocol_sha256"), (Path(__file__), "script_sha256"),
             (ORIG / "training_lock.json", "dual_lock_sha256"), (HERE / "heads.pt", "head_sha256"))
    for path, key in paths:
        if sha(path) != lock[key]:
            raise ValueError(f"Frozen model input changed: {path}")
    loaded = torch.load(HERE / "heads.pt", map_location="cpu", weights_only=True)
    return {seed: {arm: loaded[seed][arm]["w"].to(device) for arm in ARMS} for seed in SEEDS}


@torch.no_grad()
def score_day(data, evidence, models, trained, day, device):
    base, cells, _, _ = evidence
    fields = {arm: torch.zeros_like(base, dtype=torch.float64) for arm in (*ARMS, "dual")}
    targets = {arm: torch.zeros(len(cells), device=device, dtype=torch.float64) for arm in fields}
    per_seed = {}
    for seed in SEEDS:
        dense, (p0, projected, maps, z, y) = dual_seed(data, evidence, models, seed, day, device)
        fields["dual"] += dense
        targets["dual"] += p0
        per_seed[seed] = {"dual": -p0.log().cpu().numpy() + LOG_VOLUME}
        for arm in ARMS:
            factors = yz_factor(maps[arm], projected, trained[seed][arm]).double()
            fields[arm] += dense * factors.unsqueeze(-1)
            mass = p0 * factors[z, y]
            targets[arm] += mass
            per_seed[seed][arm] = -mass.log().cpu().numpy() + LOG_VOLUME
    outputs = {}
    norm_delta, exact_error = 0.0, 0.0
    for arm in fields:
        field = (fields[arm] / len(SEEDS)).cpu().numpy()
        mass = targets[arm].cpu().numpy() / len(SEEDS)
        norm_delta = max(norm_delta, abs(float(field.sum()) - 1.0))
        exact_error = max(exact_error, float(np.max(abs(np.log(field[tuple(cells.T)]) - np.log(mass)))))
        outputs[arm] = (-np.log(mass) + LOG_VOLUME, rank_density(field, cells))
    if norm_delta > 3e-7 or exact_error > 2e-5:
        raise ValueError(f"Normalization or exact probabilities differ on {day}: {norm_delta}, {exact_error}")
    return outputs, per_seed, norm_delta, exact_error


def pairs(long, metric, unit):
    keys = ["date", "event_id"] if unit == "event" else ["date"]
    wide = long.pivot(index=keys, columns="arm", values=metric)
    days = pd.to_datetime(wide.index.get_level_values("date"))
    records = []
    for rule, labels in (("14d", (days - pd.Timestamp("2023-04-01")).days // 14), ("month", days.month)):
        _, idx = np.unique(labels, return_inverse=True)
        counts = np.bincount(idx)
        draws = np.random.default_rng(63061208).integers(len(counts), size=(10000, len(counts)))
        denominator = counts[draws].sum(axis=1)
        for arm, ref in COMPARE:
            change = wide[arm] - wide[ref]
            sums = np.bincount(idx, weights=change)
            samples = sums[draws].sum(axis=1) / denominator
            lower, upper = np.quantile(samples, [0.025, 0.975])
            records.append({"metric": metric, "candidate": arm, "reference": ref, "block": rule,
                            "blocks": len(counts), "n": len(wide), "unit": unit,
                            "delta": change.mean(), "lower": lower, "upper": upper})
    return records


def evaluate(device):
    trained = model_marker_weights(device)
    prior, data, canonical, indices, models = context(device)
    days = data.splits["evaluation"]
    if len(days) != 120 or sum(data.days[d].n_cd for d in days) != 105:
        raise ValueError("Holdout windows changed")
    rows, seed_rows = [], []
    norm_error, target_error = 0.0, 0.0
    for i, day in enumerate((d for d in days if data.days[d].n_cd), 1):
        current = data.days[day]
        source = pd.DataFrame([canonical[eid] for eid in current.cd_event_ids])[KEYS]
        source[KEYS[2:]] = source[KEYS[2:]].astype(np.int64)
        np.testing.assert_array_equal(source[["iz", "iy", "ix"]], current.cd_zyx)
        outputs, per_seed, day_norm_error, day_target_error = score_day(
            data, reference_day(prior, indices, data, day, device), models, trained, day, device)
        norm_error = max(norm_error, day_norm_error)
        target_error = max(target_error, day_target_error)
        rows.extend(source.assign(arm=arm, density_nll=loss, **hits) for arm, (loss, hits) in outputs.items())
        seed_rows.extend(source.assign(seed=seed, arm=arm, density_nll=loss)
                         for seed, scores in per_seed.items() for arm, loss in scores.items())
        if i % 10 == 0 or i == 65:
            print(f"1208 YZ full grid {i}/65", flush=True)
    reference_path = ORIG / "event_scores.csv"
    references = pd.read_csv(reference_path, dtype={"event_id": str})
    fresh = pd.concat(rows, ignore_index=True)
    hit_cols = [f"hit_{budget}" for budget in BUDGETS]
    fresh[hit_cols] = fresh[hit_cols].astype(int)
    archive = references.query("arm == 'dual'").set_index(KEYS).sort_index()
    rebuilt = fresh.query("arm == 'dual'").set_index(KEYS).sort_index()
    pd.testing.assert_index_equal(archive.index, rebuilt.index)
    np.testing.assert_allclose(archive.density_nll, rebuilt.density_nll, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(archive[hit_cols], rebuilt[hit_cols])
    scores = pd.concat([fresh, references[~references.arm.eq("dual")]], ignore_index=True)
    for _, arm in scores.groupby("arm"):
        pd.testing.assert_index_equal(arm.set_index(KEYS).sort_index().index, archive.index)
    joint = joint_scores(days, scores)
    seeds = pd.concat(seed_rows, ignore_index=True)
    summary = scores.groupby("arm").agg({"density_nll": "mean", **{hit: "sum" for hit in hit_cols}})
    summary["joint_nll"] = joint.groupby("arm").joint_nll.mean()
    scored_pairs = [*pairs(scores, "density_nll", "event"), *pairs(joint, "joint_nll", "day")]
    hit_pairs = []
    for hit in hit_cols:
        wide = scores.pivot(index=["date", "event_id"], columns="arm", values=hit)
        for arm, ref in COMPARE:
            delta = wide[arm] - wide[ref]
            hit_pairs.append({"candidate": arm, "reference": ref, "budget": hit.removeprefix("hit_"),
                              "extra_hits": int((delta > 0).sum()), "lost_hits": int((delta < 0).sum())})
    scores.to_csv(HERE / "event_scores.csv", index=False)
    joint.to_csv(HERE / "daily_scores.csv", index=False)
    seeds.to_csv(HERE / "seed_scores.csv", index=False)
    summary.to_csv(HERE / "summary.csv")
    pd.DataFrame(scored_pairs).to_csv(HERE / "paired.csv", index=False)
    pd.DataFrame(hit_pairs).to_csv(HERE / "hit_pairs.csv", index=False)
    print(summary.to_string(), flush=True)
    write_json("evaluation_audit.json", {"days": len(days), "positive_days": int(scores.date.nunique()),
                                          "events_per_arm": len(archive), "dual_events_reproduced": len(archive),
                                          "density_nll_old_dual_max_delta": float(abs(archive.density_nll - rebuilt.density_nll).max()),
                                          "full_grid_mass_sum_max_delta": norm_error,
                                          "full_grid_target_nll_max_delta": target_error,
                                          "source_reference_sha256": sha(reference_path),
                                          "control_lock_sha256": sha(HERE / "protocol_lock.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    options = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this frozen-grid replay")
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    (fit if options.phase == "fit" else evaluate)(torch.device("cuda"))
