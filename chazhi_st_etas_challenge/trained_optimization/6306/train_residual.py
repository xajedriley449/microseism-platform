"""Fit 6306 three-view voxel corrections to rolling XYZ priors and score exact fields."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.special import logit


OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[1]
sys.path.insert(0, str(EXPERIMENT / "optimization/6306"))
import residual as frozen_replay

from compare import paired_blocks
from frozen_v3 import frozen_mark_grid
from results.v3_marked_process.activity import face_distance, fit_binary, standardize, standardizer
from results.v3_marked_process.kernels import KernelLibrary


PREFIX_DAYS = 112
PREFIX_STEP = 56
TRAIN_NEGATIVES = 8192
EPOCHS = (2, 5)
SCALES = (0.25, 0.5, 1.0)
SEED = 842


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mark_inputs(site, face, train, ridge):
    day = site.times.astype(int)
    active = train[day]
    target = site.energy_j >= 1e4
    fixed = float(target[active].mean())
    if not 0 < fixed < 1:
        raise ValueError("Both energy bands must occur in the chronological prior fit")
    sums = [np.r_[0, np.bincount(day[mask], minlength=len(site.dates)).cumsum()]
            for mask in (target, np.ones(len(day), dtype=bool))]
    first = np.maximum(day - 9, 0)
    value = (sums[0][day] - sums[0][first] + 20 * fixed) / (sums[1][day] - sums[1][first] + 20)
    recent = np.clip(logit(value) - logit(fixed), -2, 2)
    x, _, z = [0.5 * (edges[1:] + edges[:-1]) for edges in site.edges]
    distance = face_distance(x[site.voxels[:, 0]], face[day])
    heights = z[site.voxels[:, 2]]
    has_face = active & np.isfinite(distance)
    x_scale = standardizer(distance[has_face])
    z_scale = standardizer(heights[active])
    x_feature = standardize(distance, x_scale) if has_face.any() else np.zeros(len(day))
    design = np.column_stack((np.ones(len(day)), x_feature, standardize(heights, z_scale), recent))
    coeff = fit_binary(design[active], target[active], ridge, fixed)
    return {"fixed_train_fraction": fixed, "distance_active": bool(has_face.any()), "distance_scaler": x_scale,
            "z_scaler": z_scale, "coefficient": coeff.tolist()}


def prior_for_prefix(site, frozen, end):
    train = (site.split == "train") & site.strict & (np.arange(len(site.dates)) < end)
    assert train.any() and np.flatnonzero(train)[-1] < end
    mark = mark_inputs(site, frozen.face, train, float(frozen.mark_audit["ridge"]))
    return replace(frozen, library=KernelLibrary(site, train), mark_audit=mark)


def draw_cells(parts, count, rng):
    """Draw from the separable raw-event mixture and accept under its XZ correction."""
    proposal = parts.base
    cdfs = [np.cumsum(axis, axis=1) for axis in (proposal.x, proposal.y, proposal.z)]
    accepted = []
    left = count
    bound = float(parts.h_xz.max())
    while left > 0:
        draw = max(512, 2 * left)
        mixture = rng.choice(len(proposal.weight), draw, p=proposal.weight)
        points = rng.random((3, draw))
        xyz = np.empty((draw, 3), dtype=np.int32)
        for component in np.unique(mixture):
            mask = mixture == component
            for axis, cdf in enumerate(cdfs):
                xyz[mask, axis] = np.searchsorted(cdf[component], points[axis, mask], side="right")
        take = rng.random(draw) * bound < parts.h_xz[xyz[:, 0], xyz[:, 2]]
        keep = xyz[take][:left]
        accepted.append(keep)
        left -= len(keep)
    return np.concatenate(accepted)


class Trainer:
    def __init__(self):
        torch.manual_seed(SEED)
        torch.set_num_threads(1)
        self.site = frozen_replay.load_site("6306")
        self.r3 = frozen_replay.load_frozen(self.site)
        self.replay = frozen_replay.t_replay
        self.device = torch.device("cuda:0")
        self.context = self.replay.train.context()
        self.index = {date.isoformat(): i for i, date in enumerate(self.site.dates)}
        self.t_index = {str(day): i for i, day in enumerate(self.context["xy"].days)}
        grid = self.context["geo"]
        for a, b in zip((grid.x_edges, grid.y_edges, grid.z_edges), self.site.edges, strict=True):
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-10)
        self.model = self.replay.train.build_model("T", 42, self.device).eval()
        self.model.freeze_backbones(True)
        torch.nn.init.zeros_(self.model.decoder.mlp[-1].weight)
        torch.nn.init.zeros_(self.model.decoder.mlp[-1].bias)
        self.cache = {}
        self.geology, self.xyz, _ = self.replay.train.static(self.context, self.device)

    def features(self, day):
        if day not in self.cache:
            date = self.site.dates[day].isoformat()
            batch, _ = self.replay.prediction_inputs(self.context, "T", self.t_index[date], self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                features = self.model.features(batch)
            self.cache[day] = tuple(f.detach().cpu() for f in features)
        return tuple(f.to(self.device).float() for f in self.cache[day])

    @staticmethod
    def bounded(raw):
        return 2.0 * torch.tanh(raw.float() / 2.0)

    def point_scores(self, day, cells):
        xy, xz, yz = self.model.decoder.project(self.features(day))
        x, y, z = torch.as_tensor(cells, device=self.device).long().T
        feature = torch.cat((xy[0, :, y, x].T, xz[0, :, z, x].T, yz[0, :, z, y].T,
                             self.geology[:, z].T, self.xyz[z, y, x]), dim=1)
        return self.bounded(self.model.decoder.mlp(feature).flatten())

    def exact_delta(self, day):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            zyx = self.bounded(self.model.decoder.scores(self.features(day), self.geology, self.xyz, chunk=8,
                                                       use_checkpoint=False)[0])
        return zyx.cpu().numpy().transpose(2, 1, 0)


def score_fields(trainer, events, scales, epoch, with_hits):
    result = []
    parity = 0.0
    groups = list(events.groupby("date", sort=True))
    for i, (date, rows) in enumerate(groups, 1):
        idx = trainer.index[date]
        prior = trainer.r3.day(idx, ("raw_dynamic",))["raw_dynamic"].density_field().astype(np.float64)
        prior /= prior.sum()
        cells = rows[["ix", "iy", "iz"]].to_numpy(dtype=int)
        parity = max(parity, float(np.max(np.abs(-np.log(prior[tuple(cells.T)]) - rows.mass_nll_r3))))
        if parity > 1e-5:
            raise ValueError(f"Route3 archive mismatch {parity:g}")
        delta = trainer.exact_delta(idx) if any(scales) else None
        for scale in scales:
            field = prior if not scale else prior * np.exp(scale * delta)
            field /= field.sum()
            values = rows[["date", "source_row", "event_id", "ix", "iy", "iz", "voxel_volume_m3",
                           "in_common", "in_report_assisted"]].copy()
            values["epoch"] = epoch
            values["strength"] = scale
            values["mass_nll"] = -np.log(field[tuple(cells.T)])
            if with_hits:
                ranked = frozen_replay.tight_volume(field, cells, trainer.site.edges, True)
                values["hit_1"] = ranked[0.01][0].astype(int)
                values["hit_2p5"] = ranked[0.025][0].astype(int)
            result.append(values)
        if with_hits and (i % 20 == 0 or i == len(groups)):
            print(f"Exact evaluation {i}/{len(groups)} days", flush=True)
    return pd.concat(result, ignore_index=True), parity


def train(trainer, validation):
    site = trainer.site
    indices = site.times.astype(int)
    model = trainer.model
    days = [d for d in np.flatnonzero((site.split == "train") & site.strict) if d >= PREFIX_DAYS]
    primary = [d for d in days if np.any((indices == d) & (site.energy_j >= 1e4))]
    negative, positives, prefixes = {}, {}, {}
    for i, day in enumerate(primary, 1):
        prefix = PREFIX_DAYS + (day - PREFIX_DAYS) // PREFIX_STEP * PREFIX_STEP
        if prefix not in prefixes:
            prefixes[prefix] = prior_for_prefix(site, trainer.r3, prefix)
        before = prefixes[prefix].day(day, ("raw_dynamic",))["raw_dynamic"]
        rng = np.random.default_rng([SEED, day])
        negative[day] = draw_cells(before, TRAIN_NEGATIVES, rng)
        positives[day] = site.voxels[(indices == day) & (site.energy_j >= 1e4)]
        if i % 40 == 0:
            print(f"Causal prior samples {i}/{len(primary)}", flush=True)
    lock = {"training_days": len(primary), "training_events": sum(map(len, positives.values())),
            "prefix_limits": [site.dates[k].isoformat() for k in sorted(prefixes)],
            "negative_per_day": TRAIN_NEGATIVES, "epochs": EPOCHS, "scales": SCALES, "seed": SEED,
            "optimizer": "AdamW lr 0.0007, weight decay 0.02, 8 days per update, output penalty 0.10",
            "code_sha256": sha(Path(__file__)), "source_hashes": site.source_hashes,
            "three_view_initial_encoders_sha256": {p.name: sha(p) for p in trainer.replay.train.source_paths(42)},
            "baseline_protocol": sha(frozen_replay.ARCHIVE)}
    write_json(OUT / "training_protocol.json", lock)
    checkpoint = {0: {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}}
    summary = []
    baseline, _ = score_fields(trainer, validation, (0.0,), 0, False)
    validation_rows = [baseline]
    optimizer = torch.optim.AdamW(model.decoder.parameters(), lr=0.0007, weight_decay=0.02)
    for epoch in range(1, max(EPOCHS) + 1):
        shuffle = np.random.default_rng([SEED, epoch]).permutation(primary)
        total_loss = 0.0
        for j in range(0, len(shuffle), 8):
            block = shuffle[j:j + 8]
            n = sum(len(positives[day]) for day in block)
            optimizer.zero_grad(set_to_none=True)
            for day in block:
                events = positives[day]
                pred = trainer.point_scores(day, np.concatenate((negative[day], events)))
                background, targets = pred[:TRAIN_NEGATIVES], pred[TRAIN_NEGATIVES:]
                log_mean = torch.logsumexp(background, dim=0) - np.log(TRAIN_NEGATIVES)
                contribution = log_mean * len(events) - targets.sum() + 0.10 * background.square().mean() * len(events)
                (contribution / n).backward()
                total_loss += contribution.detach().item()
            torch.nn.utils.clip_grad_norm_(model.decoder.parameters(), 3.0)
            optimizer.step()
        print(f"Epoch {epoch} sampled training residual loss {total_loss / lock['training_events']:.6f}", flush=True)
        summary.append({"epoch": epoch, "relative_sampled_train_objective": total_loss / lock["training_events"]})
        if epoch in EPOCHS:
            fields, _ = score_fields(trainer, validation, SCALES, epoch, False)
            validation_rows.append(fields)
            checkpoint[epoch] = {k: v.detach().cpu().clone() for k, v in model.decoder.state_dict().items()}
    pd.DataFrame(summary).to_csv(OUT / "training.csv", index=False)
    all_validation = pd.concat(validation_rows, ignore_index=True)
    metrics = all_validation.groupby(["epoch", "strength"], as_index=False).mass_nll.mean()
    metrics = metrics.sort_values(["mass_nll", "strength", "epoch"])
    metrics.to_csv(OUT / "validation_profile.csv", index=False)
    all_validation.to_csv(OUT / "validation_events.csv", index=False)
    chosen = metrics.iloc[0]
    for epoch, decoder in checkpoint.items():
        torch.save(decoder, OUT / f"decoder_e{epoch}.pt")
    return int(chosen.epoch), float(chosen.strength), metrics


def evaluate(trainer, rows, epoch, strength):
    if strength:
        scored, parity = score_fields(trainer, rows, (strength,), epoch, True)
    else:
        scored = rows[["date", "event_id", "source_row", "ix", "iy", "iz", "voxel_volume_m3",
                       "in_common", "in_report_assisted"]].copy()
        scored["epoch"] = 0
        scored["strength"] = 0.0
        for metric in ("mass_nll", "hit_1", "hit_2p5"):
            scored[metric] = rows[f"{metric}_r3"]
        parity = 0.0
    scored["site"] = "6306"
    scored["method"] = "trained_triview_residual" if strength else "route3_fallback"
    summaries = []
    export = []
    for cohort, flag, expected in (("common", "in_common", 137), ("report_assisted", "in_report_assisted", 139)):
        out = scored[scored[flag] == 1].copy()
        assert len(out) == expected
        out["cohort"] = cohort
        export.append(out)
        comparison = out.merge(rows, on=["date", "event_id", "source_row"], suffixes=("", "_archive"),
                               validate="one_to_one")
        for ref, suffix in (("route3", "r3"), ("T_D2", "t")):
            for metric in ("mass_nll", "hit_1", "hit_2p5"):
                cand = comparison[metric].to_numpy(dtype=float)
                control = comparison[f"{metric}_{suffix}"].to_numpy(dtype=float)
                diff = cand - control
                summaries.append({"site": "6306", "cohort": cohort, "events": len(diff), "reference": ref,
                                  "metric": metric, "candidate_score": float(cand.mean()),
                                  "reference_score": float(control.mean()), "difference": float(diff.mean()),
                                  **paired_blocks(comparison.date, diff)})
    pd.concat(export).to_csv(OUT / "evaluation_events.csv", index=False)
    pd.DataFrame(summaries).to_csv(OUT / "evaluation_pairs.csv", index=False)
    return parity


def main():
    started = perf_counter()
    rows = frozen_replay.read_archive()
    validation = rows[rows.split == "validation"]
    assert len(validation) == 33
    trainer = Trainer()
    epoch, strength, validation_scores = train(trainer, validation)
    path = OUT / f"decoder_e{epoch}.pt"
    write_json(OUT / "validation_lock.json", {"epoch": epoch, "strength": strength, "checkpoint_sha256": sha(path),
                                             "validation_profile_sha256": sha(OUT / "validation_profile.csv"),
                                             "validation_score": float(validation_scores.iloc[0].mass_nll),
                                             "criterion": "within 33 validation events, exact mean mass NLL"})
    trainer.model.decoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    evaluation = rows[(rows.split == "evaluation") & ((rows.in_common == 1) | (rows.in_report_assisted == 1))]
    parity = evaluate(trainer, evaluation, epoch, strength)
    write_json(OUT / "evaluation_audit.json", {"route3_dense_event_nll_max_error": parity,
                                              "causal_train_features": True, "held_out_dates_frozen": True,
                                              "seconds": perf_counter() - started})
    print(f"Selected epoch={epoch} strength={strength}, outputs complete", flush=True)


if __name__ == "__main__":
    main()
