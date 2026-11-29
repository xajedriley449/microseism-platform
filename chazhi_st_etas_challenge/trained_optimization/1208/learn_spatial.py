"""Train three projected activity encoders and a raw-XYZ spatial residual for 1208."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
OLD_PATH = STUDY / "optimization/1208/experiment.py"
spec = importlib.util.spec_from_file_location("blocked_1208_comparison", OLD_PATH)
old = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = old
spec.loader.exec_module(old)

from frozen_v3 import PacketLibrary
from results.v3_marked_process.kernels import KernelSetting
from spatial import axis_mass


SAMPLE_COUNT = 24576
SHRINK = (0.125, 0.25, 0.5, 1.0)
RIDGE = (0.01, 0.075)
RAW_ARM = "raw_xyz"
ROUTE_ARM = "route3"
FROZEN_BLEND = "geometric_0.25"


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def paired(rows, candidate, reference):
    indexed = {(row["method"], row["date"], row["event_id"]): row for row in rows}
    keys = [(date, event) for method, date, event in indexed if method == candidate]
    dates = np.asarray([date for date, _ in keys], dtype="datetime64[D]")
    deltas = []
    for metric in ("mass_nll", "hit_1", "hit_2p5"):
        delta = np.asarray([indexed[candidate, *key][metric] - indexed[reference, *key][metric] for key in keys], dtype=float)
        result = {"method": candidate, "reference": reference, "metric": metric, "events": len(delta), "delta": delta.mean()}
        for label, blocks in (("14d", dates.astype(int) // 14), ("month", dates.astype("datetime64[M]"))):
            _, inverse = np.unique(blocks, return_inverse=True)
            weights = np.bincount(inverse)
            sums = np.bincount(inverse, weights=delta)
            draws = np.random.default_rng(1186306).integers(len(weights), size=(5000, len(weights)))
            result[f"lower_{label}"], result[f"upper_{label}"] = np.quantile(sums[draws].sum(1) / weights[draws].sum(1), [0.025, 0.975])
        deltas.append(result)
    return deltas


class ThreeViewResidual(nn.Module):
    """Local nonlinear plane encoders plus original mining and vertical strata inputs."""

    def __init__(self):
        super().__init__()
        self.views = nn.ModuleList(nn.Sequential(nn.Linear(3, 4), nn.SiLU()) for _ in range(3))
        self.context = nn.Sequential(nn.Linear(22, 4), nn.SiLU())
        self.score = nn.Sequential(nn.Linear(12 + 4, 8), nn.SiLU(), nn.Linear(8, 1))
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)

    def forward(self, x):
        view_blocks = [tower(x[:, 3 * i:3 * (i + 1)]) for i, tower in enumerate(self.views)]
        context = self.context(x[:, 9:])
        return 2 * torch.tanh(self.score(torch.cat([*view_blocks, context], dim=-1))).flatten()


class Study:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.data = old.pilot.load_spatial_pilot(old.PILOT)
        self.site = old.load_route_catalog()
        if any(not np.array_equal(self.data.edges[axis], edges) for axis, edges in zip("XYZ", self.site.edges)):
            raise ValueError("The reference grid and dated catalogue disagree")
        self.route = old.load_frozen(self.site)
        self.day_number = {day.isoformat(): i for i, day in enumerate(self.site.dates)}
        self.setting = KernelSetting(40.0, 5.0, 2.0, 0.05)
        self.total_cells = math.prod(self.data.shape)
        self.nz, self.ny, self.nx = self.data.shape
        self.plane_axes = ((0, 1), (0, 2), (1, 2))
        self.grid_batches = tuple(torch.arange(start, min(self.total_cells, start + 750_000), device=self.device)
                                  for start in range(0, self.total_cells, 750_000))
        geology = self.data.geology_z.T
        if geology.shape != (self.nz, 16):
            raise ValueError("The original strata tensor must have 16 slots")
        self.geology = torch.as_tensor(geology, device=self.device, dtype=torch.float32)
        self.truncated_library = PacketLibrary(self.site, self.route.library.prior)
        # Early training offsets use only independently available past catalogue stamps.
        self.past_offsets = np.searchsorted(self.site.times, np.arange(len(self.site.dates) + 1))
        self.smooth_prior_cumulative = tuple(np.cumsum(axis_mass(edges, self.site.xyz[:, axis], width), axis=0)
                                             for axis, (edges, width) in enumerate(zip(self.site.edges, (100, 100, 45))))
        self.reference_events = defaultdict(dict)
        self.archive = old.V4 / "1208/event_scores.csv"
        for row in old.read_rows(self.archive):
            if row["method"] == "raw_dynamic":
                self.reference_events[row["split"]][(row["date"], row["event_id"])] = row
        self.max_route_nll_error = 0.0

    def split_days(self, split):
        return [day for day in self.data.splits[split] if self.data.days[day].n_cd]

    def flatten(self, zyx):
        return torch.as_tensor(np.ravel_multi_index(zyx.T, self.data.shape), device=self.device)

    def fields(self, day, split):
        day_index = self.day_number[day]
        if split == "train":
            prefix = self.past_offsets[day_index]
            prior = tuple(0.95 * cumulative[prefix - 1] / prefix + 0.05 * np.diff(edge) / (edge[-1] - edge[0])
                          if prefix else np.diff(edge) / (edge[-1] - edge[0])
                          for cumulative, edge in zip(self.smooth_prior_cumulative, self.site.edges))
            self.truncated_library.prior["energy"] = prior
            component = self.truncated_library.components(day_index, "energy", self.setting)
        else:
            # Use the frozen spatial prior learned from the original training split.
            component = self.route.components(day_index, "rawJ").base
        base = torch.from_numpy(np.ascontiguousarray(component.density_field().transpose(2, 1, 0)))
        base = base.to(self.device).flatten()
        base /= base.sum()
        if base.min().item() <= 0:
            raise ValueError(f"Invalid raw-XYZ reference on {day}")
        normalized_mix = []
        weights = component.weight[1:]
        selected = component.source_indices[1:]
        lag = day_index - self.site.times[selected]
        if (lag <= 0).any() or (lag > 9.0).any():
            raise ValueError(f"Raw location inputs are outside the trailing window on {day}")
        high = self.site.energy_j[selected] >= 10_000
        axes = (component.x[1:], component.y[1:], component.z[1:])
        for left, right in self.plane_axes:
            a, b = axes[left], axes[right]
            floor = 0.03 / (a.shape[1] * b.shape[1])
            all_map = (a.T * weights) @ b
            high_map = (a.T * (weights * high)) @ b
            recent_map = (a.T * (weights * np.exp(-lag / 1.2))) @ b
            stack = np.stack([np.log1p(all_map / floor) / 6, 3 * high_map / (all_map + floor),
                              3 * recent_map / (all_map + floor)], axis=-1).astype(np.float32)
            normalized_mix.append(torch.from_numpy(stack).to(self.device))
        obs = self.data.days[day]
        if obs.history_days[-1] >= day or any((np.datetime64(day) - np.datetime64(t)).astype(int) < 2
                                              for t in obs.advance_days):
            raise ValueError(f"Unavailable catalogue or mining history for {day}")
        follow = torch.as_tensor(self.data.mining(day)[:3], device=self.device, dtype=torch.float32)
        face = float(self.route.face[day_index])
        offsets = None if math.isnan(face) else np.clip((0.5 * (self.site.edges[0][1:] + self.site.edges[0][:-1]) - face) / 350, -2, 2)
        face_x = torch.as_tensor(np.zeros(self.nx) if offsets is None else offsets,
                                 device=self.device, dtype=torch.float32)
        return base, normalized_mix, follow, face_x, float(offsets is not None)

    def features(self, indices, normalized_mix, follow, face_x, face_valid):
        x = indices % self.nx
        y = indices // self.nx % self.ny
        z = indices // (self.nx * self.ny)
        flags = torch.stack([z / self.nz, face_x[x], torch.full_like(z, face_valid, dtype=torch.float32)], dim=1)
        return torch.cat([normalized_mix[0][x, y], normalized_mix[1][x, z], normalized_mix[2][y, z], self.geology[z],
                          flags, follow.expand(len(indices), -1)], dim=1)

    def route_field(self, day, split):
        day_index = self.day_number[day]
        values = self.route.components(day_index, "raw_dynamic").density_field()
        base = torch.from_numpy(np.ascontiguousarray(values.transpose(2, 1, 0))).to(self.device).flatten()
        base /= base.sum()
        obs = self.data.days[day]
        if base.min().item() <= 0:
            raise ValueError(f"Invalid Route3 reference on {day}")
        target_scores = -base[self.flatten(obs.cd_zyx)].log().cpu().numpy()
        ref = self.reference_events[split]
        for event, coordinate, source, score in zip(obs.cd_event_ids, obs.cd_zyx, obs.cd_source_rows, target_scores):
            archived = ref[day, event]
            if tuple(coordinate) != tuple(int(archived[f"i{axis}"]) for axis in "zyx") or int(source) != int(archived["source_row"]):
                raise ValueError(f"Mismatched reference coordinates on {day}/{event}")
            self.max_route_nll_error = max(self.max_route_nll_error, abs(score - float(archived["mass_nll"])))
        return base

    @torch.no_grad()
    def prepared_train(self):
        samples, outcomes, n_events, dates = [], [], [], []
        for index, day in enumerate(self.split_days("train")):
            base, *parameters = self.fields(day, "train")
            seed = torch.Generator(device=self.device).manual_seed(120812 + self.day_number[day])
            cells = torch.multinomial(base, SAMPLE_COUNT, replacement=True, generator=seed)
            samples.append(self.features(cells, *parameters))
            example = self.features(self.flatten(self.data.days[day].cd_zyx), *parameters)
            outcomes.append(example)
            n_events.append(len(example))
            dates.append(day)
            if (index + 1) % 10 == 0:
                print(f"Prepared {index + 1} training dates", flush=True)
        if (len(dates), sum(n_events)) != (52, 83):
            raise ValueError("Unexpected 1208 training cohort")
        return torch.stack(samples), torch.cat(outcomes), torch.as_tensor(n_events, device=self.device), dates

    def fit(self, prepared, ridge):
        torch.manual_seed(120867)
        model = ThreeViewResidual().to(self.device)
        optimizer = torch.optim.LBFGS(model.parameters(), lr=0.8, max_iter=38, line_search_fn="strong_wolfe")
        samples, outcomes, n_events, _ = prepared
        size = samples.shape[-1]
        # This KL-like penalty discourages extreme end-to-end drift from the causal spatial offset.
        def closure():
            optimizer.zero_grad(set_to_none=True)
            sample_logit = model(samples.reshape(-1, size)).view(samples.shape[:2])
            event_logit = model(outcomes)
            correction = torch.logsumexp(sample_logit, dim=1) - math.log(samples.size(1))
            score = ((correction * n_events).sum() - event_logit.sum()) / outcomes.size(0)
            penalty = sample_logit.square().mean() + 0.02 * sum(p.square().sum() for p in model.parameters())
            loss = score + ridge * penalty
            loss.backward()
            return loss

        start = float(closure().detach())
        optimizer.step(closure)
        end = float(closure().detach())
        print(f"Learned residual ridge={ridge}: train loss {start:.6f} → {end:.6f}", flush=True)
        return model.eval(), {"training_start": start, "training_end": end}

    def residual_logits(self, model, parameters):
        return torch.cat([model(self.features(chunk, *parameters)) for chunk in self.grid_batches])

    @torch.no_grad()
    def infer(self, split, models, candidates):
        scores = []
        days = self.split_days(split)
        for index, day in enumerate(days):
            raw_base, *parameters = self.fields(day, split)
            route_base = self.route_field(day, split)
            base_log = {RAW_ARM: raw_base.log(), ROUTE_ARM: route_base.log()}
            obs = self.data.days[day]
            indices = self.flatten(obs.cd_zyx)
            for name in ("base", *models):
                group = [c for c in candidates if c[1] == name]
                if not group:
                    continue
                estimate = None if name == "base" else self.residual_logits(models[name], parameters)
                for (base, _, shrink, method) in group:
                    logits = base_log[base] if estimate is None else base_log[base] + shrink * estimate
                    # Whole-grid normalized likelihood. All 1208 cells are the same 125 m3.
                    norm = torch.logsumexp(logits, dim=0)
                    nll = (norm - logits[indices]).cpu().numpy()
                    hits = old.rank_hits(logits.reshape(self.data.shape), obs.cd_zyx) if split == "evaluation" else [(None, None)] * len(indices)
                    for event, source, xyz, n, (hit1, hit25) in zip(obs.cd_event_ids, obs.cd_source_rows, obs.cd_zyx, nll, hits):
                        scores.append({"site": "1208", "cohort": "common", "split": split, "method": method, "date": day,
                                       "event_id": event, "source_row": source, "ix": xyz[2], "iy": xyz[1], "iz": xyz[0],
                                       "voxel_volume_m3": 125.0, "mass_nll": n, "hit_1": hit1, "hit_2p5": hit25})
            if (index + 1) % 10 == 0 or (index + 1) == len(days):
                print(f"{split} exact grid {index + 1}/{len(days)}", flush=True)
        if self.max_route_nll_error > 2e-5:
            raise ValueError(f"Route3 archive mismatch: {self.max_route_nll_error}")
        expected = 56 if split == "validation" else 105
        if len(scores) != expected * len(candidates):
            raise ValueError(f"Unexpected aligned {split} support")
        return scores


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--stage", choices=("both", "fit", "evaluate"), default="both")
    options = args.parse_args()
    study = Study()
    paths = {str(r): HERE / f"residual_ridge{r}.pt" for r in RIDGE}
    inputs = {"code_sha256": old.sha(Path(__file__)), "route3_reference": old.sha(study.archive),
              "frozen_sources": study.site.source_hashes}
    bases = [(method, "base", 0.0, method) for method in (ROUTE_ARM, RAW_ARM)]
    lock_path = HERE / "fit_lock.json"
    if options.stage != "evaluate":
        prepared = study.prepared_train()
        fits = {}
        models = {}
        for r in RIDGE:
            label = str(r)
            models[label], fits[label] = study.fit(prepared, r)
            torch.save(models[label].state_dict(), paths[label])
        candidates = bases + [(base, label, scale, f"{base}_learned{label}_scale{scale}")
                              for label in models for base in (RAW_ARM, ROUTE_ARM) for scale in SHRINK]
        validation = study.infer("validation", models, candidates)
        old.save_csv(HERE / "validation_forecasts.csv", validation)
        ranking = sorted(old.summarize(validation), key=lambda row: (row["mass_nll"], row["method"]))
        old.save_csv(HERE / "validation_summary.csv", ranking)
        winner = ranking[0]["method"]
        learned = next(row["method"] for row in ranking if "_learned" in row["method"])
        lock = {"inputs": inputs, "models_sha256": {name: old.sha(path) for name, path in paths.items()},
                "candidates": candidates, "selected": winner, "selected_learned": learned,
                "validation_sha256": old.sha(HERE / "validation_forecasts.csv"), "seeds_samples": SAMPLE_COUNT,
                "train_dates": prepared[-1], "training": fits}
        write_json(lock_path, lock)
        print(f"Locked {winner}; best learned arm: {learned}", flush=True)
    if options.stage == "fit":
        return
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    if lock["inputs"] != inputs or lock["validation_sha256"] != old.sha(HERE / "validation_forecasts.csv") or any(
        old.sha(path) != lock["models_sha256"][name] for name, path in paths.items()
    ):
        raise ValueError("Locked model or experiment inputs changed before evaluation")
    models = {}
    for name, path in paths.items():
        model = ThreeViewResidual().to(study.device)
        model.load_state_dict(torch.load(path, map_location=study.device, weights_only=True))
        models[name] = model.eval()
    chosen = [tuple(c) for c in lock["candidates"] if c[3] in (ROUTE_ARM, RAW_ARM, lock["selected"], lock["selected_learned"])]
    evaluation = study.infer("evaluation", models, chosen)
    old.save_csv(HERE / "evaluation_forecasts.csv", evaluation)
    old.save_csv(HERE / "evaluation_summary.csv", old.summarize(evaluation))
    pairs = []
    for current in dict.fromkeys([lock["selected"], lock["selected_learned"]]):
        if current != ROUTE_ARM:
            same_baseline = RAW_ARM if current.startswith(RAW_ARM) else ROUTE_ARM
            for reference in dict.fromkeys([ROUTE_ARM, same_baseline]):
                pairs.extend(paired(evaluation, current, reference))
    if pairs:
        old.save_csv(HERE / "evaluation_pairs.csv", pairs)
    write_json(HERE / "audit.json", {"max_route_event_mass_nll_error": study.max_route_nll_error, "winner": lock["selected"]})


if __name__ == "__main__":
    main()
