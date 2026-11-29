"""Validation-locked multiplicative three-view correction of Route 3 in 1208."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
ARCHIVE = WORKSPACE / "chazhi_st_event_process"
PILOT = WORKSPACE / "chazhi_1208_new6"
V4 = ARCHIVE / "results/v4_energy_attribution"
sys.path[:0] = [str(V4), str(PILOT / "scripts")]
from frozen_v3 import load_frozen
import run_spatial_pilot as pilot


WEIGHTS = (0.1, 0.25, 0.5, 1.0)
FAMILIES = ("geometric", "static_residual", "environment_residual")
ANCHORS = ("route3", "xyz", "xyz_ms")
GRID = ANCHORS + tuple(f"{family}_{weight:g}" for family in FAMILIES for weight in WEIGHTS
                       if not (family == "geometric" and weight == 1.0))
CAP = math.log(4.0)
BUDGETS = (0.01, 0.025)


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log_coefficients(candidate):
    family, value = candidate.rsplit("_", 1)
    return family, float(value)


def correction(log_r, log_s, log_h, log_background, candidate):
    if candidate == "route3":
        return log_r
    if candidate == "xyz":
        return log_h
    if candidate == "xyz_ms":
        return log_s
    family, weight = log_coefficients(candidate)
    if family == "geometric":
        return torch.lerp(log_r, log_s, weight)
    reference = log_background if family == "static_residual" else log_h
    return log_r + weight * torch.clamp(log_s - reference, min=-CAP, max=CAP)


def rank_hits(field, zyx):
    flat = field.reshape(-1)
    indices = np.ravel_multi_index(zyx.T, field.shape)
    results = []
    for i in indices:
        higher = torch.count_nonzero(flat > flat[i]).item()
        first_equal = torch.count_nonzero(flat[:i] == flat[i]).item()
        results.append([int(higher + first_equal < math.floor(flat.numel() * budget)) for budget in BUDGETS])
    return results


def load_route_catalog():
    path = ARCHIVE / "catalog.py"
    spec = importlib.util.spec_from_file_location("optimization_route_catalog_1208", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.load_site("1208")


class Replay:
    def __init__(self):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("The frozen three-view replay uses CUDA BF16")
        self.device = torch.device("cuda")
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = True
        self.data = pilot.load_spatial_pilot(PILOT)
        site = load_route_catalog()
        if not all(np.array_equal(self.data.edges[a], b) and np.allclose(np.diff(b), 5.0)
                   for a, b in zip("XYZ", site.edges, strict=True)):
            raise ValueError("Route3 and three-view must use the same regular 5 m cells")
        self.frozen = load_frozen(site)
        self.day_index = {day.isoformat(): i for i, day in enumerate(site.dates)}
        source_axes = self.frozen.library.prior["all"]
        x, y, z = [torch.as_tensor(axis, dtype=torch.float32, device=self.device).log() for axis in source_axes]
        self.log_background = z[:, None, None] + y[None, :, None] + x[None, None, :]
        self.inputs = pilot.ModelInputs(self.data, self.device)
        self.protocol_path = pilot.OUT / "protocol.json"
        protocol = json.loads(self.protocol_path.read_text(encoding="utf-8"))
        self.model_receipts = {}
        self.models = {}
        for arm in ("XYZ", "XYZ_MS"):
            self.models[arm] = []
            for seed in pilot.SEEDS:
                path = pilot.checkpoint(pilot.OUT, f"{arm}_seed{seed}", "best")
                self.model_receipts[f"{arm}/{seed}"] = sha(path)
                state = torch.load(path, map_location="cpu", weights_only=True)
                if (state["arm"], state["seed"], state["protocol_hash"]) != (arm, seed, protocol["sha256"]):
                    raise ValueError(f"Invalid frozen source checkpoint {path}")
                model, _ = pilot.initialize(arm, seed, self.device)
                model.load_state_dict(state["model"])
                self.models[arm].append((seed, model.eval()))
        self.route_path = V4 / "1208/event_scores.csv"
        self.source_rows = defaultdict(dict)
        for row in read_rows(self.route_path):
            if row["method"] == "raw_dynamic" and row["split"] in ("validation", "evaluation"):
                self.source_rows[row["split"]][(row["date"], row["event_id"])] = row
        self.neural_path = pilot.OUT / "evaluation/event_metrics.csv"
        self.seed_rows = {(row["arm"], int(row["seed"]), row["date"], row["event_id"]): float(row["density_nll"])
                          for row in read_rows(self.neural_path)
                          if row["arm"] in self.models and row["view"] == "XYZ" and
                          row["split"] in ("validation", "evaluation")}
        if {split: len(rows) for split, rows in self.source_rows.items()} != {"validation": 56, "evaluation": 105}:
            raise ValueError("Route3 validation/evaluation support changed")
        if len(self.seed_rows) != (56 + 105) * len(pilot.SEEDS) * len(self.models):
            raise ValueError("Frozen neural score support has changed")
        self.max_delta = {"route3": 0.0, "XYZ": 0.0, "XYZ_MS": 0.0}

    def source_lock(self):
        return {"code_sha256": sha(Path(__file__)), "weights": self.model_receipts,
                "route3_event_scores_sha256": sha(self.route_path), "neural_event_scores_sha256": sha(self.neural_path),
                "neural_protocol_sha256": sha(self.protocol_path), "catalog": self.frozen.site.source_hashes}

    def make_field(self, arm, day, obs, idx):
        size = len(self.models[arm])
        field = torch.zeros(self.data.shape, device=self.device, dtype=torch.float32)
        for seed, model in self.models[arm]:
            # Same predictor and arithmetic seed average as the frozen main paper replay.
            log_mass = self.inputs.predict(model, arm, day)
            current = -log_mass[idx].astype(float) + math.log(125.0)
            frozen = np.array([self.seed_rows[arm, seed, day, event] for event in obs.cd_event_ids])
            self.max_delta[arm] = max(self.max_delta[arm], float(np.max(np.abs(current - frozen))))
            field.add_(torch.as_tensor(log_mass, device=self.device).exp_(), alpha=1.0 / size)
        norm = field.sum(dtype=torch.float64)
        if abs(norm.item() - 1.0) > 4e-6 or field.min().item() <= 0:
            raise ValueError(f"Invalid three-view whole-grid distribution on {arm}/{day}")
        return field.log_() - norm.log().float()

    def score(self, split, candidates):
        result = []
        source = self.source_rows[split]
        days = sorted({day for day, _ in source})
        gathered = set()
        for number, day in enumerate(days, start=1):
            obs = self.data.days[day]
            if obs.split != split:
                raise ValueError(f"Replay date is not in the declared split: {day}")
            zyx = obs.cd_zyx.astype(int)
            coords = tuple(zyx.T)
            for n, event in enumerate(obs.cd_event_ids):
                archived = source[day, event]
                if (int(obs.cd_source_rows[n]), tuple(zyx[n])) != (int(archived["source_row"]),
                                                                  tuple(int(archived[f"i{a}"]) for a in "zyx")):
                    raise ValueError(f"Canonical grid or event source mismatch for {day}/{event}")
                gathered.add((day, event))
            field = self.frozen.components(self.day_index[day], "raw_dynamic").density_field()
            raster = torch.as_tensor(np.ascontiguousarray(field.transpose(2, 1, 0)), device=self.device)
            if raster.min().item() <= 0 or abs(raster.sum(dtype=torch.float64).item() - 1.0) > 4e-6:
                raise ValueError(f"Invalid Route3 whole-grid distribution on {day}")
            log_r = raster.log_()
            measured = -log_r[coords].cpu().numpy()
            archived = np.array([float(source[day, event]["mass_nll"]) for event in obs.cd_event_ids])
            self.max_delta["route3"] = max(self.max_delta["route3"], float(np.max(np.abs(measured - archived))))
            log_s = self.make_field("XYZ_MS", day, obs, coords)
            log_h = self.make_field("XYZ", day, obs, coords)
            for candidate in candidates:
                logits = correction(log_r, log_s, log_h, self.log_background, candidate)
                # Full grid log-normalizer, with double sum and a stable float shift.
                top = logits.max()
                log_norm = top.double() + (logits - top).exp().sum(dtype=torch.float64).log()
                event_nll = (log_norm - logits[coords].double()).cpu().numpy()
                hits = rank_hits(logits, zyx) if split == "evaluation" else [(None, None)] * len(zyx)
                for event, nll, (hit1, hit25) in zip(obs.cd_event_ids, event_nll, hits, strict=True):
                    result.append({"split": split, "date": day, "event_id": event, "method": candidate,
                                   "mass_nll": nll, "hit_1": hit1, "hit_2p5": hit25})
            if number % 10 == 0 or number == len(days):
                print(f"{split}: {number}/{len(days)} dates", flush=True)
        if gathered != set(source) or max(self.max_delta.values()) > 2e-5:
            raise ValueError(f"Frozen replay support or probability mismatch: {self.max_delta}")
        return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    return [dict(method=method, events=len(values), mass_nll=np.mean([r["mass_nll"] for r in values]),
                 hit_1=sum(r["hit_1"] for r in values) if values[0]["hit_1"] is not None else None,
                 hit_2p5=sum(r["hit_2p5"] for r in values) if values[0]["hit_2p5"] is not None else None)
            for method, values in groups.items()]


def paired(rows, winner):
    table = pd.DataFrame(rows)
    table.date = pd.to_datetime(table.date)
    results = []
    for alternative in (winner, "xyz_ms"):
        for target in ("route3", "xyz_ms"):
            if alternative == target:
                continue
            base = table[table.method == target].set_index(["date", "event_id"])
            compare = table[table.method == alternative].set_index(["date", "event_id"])
            for metric in ("mass_nll", "hit_1", "hit_2p5"):
                delta = compare[metric] - base[metric]
                dates = pd.DatetimeIndex(delta.index.get_level_values("date"))
                stats = {"method": alternative, "reference": target, "metric": metric,
                         "events": len(delta), "delta": delta.mean()}
                for name, block in (("14d", (dates - pd.Timestamp("1970-01-01")).days // 14),
                                    ("month", dates.to_period("M"))):
                    _, inverse = np.unique(block, return_inverse=True)
                    sizes = np.bincount(inverse)
                    sums = np.bincount(inverse, weights=delta.to_numpy())
                    draws = np.random.default_rng(1186306).integers(0, len(sizes), size=(5000, len(sizes)))
                    stats[f"lower_{name}"], stats[f"upper_{name}"] = np.quantile(
                        sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [0.025, 0.975])
                results.append(stats)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("all", "validation", "evaluation"), default="all")
    args = parser.parse_args()
    replay = Replay()
    lock = HERE / "validation_lock.json"
    validation_path = HERE / "validation_forecasts.csv"
    if args.stage != "evaluation":
        validation = replay.score("validation", GRID)
        order = sorted(summarize(validation), key=lambda row: (row["mass_nll"], GRID.index(row["method"])))
        winner = order[0]["method"]
        save_csv(validation_path, validation)
        save_csv(HERE / "validation_summary.csv", order)
        lock.write_text(json.dumps({"winner": winner, "source_lock": replay.source_lock(), "candidates": GRID,
                                    "validation_sha256": sha(validation_path)}, indent=2) + "\n", encoding="utf-8")
        print(f"Validation selected {winner}: NLL {order[0]['mass_nll']:.6f}", flush=True)
    if args.stage == "validation":
        return
    selected = json.loads(lock.read_text(encoding="utf-8"))
    if selected["source_lock"] != replay.source_lock() or selected["validation_sha256"] != sha(validation_path):
        raise ValueError("Experimental dependencies changed after validation selection")
    candidates = tuple(dict.fromkeys((*ANCHORS, selected["winner"])))
    evaluation = replay.score("evaluation", candidates)
    save_csv(HERE / "evaluation_forecasts.csv", evaluation)
    save_csv(HERE / "evaluation_summary.csv", summarize(evaluation))
    save_csv(HERE / "evaluation_pairs.csv", paired(evaluation, selected["winner"]))
    (HERE / "replay_audit.json").write_text(json.dumps({"max_archive_event_nll_delta": replay.max_delta}, indent=2) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
