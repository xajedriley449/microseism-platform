"""1208 Three-view correction with delayed feedback and bounded mixture weight."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import date
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "trained_optimization/1208"
SPEC = importlib.util.spec_from_file_location("trained_1208", SOURCE / "learn_spatial.py")
trained = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = trained
SPEC.loader.exec_module(trained)
old = trained.old

MODEL_IDS = ("0.01", "0.075")
MINIMUM_DELAY = 2
PRIOR_LOG_ODDS = -1.3862943611198906
CLIP_PER_EVENT = 1.25
EPS = 2e-5


@dataclass(frozen=True)
class Gate:
    method: str
    expert: str = "mean3"
    cap: float = 0.0
    half_life: int = 14
    response: float = 0.75
    fixed: bool = False


BASE = Gate("route3")
FROZEN_TRAINED = Gate("original_trained", expert="lead", cap=1.0, fixed=True)
FAMILIES = tuple(
    Gate(f"{expert}_d{days}_cap{cap:g}_k{response:g}", expert, cap, days, response)
    for expert in ("lead", "mean3")
    for days in (7, 14, 28)
    for cap in (0.25, 0.55)
    for response in (0.75, 1.50)
)
FIXED = tuple(Gate(f"fixed_{name}_{weight:g}", name, weight, fixed=True)
              for name in ("lead", "mean3") for weight in (0.15, 0.30))
CANDIDATES = (BASE, *FAMILIES, *FIXED)


def gating(gate: Gate, issued_day: str, past: list[tuple[str, dict[str, float]]]) -> float:
    if gate.fixed or gate.cap == 0.0:
        return gate.cap
    issue = date.fromisoformat(issued_day)
    feedback = 0.0
    for reported_day, rewards in past:
        lag = (issue - date.fromisoformat(reported_day)).days
        if lag >= MINIMUM_DELAY:
            feedback += math.exp2(-lag / gate.half_life) * rewards[gate.expert]
    odds = float(np.clip(PRIOR_LOG_ODDS + gate.response * feedback, -25.0, 25.0))
    return gate.cap / (1.0 + math.exp(-odds))


def sha(path: Path) -> str:
    return old.sha(path)


def check_causality() -> None:
    gate = FAMILIES[0]
    history = [("2023-03-01", {gate.expert: 1.0})]
    unavailable = [("2023-03-06", {gate.expert: 100.0}), ("2023-03-07", {gate.expert: 100.0})]
    assert gating(gate, "2023-03-07", history) == gating(gate, "2023-03-07", history + unavailable)
    assert gating(gate, "2023-03-07", history) != gating(gate, "2023-03-07", [])


class Replay:
    def __init__(self) -> None:
        self.study = trained.Study()
        self.learned_lock = json.loads((SOURCE / "fit_lock.json").read_text(encoding="utf-8"))
        self.models = {}
        self.hashes = {}
        for ridge in MODEL_IDS:
            path = SOURCE / f"residual_ridge{ridge}.pt"
            if sha(path) != self.learned_lock["models_sha256"][ridge]:
                raise ValueError(f"Unexpected weights hash for {ridge}")
            net = trained.ThreeViewResidual().to(self.study.device)
            net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            self.models[ridge] = net.eval()
            self.hashes[ridge] = sha(path)
        self.raw = {}
        for split in ("validation", "evaluation"):
            table = old.read_rows(SOURCE / f"{split}_forecasts.csv")
            self.raw[split] = {(r["date"], r["event_id"]): float(r["mass_nll"]) for r in table
                               if r["method"] == "route3_learned0.01_scale1.0"}
        self.max_learned_error = 0.0

    def source_lock(self) -> dict:
        return {
            "code_sha256": sha(Path(__file__)),
            "train_module_sha256": sha(SOURCE / "learn_spatial.py"),
            "learned_weights": self.hashes,
            "catalogue": self.study.site.source_hashes,
            "route3_archive": sha(self.study.archive),
            "train_receipt": sha(SOURCE / "fit_lock.json"),
            "expert_validation_archive": sha(SOURCE / "validation_forecasts.csv"),
        }

    @torch.inference_mode()
    def run(self, split: str, candidates: tuple[Gate, ...], past=None) -> tuple[list[dict], list[tuple[str, dict]]]:
        if past is None:
            past = []
        rows = []
        days = self.study.split_days(split)
        for number, day in enumerate(days, start=1):
            obs = self.study.data.days[day]
            cells = self.study.flatten(obs.cd_zyx)
            route = self.study.route_field(day, split)
            log_route = route.log()
            # Plane features and the 22 environmental inputs are identical to training.
            raw_base, *parameters = self.study.fields(day, split)
            del raw_base
            learned = []
            for net in self.models.values():
                logit = self.study.residual_logits(net, parameters) + log_route
                learned.append((logit - torch.logsumexp(logit, dim=0)).exp())
            fields = {"lead": learned[0], "mean3": 0.5 * (learned[0] + learned[1])}
            lead_nll = -learned[0][cells].log().cpu().numpy()
            archived = np.asarray([self.raw[split][day, event] for event in obs.cd_event_ids])
            self.max_learned_error = max(self.max_learned_error, float(np.max(np.abs(lead_nll - archived))))
            likelihood_ratio = {
                name: float((field[cells].log() - log_route[cells]).clamp(-CLIP_PER_EVENT, CLIP_PER_EVENT).sum().item())
                for name, field in fields.items()
            }
            # The gate always issues before appending the current date to the feedback log.
            gates = [(variant, gating(variant, day, past)) for variant in candidates]
            cached = {}
            for variant, weight in gates:
                score_key = (variant.expert if weight else "base", weight)
                if score_key not in cached:
                    density = torch.lerp(route, fields[variant.expert], weight) if weight else route
                    norm = density.sum(dtype=torch.float64)
                    if abs(norm.item() - 1.0) > 1e-5:
                        raise ValueError(f"Non-normalized distribution: {day}/{variant.method}")
                    nll = (norm.log() - density[cells].double().log()).cpu().numpy()
                    hits = old.rank_hits(density.reshape(self.study.data.shape), obs.cd_zyx)
                    cached[score_key] = nll, hits
                nll, hits = cached[score_key]
                for event, src, (iz, iy, ix), value, (hit1, hit25) in zip(
                    obs.cd_event_ids, obs.cd_source_rows, obs.cd_zyx, nll, hits, strict=True
                ):
                    rows.append({
                        "site": "1208", "cohort": "common", "split": split, "method": variant.method, "date": day,
                        "event_id": event, "source_row": src, "ix": ix, "iy": iy, "iz": iz, "voxel_volume_m3": 125.0,
                        "gate_weight": weight, "mass_nll": value, "hit_1": hit1, "hit_2p5": hit25,
                    })
            past.append((day, likelihood_ratio))
            if number % 5 == 0 or number == len(days):
                print(f"{split}: {number}/{len(days)} exact grids", flush=True)
        if self.max_learned_error > EPS or self.study.max_route_nll_error > EPS:
            raise ValueError(f"Frozen forecasts changed: Route3={self.study.max_route_nll_error}, "
                             f"learned={self.max_learned_error}")
        expected = 56 if split == "validation" else 105
        if len(rows) != expected * len(candidates):
            raise ValueError(f"Wrong event support {split}: {len(rows)}")
        return rows, past


def select_validation(rows: list[dict]) -> tuple[Gate, list[dict]]:
    summary = old.summarize(rows)
    scores = defaultdict(dict)
    for r in rows:
        scores[r["method"]][r["date"], r["event_id"]] = r["mass_nll"]
    base = scores[BASE.method]
    base_summary = next(row for row in summary if row["method"] == BASE.method)
    for record in summary:
        vector = scores[record["method"]]
        blocks = defaultdict(list)
        for event, base_nll in base.items():
            day = int(event[0][-2:])
            blocks[(day - 1) // 10].append(vector[event] - base_nll)
        excess = max(float(np.mean(values)) for values in blocks.values())
        total_delta = record["mass_nll"] - base_summary["mass_nll"]
        record["mean_delta"] = total_delta
        record["worst_validation_block_delta"] = excess
        record["validation_objective"] = total_delta + 0.4 * max(0.0, excess)
        record["eligible"] = record["hit_1"] >= base_summary["hit_1"] and record["hit_2p5"] >= base_summary["hit_2p5"]
    eligible = [row for row in summary if row["eligible"] and row["method"] != FROZEN_TRAINED.method]
    winner = min(eligible, key=lambda r: (r["validation_objective"], r["method"] != "route3", r["method"]))
    return next(g for g in CANDIDATES if g.method == winner["method"]), summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "evaluate"), required=True)
    args = parser.parse_args()
    check_causality()
    replay = Replay()
    lock_file = HERE / "validation_lock.json"
    feedback_file = HERE / "validation_feedback.json"
    if args.stage == "fit":
        rows, feedback = replay.run("validation", (*CANDIDATES, FROZEN_TRAINED))
        winner, summary = select_validation(rows)
        old.save_csv(HERE / "validation_forecasts.csv", rows)
        old.save_csv(HERE / "validation_summary.csv", summary)
        trained.write_json(feedback_file, feedback)
        lock = {
            "winner": asdict(winner), "candidates": [asdict(gate) for gate in CANDIDATES],
            "source_lock": replay.source_lock(), "validation_sha256": sha(HERE / "validation_forecasts.csv"),
            "feedback_sha256": sha(feedback_file), "validation_scope": "24 dates and 56 events",
            "min_receipt_days": MINIMUM_DELAY,
        }
        trained.write_json(lock_file, lock)
        print("Locked March validation", asdict(winner), flush=True)
        return
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    if (lock["source_lock"] != replay.source_lock()
            or lock["validation_sha256"] != sha(HERE / "validation_forecasts.csv")
            or lock["feedback_sha256"] != sha(feedback_file)):
        raise ValueError("Source, code or pre-evaluation lock changed")
    winner = Gate(**lock["winner"])
    feedback = json.loads(feedback_file.read_text(encoding="utf-8"))
    if max(day for day, _ in feedback) >= min(replay.study.split_days("evaluation")):
        raise ValueError("Validation feedback crosses evaluation issue times")
    candidates = tuple({g.method: g for g in (BASE, winner, FROZEN_TRAINED)}.values())
    rows, feedback2 = replay.run("evaluation", candidates, feedback)
    old.save_csv(HERE / "evaluation_forecasts.csv", rows)
    summary = old.summarize(rows)
    old.save_csv(HERE / "evaluation_summary.csv", summary)
    pairs = trained.paired(rows, FROZEN_TRAINED.method, BASE.method)
    if winner != BASE:
        pairs.extend(trained.paired(rows, winner.method, BASE.method))
    old.save_csv(HERE / "evaluation_pairs.csv", pairs)
    trained.write_json(HERE / "audit.json", {
        "source_lock": replay.source_lock(), "evaluation_lock_sha256": sha(lock_file),
        "evaluation_sha256": sha(HERE / "evaluation_forecasts.csv"),
        "max_route_archive_nll_delta": replay.study.max_route_nll_error,
        "max_trained_archive_nll_delta": replay.max_learned_error,
        "n_feedback_days_including_validation": len(feedback2),
    })
    print("Evaluation", summary, flush=True)


if __name__ == "__main__":
    main()
