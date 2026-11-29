"""Exact log-pool diagnostic on two frozen 6306 probability fields."""

from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


OUT = Path(__file__).resolve().parent
EXPERIMENT = OUT.parents[1]
CODE = EXPERIMENT.parent
V4 = CODE / "chazhi_st_event_process/results/v4_energy_attribution"
RELEASE = CODE / "chazhi_st_release_benchmark"
sys.path[:0] = [str(RELEASE), str(V4), str(EXPERIMENT)]
import release_t_6306 as t_replay
from compare import paired_blocks
from run_attribution import load_frozen, load_site, tight_volume


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEEDS = (42, 43, 44)
ROUTE3 = "raw_dynamic"
T = "T_D2_refit"
ARCHIVE = V4 / "6306/event_scores.csv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_archive():
    data = pd.read_csv(ARCHIVE, dtype={"event_id": str})
    af = data[data.method.isin([ROUTE3, T])]
    ident = ["split", "date", "source_row", "event_id", "ix", "iy", "iz", "in_common", "in_report_assisted"]
    route = af[af.method == ROUTE3].drop(columns=["method"])
    neural = af[af.method == T][ident + ["mass_nll", "hit_1", "hit_2p5"]]
    both = route.merge(neural, on=ident, suffixes=("_r3", "_t"), validate="one_to_one")
    if len(both) != len(route) or len(both) != len(neural):
        raise ValueError("Archived route 3 and T lack complete matched event keys")
    return both.sort_values(["date", "event_id"])


class FrozenFields:
    def __init__(self, site, frozen):
        torch.set_num_threads(1)
        self.device = torch.device("cuda:0")
        self.site = site
        self.day_index = {day.isoformat(): i for i, day in enumerate(site.dates)}
        self.frozen = frozen
        self.context = t_replay.train.context()
        self.t_index = {str(day): i for i, day in enumerate(self.context["xy"].days)}
        grid = self.context["geo"]
        for got, expected in zip((grid.x_edges, grid.y_edges, grid.z_edges), self.site.edges, strict=True):
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-10)
        protocol = t_replay.OUT / "protocol.json"
        self.models, self.checkpoint_sha = {}, {}
        digest = sha(protocol)
        for seed in SEEDS:
            checkpoint_path = t_replay.OUT / "training/checkpoints" / f"T_seed{seed}_best.pt"
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            assert payload["protocol_hash"] == digest and payload["seed"] == seed
            model = t_replay.train.build_model("T", seed, self.device)
            model.load_state_dict(payload["model"])
            self.models[seed] = model.eval()
            self.checkpoint_sha[seed] = sha(checkpoint_path)

    def fields(self, day, events):
        route = self.frozen.day(self.day_index[day], (ROUTE3,))[ROUTE3].density_field().astype(np.float64)
        if not np.isclose(route.sum(), 1.0, atol=1e-6) or np.min(route) <= 0:
            raise ValueError(f"Invalid Route3 forecast field on {day}")
        route /= route.sum()
        batch, static = t_replay.prediction_inputs(self.context, "T", self.t_index[day], self.device)
        network = np.zeros(route.shape[::-1], dtype=np.float64)
        for model in self.models.values():
            field = t_replay.replay.predict(model, batch, static).astype(np.float64)
            network += field / (len(self.models) * field.sum())
        network = network.transpose(2, 1, 0)
        network /= network.sum()
        if network.min() <= 0 or not np.all(np.isfinite(network)):
            raise ValueError(f"Invalid T forecast field on {day}")
        cells = events[["ix", "iy", "iz"]].to_numpy(dtype=int)
        expected_r = events.mass_nll_r3.to_numpy()
        expected_t = events.mass_nll_t.to_numpy()
        residual_r = float(np.max(np.abs(-np.log(route[tuple(cells.T)]) - expected_r)))
        residual_t = float(np.max(np.abs(-np.log(network[tuple(cells.T)]) - expected_t)))
        if residual_r > 5e-5 or residual_t > 5e-4:
            raise ValueError(f"Archived event score parity failed for {day}: {residual_r:g}, {residual_t:g}")
        return route, network, cells, residual_r, residual_t


def normalized_log_pool(log_route, log_t, weight):
    fused = np.exp((1 - weight) * log_route + weight * log_t)
    fused /= fused.sum(dtype=np.float64)
    return fused


def score_events(events, fields, weights, with_hits):
    outputs = []
    parity = np.zeros(2)
    groups = list(events.groupby("date", sort=True))
    for index, (day, rows) in enumerate(groups, 1):
        route, network, cells, error_r3, error_t = fields.fields(day, rows)
        parity = np.maximum(parity, (error_r3, error_t))
        log_r, log_t = np.log(route), np.log(network)
        for weight in weights:
            mixed = normalized_log_pool(log_r, log_t, weight)
            out = rows[["split", "date", "event_id", "source_row", "in_common", "in_report_assisted"]].copy()
            out["three_view_weight"] = weight
            out["mass_nll"] = -np.log(mixed[tuple(cells.T)])
            if with_hits:
                ranked = tight_volume(mixed, cells, fields.site.edges, True)
                out["hit_1"] = ranked[0.01][0]
                out["hit_2p5"] = ranked[0.025][0]
            outputs.append(out)
        if index == 1 or index % 10 == 0 or index == len(groups):
            print(f"{rows.iloc[0]['split']} day {index}/{len(groups)} parity {parity.tolist()}", flush=True)
    return pd.concat(outputs, ignore_index=True), parity.tolist()


def archived_endpoint(events, endpoint):
    tag = "r3" if endpoint == 0 else "t"
    values = events[["split", "date", "event_id", "source_row", "in_common", "in_report_assisted"]].copy()
    values["three_view_weight"] = endpoint
    for metric in ("mass_nll", "hit_1", "hit_2p5"):
        values[metric] = events[f"{metric}_{tag}"].to_numpy()
    return values


def summarize_pair(evaluation, selected):
    rows = []
    for cohort, flag in (("strict", "in_common"), ("report_assisted", "in_report_assisted")):
        select = evaluation[(evaluation[flag] == 1) & (evaluation.three_view_weight == selected)]
        expected = 137 if cohort == "strict" else 139
        assert len(select) == expected
        for endpoint, reference in ((0.0, "route3"), (1.0, "T_D2")):
            ref = evaluation[(evaluation[flag] == 1) & (evaluation.three_view_weight == endpoint)]
            match = select.merge(ref, on=["date", "source_row", "event_id"], suffixes=("_candidate", "_reference"),
                                 validate="one_to_one")
            assert len(match) == expected
            for metric in ("mass_nll", "hit_1", "hit_2p5"):
                a = match[f"{metric}_candidate"].to_numpy(dtype=float)
                b = match[f"{metric}_reference"].to_numpy(dtype=float)
                difference = a - b
                rows.append({"cohort": cohort, "candidate": selected, "reference": reference, "metric": metric,
                             "events": len(difference), "candidate_score": np.mean(a), "reference_score": np.mean(b),
                             "difference": np.mean(difference), **paired_blocks(match.date, difference)})
    return pd.DataFrame(rows)


def main():
    archive = read_archive()
    validation = archive[archive.split == "validation"]
    assert len(validation) == 33
    site = load_site("6306")
    fields = FrozenFields(site, load_frozen(site))
    validation_scored, validation_parity = score_events(validation, fields, WEIGHTS, False)
    profile = validation_scored.groupby("three_view_weight", as_index=False).mass_nll.mean()
    profile = profile.sort_values(["mass_nll", "three_view_weight"])
    selected = float(profile.iloc[0].three_view_weight)
    profile.to_csv(OUT / "validation_profile.csv", index=False)
    validation_scored.to_csv(OUT / "validation_events.csv", index=False)
    selection = {"selected_three_view_weight": selected, "weights": WEIGHTS, "endpoint_tiebreak": "prefer smaller weight",
                 "objective": "validation event mean mass NLL", "validation_events": len(validation_scored) // len(WEIGHTS),
                 "input_event_archive_sha256": sha(ARCHIVE), "checkpoint_sha256": fields.checkpoint_sha,
                 "validation_mass_nll_parity_max": dict(zip((ROUTE3, T), validation_parity))}
    (OUT / "validation_lock.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Validation-selected weight on three-view T = {selected:g}", flush=True)
    evaluation = archive[(archive.split == "evaluation") & ((archive.in_common == 1) | (archive.in_report_assisted == 1))]
    ref_parts = [archived_endpoint(evaluation, endpoint) for endpoint in (0.0, 1.0)]
    if selected not in (0.0, 1.0):
        predicted, evaluation_parity = score_events(evaluation, fields, (selected,), True)
        ref_parts.append(predicted)
        (OUT / "evaluation_parity.json").write_text(json.dumps(evaluation_parity) + "\n", encoding="utf-8")
    scored = pd.concat(ref_parts, ignore_index=True)
    scored.to_csv(OUT / "evaluation_events.csv", index=False)
    summary = summarize_pair(scored, selected)
    with np.errstate(invalid="ignore"):
        summary.to_csv(OUT / "paired_results.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
