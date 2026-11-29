"""Validation-constrained confidence calibration and geometric three-view correction in 1208."""

from argparse import ArgumentParser
from collections import defaultdict
from datetime import date
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
OUT = HERE / "calibration"
EXPERIMENT = HERE.parent / "optimization/1208/experiment.py"
spec = importlib.util.spec_from_file_location("reference_1208_experiment", EXPERIMENT)
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)
sys.path.insert(0, str(HERE.parent))
from compare import paired_blocks


ALPHAS = (0.0, 0.10, 0.25, 0.40)
GAMMAS = (0.65, 0.80, 0.90, 1.0, 1.10, 1.25, 1.50)
GRID = tuple((alpha, gamma) for alpha in ALPHAS for gamma in GAMMAS)
BASE = (0.0, 1.0)
PREVIOUS = (0.25, 1.0)


def tag(candidate):
    alpha, gamma = candidate
    return f"a{alpha:g}_g{gamma:g}"


def receipt(replay):
    return {"source": replay.source_lock(), "code_sha256": reference.sha(Path(__file__))}


def protocol(replay):
    return {"calibration_grid": [list(x) for x in GRID],
            "selection": "minimum validation mass NLL among candidates with both tight-budget hit counts at least the Route3 validation count",
            "model": "normalized power of geometric mixture of exact Route3 and frozen XYZ_MS mass fields",
            "nominal_budget": [0.01, 0.025], "reference": list(BASE), "prior_geometric": list(PREVIOUS),
            "data_use": "56 validation events choose alpha and gamma; score frozen choices on 105 previously studied evaluation events",
            "receipt": receipt(replay)}


def stage(replay, split, candidates):
    output = []
    observations = replay.source_rows[split]
    groups = defaultdict(list)
    for alpha, gamma in candidates:
        groups[alpha].append(gamma)
    checked = set()
    days = sorted({day for day, _ in observations})
    for i, day in enumerate(days, start=1):
        obs = replay.data.days[day]
        if obs.split != split:
            raise ValueError(f"Date is outside requested replay split: {day}")
        zyx = obs.cd_zyx.astype(int)
        coords = tuple(zyx.T)
        sources = [observations[day, event] for event in obs.cd_event_ids]
        for ordinal, (event, archived) in enumerate(zip(obs.cd_event_ids, sources, strict=True)):
            if (int(obs.cd_source_rows[ordinal]), tuple(zyx[ordinal])) != (int(archived["source_row"]),
                                                                        tuple(int(archived[f"i{a}"]) for a in "zyx")):
                raise ValueError(f"Canonical grid or event source mismatch for {day}/{event}")
            checked.add((day, event))
        whole = replay.frozen.components(replay.day_index[day], "raw_dynamic").density_field()
        field = torch.as_tensor(np.ascontiguousarray(whole.transpose(2, 1, 0)), device=replay.device)
        if field.min().item() <= 0 or abs(field.sum(dtype=torch.float64).item() - 1) > 4e-6:
            raise ValueError(f"Nonprobability spatial field: {day}")
        log_r = field.log_()
        archived_mass = np.array([float(row["mass_nll"]) for row in sources])
        replay.max_delta["route3"] = max(replay.max_delta["route3"],
                                         float(np.max(np.abs(-log_r[coords].cpu().numpy()-archived_mass))))
        log_t = replay.make_field("XYZ_MS", day, obs, coords)
        for alpha, gammas in groups.items():
            paired = torch.lerp(log_r, log_t, alpha) if alpha else log_r
            # Positive powers keep the same per-issue order for all gamma at fixed alpha.
            hits = reference.rank_hits(paired, zyx)
            for gamma in gammas:
                logits = paired * gamma
                top = logits.max()
                normalizer = top.double() + (logits-top).exp().sum(dtype=torch.float64).log()
                nll = (normalizer - logits[coords].double()).cpu().numpy()
                for row, event, (h1, h25), score in zip(sources, obs.cd_event_ids, hits, nll, strict=True):
                    output.append({"site": "1208", "cohort": "common", "split": split, "date": day,
                                   "event_id": event, "source_row": row["source_row"],
                                   "ix": row["ix"], "iy": row["iy"], "iz": row["iz"],
                                   "voxel_volume_m3": row["voxel_volume_m3"], "method": tag((alpha, gamma)),
                                   "alpha": alpha, "gamma": gamma, "mass_nll": float(score),
                                   "hit_1": h1, "hit_2p5": h25})
        if i % 10 == 0 or i == len(days):
            print(f"{split}: {i}/{len(days)} days", flush=True)
    if checked != set(observations) or max(replay.max_delta.values()) > 2e-5:
        raise ValueError(f"Frozen forecast evidence mismatch: {replay.max_delta}")
    return pd.DataFrame(output)


def summarize(rows):
    return rows.groupby(["method", "alpha", "gamma"], as_index=False).agg(
        events=("event_id", "size"), mass_nll=("mass_nll", "mean"),
        hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"),
    ).sort_values(["mass_nll", "alpha", "gamma"])


def choose(table, family):
    ref = table[table.method == tag(BASE)].iloc[0]
    eligible = table[(table.hit_1 >= ref.hit_1) & (table.hit_2p5 >= ref.hit_2p5)]
    if family == "calibration":
        eligible = eligible[eligible.alpha == 0]
    if family == "threeview":
        eligible = eligible[eligible.alpha > 0]
    if eligible.empty:
        return None
    win = eligible.iloc[0]
    return (float(win.alpha), float(win.gamma))


def weekly_selection(rows):
    week = rows.date.map(lambda s: (date.fromisoformat(s)-date(2023, 3, 1)).days // 7)
    out = []
    for block in sorted(week.unique()):
        pick = choose(summarize(rows[week != block]), "overall")
        score = summarize(rows[week == block]).set_index("method")
        out.append({"week": block, "method_chosen_elsewhere": tag(pick), "events": score.loc[tag(BASE), "events"],
                    "route3_nll": score.loc[tag(BASE), "mass_nll"], "candidate_nll": score.loc[tag(pick), "mass_nll"]})
    return pd.DataFrame(out)


def score_pairs(rows, methods, refs):
    output = []
    index = ["date", "event_id"]
    for method in methods:
        for ref in refs:
            if method == ref:
                continue
            pairs = rows[rows.method == method].set_index(index).join(
                rows[rows.method == ref].set_index(index), lsuffix="_new", rsuffix="_ref", how="inner")
            if len(pairs) != 105:
                raise ValueError(f"Nonpaired focal forecasts for {method}/{ref}")
            for metric in ("mass_nll", "hit_1", "hit_2p5"):
                delta = (pairs[f"{metric}_new"]-pairs[f"{metric}_ref"]).to_numpy()
                output.append({"method": method, "reference": ref, "metric": metric, "events": len(delta),
                               "delta": delta.mean(), **paired_blocks(pairs.index.get_level_values("date"), delta)})
    return pd.DataFrame(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    study = reference.Replay()
    spec_path = OUT / "protocol.json"
    lock_path = OUT / "validation_lock.json"
    val_path = OUT / "validation_events.csv"
    if args.phase == "fit":
        spec_path.write_text(json.dumps(protocol(study), indent=2)+"\n", encoding="utf-8")
        val = stage(study, "validation", GRID)
        summary = summarize(val)
        selection = {name: choose(summary, name) for name in ("overall", "calibration", "threeview")}
        val.to_csv(val_path, index=False)
        summary.to_csv(OUT / "validation_summary.csv", index=False)
        weekly_selection(val).to_csv(OUT / "validation_week_check.csv", index=False)
        lock = {"selection": selection, "validation_sha256": reference.sha(val_path),
                "protocol_sha256": reference.sha(spec_path), "validation_max_replay_error": study.max_delta}
        lock_path.write_text(json.dumps(lock, indent=2)+"\n", encoding="utf-8")
        print(selection, flush=True)
    else:
        if json.loads(spec_path.read_text(encoding="utf-8")) != protocol(study):
            raise ValueError("Forecast protocol or files changed after source lock")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if lock["protocol_sha256"] != reference.sha(spec_path) or lock["validation_sha256"] != reference.sha(val_path):
            raise ValueError("Validation forecast lock failed")
        selected = [tuple(value) for value in lock["selection"].values() if value is not None]
        models = list(dict.fromkeys([BASE, *selected, PREVIOUS]))
        rows = stage(study, "evaluation", models)
        rows.to_csv(OUT / "evaluation_events.csv", index=False)
        summarize(rows).to_csv(OUT / "evaluation_summary.csv", index=False)
        calibration = lock["selection"]["calibration"]
        refs = [tag(BASE), tag(calibration)]
        score_pairs(rows, list(map(tag, models)), list(dict.fromkeys(refs))).to_csv(OUT / "evaluation_pairs.csv", index=False)
        (OUT / "audit.json").write_text(json.dumps({"scored_models": models, "max_replay_error": study.max_delta},
                                                 indent=2)+"\n", encoding="utf-8")
        print(summarize(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
