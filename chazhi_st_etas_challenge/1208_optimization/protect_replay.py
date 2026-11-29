"""Retain the exact reference zones while calibrating cell probabilities within them."""

from argparse import ArgumentParser
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibrate_triview import reference
from width_triview import narrow


HERE = Path(__file__).resolve().parent
OUT = HERE / "protected"
PREVIOUS = HERE / "width_views/validation_lock.json"
RETENTION = (0.0, 0.25, 0.50, 0.75, 1.0)
ALPHA = 0.10
EPS = 2e-5


def rank_region(logits, fraction):
    flat = logits.reshape(-1)
    k = math.floor(flat.numel() * fraction)
    cutoff = torch.topk(flat, k, sorted=False).values.min()
    admitted = flat > cutoff
    tied = torch.nonzero(flat == cutoff, as_tuple=True)[0]
    remaining = k - torch.count_nonzero(admitted).item()
    admitted[tied[:remaining]] = True
    if torch.count_nonzero(admitted).item() != k:
        raise ValueError("Physical volume rank rule did not select the exact requested number of cells")
    return admitted.reshape(logits.shape), cutoff


def probabilities(scores):
    return scores - torch.logsumexp(scores.flatten(), dim=0)


def protect(original, candidate):
    core, a = rank_region(original, 0.01)
    section, b = rank_region(original, 0.025)
    if torch.any(core & ~section) or float(a-b) < 4*EPS:
        raise ValueError("Rank boundaries are not separated")
    inner = torch.maximum(candidate, a + EPS)
    near = torch.minimum(torch.maximum(candidate, b + EPS), a - EPS)
    tail = torch.minimum(candidate, b - EPS)
    allocated = torch.where(core, inner, torch.where(section, near, tail))
    for expected, fraction in ((core, 0.01), (section, 0.025)):
        selected, _ = rank_region(allocated, fraction)
        if not torch.equal(expected, selected):
            raise ValueError("Projected probabilities changed a protected reporting region")
    return allocated


def score(replay, split, names):
    output = []
    original = replay.source_rows[split]
    seen = set()
    for n, day in enumerate(sorted({item[0] for item in original}), 1):
        obs = replay.data.days[day]
        if obs.split != split:
            raise ValueError(f"Unexpected phase for {day}")
        zyx = obs.cd_zyx.astype(int)
        coords = tuple(zyx.T)
        obs_rows = [original[day, event] for event in obs.cd_event_ids]
        for event, source, cell, obs_row in zip(obs.cd_event_ids, obs.cd_source_rows, zyx, obs_rows, strict=True):
            if (int(source), tuple(cell)) != (int(obs_row["source_row"]), tuple(int(obs_row[f"i{k}"]) for k in "zyx")):
                raise ValueError(f"Issue/grid/source mismatch: {day}/{event}")
            seen.add((day, event))
        time = replay.day_index[day]
        frozen = replay.frozen.components(time, "raw_dynamic").density_field()
        narrow_field = narrow(replay, time).density_field()
        original_log, narrow_log = [probabilities(torch.as_tensor(np.ascontiguousarray(field.transpose(2, 1, 0)),
                                                                device=replay.device).log_())
                                    for field in (frozen, narrow_field)]
        ms_log = replay.make_field("XYZ_MS", day, obs, coords)
        candidate_log = probabilities(torch.lerp(narrow_log, ms_log, ALPHA))
        for name in names:
            if name == "route3":
                forecast = original_log
            elif name == "protected_calibration":
                forecast = protect(original_log, candidate_log)
            else:
                retained = float(name.removeprefix("linear_tail_"))
                forecast = torch.lerp(candidate_log.exp(), original_log.exp(), retained).log_()
            top = forecast.max()
            integral = top.double() + ((forecast-top).exp().sum(dtype=torch.float64)).log()
            nll = (integral - forecast[coords].double()).cpu().numpy()
            hits = reference.rank_hits(forecast, zyx)
            for row, event, value, (hit1, hit25) in zip(obs_rows, obs.cd_event_ids, nll, hits, strict=True):
                if name == "route3" and abs(float(row["mass_nll"]) - value) > 2e-5:
                    raise ValueError(f"Route3 focal probability changed at {day}/{event}")
                output.append({"site": "1208", "cohort": "common", "split": split, "date": day,
                               "event_id": event, "method": name, "mass_nll": float(value), "hit_1": hit1,
                               "hit_2p5": hit25,
                               **{key: row[key] for key in ("source_row", "ix", "iy", "iz", "voxel_volume_m3")}})
        if n % 15 == 0:
            print(f"{split}: {n} dates", flush=True)
    if seen != set(original) or replay.max_delta["XYZ_MS"] > 2e-5:
        raise ValueError("Changed archive identities or reference scores")
    return pd.DataFrame(output)


def summary(frame):
    return frame.groupby("method", as_index=False).agg(events=("event_id", "size"), mass_nll=("mass_nll", "mean"),
                                                     hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).sort_values("mass_nll")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    replay = reference.Replay()
    past_lock = json.loads(PREVIOUS.read_text(encoding="utf-8"))
    if past_lock["alpha"] != ALPHA:
        raise ValueError("Different narrow+views lock")
    protocol = {"width_view_lock_sha256": reference.sha(PREVIOUS), "source": replay.source_lock(),
                "code_sha256": reference.sha(Path(__file__)), "retention_grid": list(RETENTION),
                "main_protection": "enforce exact original Route3 top 1% and top 2.5% masks by tierwise logit bounds",
                "linear_selection": "choose minimum validation NLL subject to both baseline hit counts",
                "research_status": "diagnostic defined after a one-event hit loss in the narrower prior experiments; evaluation happened on previously observed dates"}
    p = OUT / "protocol.json"
    r = OUT / "validation_forecasts.csv"
    l = OUT / "validation_lock.json"
    fixed = ("route3", "protected_calibration")
    if args.phase == "fit":
        p.write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
        validation = score(replay, "validation", [*fixed, *(f"linear_tail_{value:g}" for value in RETENTION)])
        result = summary(validation)
        ref = result[result.method == "route3"].iloc[0]
        pool = result[result.method.str.startswith("linear_tail_") & (result.hit_1 >= ref.hit_1) & (result.hit_2p5 >= ref.hit_2p5)]
        winner = pool.iloc[0].method
        result.to_csv(OUT / "validation_summary.csv", index=False)
        validation.to_csv(r, index=False)
        l.write_text(json.dumps({"chosen_linear": winner, "protocol_sha256": reference.sha(p),
                                 "validation_sha256": reference.sha(r)}, indent=2)+"\n", encoding="utf-8")
        print(result.to_string(index=False), winner, flush=True)
    else:
        saved = json.loads(l.read_text(encoding="utf-8"))
        if json.loads(p.read_text(encoding="utf-8")) != protocol or saved["protocol_sha256"] != reference.sha(p) or saved["validation_sha256"] != reference.sha(r):
            raise ValueError("Source or method selection was changed after validation")
        result = score(replay, "evaluation", [*fixed, saved["chosen_linear"]])
        result.to_csv(OUT / "evaluation_events.csv", index=False)
        summary(result).to_csv(OUT / "evaluation_summary.csv", index=False)
        print(summary(result).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
