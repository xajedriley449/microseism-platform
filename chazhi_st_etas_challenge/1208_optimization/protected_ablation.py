"""Check the incremental contribution of XYZ_MS within the identical protected zones."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assess import paired_intervals
from calibrate_triview import reference
from protect_replay import protect, probabilities
from width_triview import narrow


HERE = Path(__file__).resolve().parent
OUT = HERE / "protected_ablation"
MODEL = HERE / "protected/evaluation_events.csv"


def main():
    OUT.mkdir(exist_ok=True)
    replay = reference.Replay()
    candidate = pd.read_csv(MODEL, dtype={"event_id": str})
    candidate = candidate[candidate.method == "protected_calibration"]
    protocol = {"purpose": "fixed model ablation: remove XYZ_MS term, retain z-width and both exact Route3 masks",
                "full_model_evaluation_sha256": reference.sha(MODEL), "source": replay.source_lock(),
                "code_sha256": reference.sha(Path(__file__)), "selection": "none; fixed remove-three-view control"}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
    canonical = replay.source_rows["evaluation"]
    rows = []
    for k, day in enumerate(sorted({key[0] for key in canonical}), 1):
        obs = replay.data.days[day]
        zyx = obs.cd_zyx.astype(int)
        coordinate = tuple(zyx.T)
        ids = obs.cd_event_ids
        index = replay.day_index[day]
        arrays = (replay.frozen.components(index, "raw_dynamic").density_field(), narrow(replay, index).density_field())
        logs = [probabilities(torch.as_tensor(np.ascontiguousarray(value.transpose(2, 1, 0)), device=replay.device).log_())
                for value in arrays]
        protected = probabilities(protect(*logs))
        nll = -protected[coordinate].cpu().double().numpy()
        hits = reference.rank_hits(protected, zyx)
        for index, (event, value, (hit1, hit25)) in enumerate(zip(ids, nll, hits, strict=True)):
            archived = canonical[day, event]
            if (int(archived["source_row"]), tuple(int(archived[f"i{i}"]) for i in "zyx")) != (
                int(obs.cd_source_rows[index]), tuple(zyx[index]),
            ):
                raise ValueError(f"Catalogue mismatch on {day}/{event}")
            if (hit1, hit25) != (int(archived["hit_1"]), int(archived["hit_2p5"])):
                raise ValueError(f"Protected rank membership changed on {day}/{event}")
            rows.append({"site": "1208", "cohort": "common", "split": "evaluation", "date": day,
                         "event_id": event, "method": "protected_narrow_without_views", "mass_nll": value,
                         "hit_1": hit1, "hit_2p5": hit25,
                         **{col: archived[col] for col in ("source_row", "ix", "iy", "iz", "voxel_volume_m3")}})
        if k % 20 == 0:
            print(f"Ablation replay: {k} days", flush=True)
    control = pd.DataFrame(rows)
    control.to_csv(OUT / "evaluation_events.csv", index=False)
    matched = candidate.merge(control, on=["date", "event_id"], suffixes=("_full", "_control"), validate="one_to_one")
    if len(matched) != len(control) or len(matched) != len(candidate) or len(matched) != 105:
        raise ValueError("Comparison needs all 105 matching targets")
    diff = (matched.mass_nll_full-matched.mass_nll_control).to_numpy()
    result = {"events": len(matched), "full_model": float(matched.mass_nll_full.mean()),
              "zero_view_control": float(matched.mass_nll_control.mean()), "delta": float(diff.mean()),
              **paired_intervals(matched.date, diff, 1)}
    (OUT / "paired_with_views.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(result, flush=True)


if __name__ == "__main__":
    main()
