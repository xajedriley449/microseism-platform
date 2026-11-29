"""Test whether frozen XYZ views add to the validation-selected narrower spatial prior."""

from argparse import ArgumentParser
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from calibrate_triview import reference, paired_blocks
from frozen_v3 import FrozenComponents
from spatial import axis_mass


HERE = Path(__file__).resolve().parent
OUT = HERE / "width_views"
SOURCE_LOCK = HERE / "transport/validation_lock.json"
ALPHAS = (0.0, 0.10, 0.25)


def make_protocol(replay):
    prior = json.loads(SOURCE_LOCK.read_text(encoding="utf-8"))
    if prior["winner"] != "z_narrow":
        raise ValueError("This predeclared nested follow-on requires the locked narrower prior")
    return {"gamma": 1.0, "alphas": list(ALPHAS), "sigma_z_m": 3.5,
            "selection": "smallest exact validation NLL subject to matching both narrower-prior hit rates",
            "source": replay.source_lock(), "code_sha256": reference.sha(Path(__file__)),
            "width_validation_lock_sha256": reference.sha(SOURCE_LOCK),
            "design_timing": "combined protocol set after transport validation selection and before receiving its evaluation result"}


def narrow(replay, day):
    model = replay.frozen
    existing = model.components(day, "raw_dynamic")
    ids = existing.base.source_indices[1:]
    new_z = np.vstack((existing.base.z[0], axis_mass(model.site.edges[2], model.site.xyz[ids, 2], 3.5)))
    component = replace(existing.base, z=new_z)
    return FrozenComponents(component, existing.h_xz, component.integrate_xz(existing.h_xz))


def infer(replay, split, values):
    original = replay.source_rows[split]
    rows, keys = [], set()
    for n, day in enumerate(sorted({key[0] for key in original}), start=1):
        obs = replay.data.days[day]
        if obs.split != split:
            raise ValueError(f"Unexpected split for {day}")
        zyx = obs.cd_zyx.astype(int)
        coords = tuple(zyx.T)
        old_rows = [original[day, event] for event in obs.cd_event_ids]
        for event, source, cell, row in zip(obs.cd_event_ids, obs.cd_source_rows, zyx, old_rows, strict=True):
            if (int(source), tuple(cell)) != (int(row["source_row"]), tuple(int(row[f"i{i}"]) for i in "zyx")):
                raise ValueError(f"Mismatch at {day}/{event}")
            keys.add((day, event))
        area = narrow(replay, replay.day_index[day])
        xyz = area.density_field()
        if (xyz <= 0).any() or abs(float(xyz.sum(dtype=np.float64)) - 1) > 2e-6:
            raise ValueError(f"Bad probability field at {day}")
        direct = xyz[tuple(zyx[:, ::-1].T)]
        np.testing.assert_allclose(area.at_cells(zyx[:, ::-1]), direct, rtol=2e-5, atol=2e-10)
        narrow_log = torch.as_tensor(np.ascontiguousarray(xyz.transpose(2, 1, 0)), device=replay.device).log_()
        neural_log = replay.make_field("XYZ_MS", day, obs, coords)
        for value in values:
            grid = torch.lerp(narrow_log, neural_log, value) if value else narrow_log
            peak = grid.max()
            normalizer = peak.double() + (grid-peak).exp().sum(dtype=torch.float64).log()
            score = (normalizer - grid[coords].double()).cpu().numpy()
            hits = reference.rank_hits(grid, zyx)
            for row, event, nll, (hit1, hit25) in zip(old_rows, obs.cd_event_ids, score, hits, strict=True):
                rows.append({"site": "1208", "date": day, "split": split, "cohort": "common",
                             "method": f"z3.5_view{value:g}", "alpha": value, "event_id": event,
                             **{key: row[key] for key in ("source_row", "ix", "iy", "iz", "voxel_volume_m3")},
                             "mass_nll": float(nll), "hit_1": hit1, "hit_2p5": hit25})
        if n % 15 == 0:
            print(f"{split}: {n} dates", flush=True)
    if keys != set(original) or replay.max_delta["XYZ_MS"] > 2e-5:
        raise ValueError("Validation or evaluation source did not match")
    return pd.DataFrame(rows)


def summary(rows):
    return rows.groupby(["method", "alpha"], as_index=False).agg(
        n=("event_id", "size"), mass_nll=("mass_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"),
    ).sort_values(["mass_nll", "alpha"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("fit", "evaluate"))
    opt = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    replay = reference.Replay()
    protocol = make_protocol(replay)
    path = OUT / "protocol.json"
    lock_path = OUT / "validation_lock.json"
    val_path = OUT / "validation_forecasts.csv"
    if opt.phase == "fit":
        path.write_text(json.dumps(protocol, indent=2)+"\n", encoding="utf-8")
        val = infer(replay, "validation", ALPHAS)
        s = summary(val)
        raw = s[s.alpha == 0].iloc[0]
        choice = s[(s.hit_1 >= raw.hit_1) & (s.hit_2p5 >= raw.hit_2p5)].iloc[0]
        val.to_csv(val_path, index=False)
        s.to_csv(OUT / "validation_summary.csv", index=False)
        lock = {"alpha": float(choice.alpha), "validation_sha256": reference.sha(val_path),
                "protocol_sha256": reference.sha(path)}
        lock_path.write_text(json.dumps(lock, indent=2)+"\n", encoding="utf-8")
        print(s.to_string(index=False), lock, flush=True)
    else:
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        if json.loads(path.read_text(encoding="utf-8")) != protocol or lock["protocol_sha256"] != reference.sha(path) or lock["validation_sha256"] != reference.sha(val_path):
            raise ValueError("Validation, model or data changed after locking")
        rows = infer(replay, "evaluation", tuple(dict.fromkeys((0.0, lock["alpha"]))))
        rows.to_csv(OUT / "evaluation_events.csv", index=False)
        s = summary(rows)
        s.to_csv(OUT / "evaluation_summary.csv", index=False)
        print(s.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
