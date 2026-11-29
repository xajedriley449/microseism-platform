"""Export strict 6306 XYZ marginals from the same two frozen probability fields."""
from datetime import date, timedelta
from pathlib import Path
import json
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "regional_replay_6306"))
from replay_regions import archive, MINING, MODEL_DIR, replay

counts, events = archive()
groups = {day: e for day, e in events.groupby("date")}
lock = json.loads((MODEL_DIR / "validation_lock.json").read_text(encoding="utf-8"))
checkpoint = MODEL_DIR / f"decoder_e{lock['epoch']}.pt"
assert replay.sha(checkpoint) == lock["checkpoint_sha256"]
trainer = replay.Trainer()
trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
trainer.model.eval()
positions = pd.read_csv(MINING).set_index("source_day")
fields = {k: [] for k in ("reference_xy", "corrected_xy", "reference_z", "corrected_z")}
faces = []
x, y, z = trainer.site.edges
parity = 0.0
start = perf_counter()
for i, day in enumerate(counts.index, 1):
    idx = trainer.index[day]
    lag_day = (date.fromisoformat(day) - timedelta(days=2)).isoformat()
    row = positions.loc[lag_day]
    if row.chainage_status != "reported_valid":
        raise ValueError(f"Missing D-2 face for {day}")
    face = float(row.face_u_m)
    np.testing.assert_allclose(face, trainer.r3.face[idx], atol=1e-3, rtol=0)
    faces.append(face)
    prior = trainer.r3.day(idx, ("raw_dynamic",))["raw_dynamic"].density_field().astype(np.float64)
    prior /= prior.sum()
    delta = trainer.exact_delta(idx)
    corrected = prior * np.exp(lock["strength"] * delta)
    corrected /= corrected.sum()
    trainer.cache.pop(idx, None)
    event = groups.get(day)
    if event is not None:
        cells = tuple(event[["ix", "iy", "iz"]].to_numpy(dtype=int).T)
        for field, k in ((prior, "reference"), (corrected, "corrected")):
            parity = max(parity, float(np.max(np.abs(-np.log(field[cells]) - event[f"mass_nll_{k}"]))))
        if parity > 1e-5:
            raise ValueError(f"Prior and correction failed original field verification on {day}: {parity:g}")
    for field, key in ((prior, "reference"), (corrected, "corrected")):
        fields[key + "_xy"].append(field.sum(axis=2))
        fields[key + "_z"].append(field.sum(axis=(0, 1)))
    if i == 1 or i % 25 == 0:
        print(f"{i}/{len(counts)} fields in {perf_counter()-start:.1f}s", flush=True)
pack = {key: np.stack(value) for key, value in fields.items()}
for key, values in pack.items():
    np.testing.assert_allclose(values.reshape(len(counts), -1).sum(1), 1, rtol=0, atol=1e-10)
candidate = OUT / "probability_marginals.partial.npz"
np.savez(candidate, dates=counts.index.to_numpy(dtype="str"), mu=counts.mu.to_numpy(),
         face_x=faces, x_edges=x, y_edges=y, z_edges=z, **pack)
candidate.replace(OUT / "probability_marginals.npz")
(OUT / "marginals_audit.json").write_text(json.dumps({"frozen_e20": checkpoint.as_posix(),
    "weights_sha256": lock["checkpoint_sha256"], "calendar_days": len(counts), "eligible_events": len(events),
    "max_abs_nll_archive_diff": parity, "seconds":perf_counter()-start}, indent=2)+"\n")
print(f"Complete. Max event score difference {parity:g}", flush=True)

