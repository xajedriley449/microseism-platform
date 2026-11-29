"""Train the pre-registered 1208 native-grid supplement without saving dense archives."""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import torch

import train_energy_v4 as core
from energy_v4_1208_native_data import load_1208_native_study
from external_1208_data import SOURCE_1208
from replay_data import ROOT, SEEDS, SOURCE


OUT = core.VERSION / "1208_5m"
FROZEN_CNN = SOURCE_1208 / "results/new6_spatial_pilot_v1/evaluation/by_run"


def frozen_cnn_path(seed):
    return FROZEN_CNN / f"XYZ_MS_seed{seed}.csv"


@torch.inference_mode()
def event_only_validation(model, data, dates, batch_days, path):
    model.eval()
    masses, source_dates, counts = [], [], []
    for date in dates:
        inputs, events = data.get([date])
        z, y, x = events[:, 1:4].long().T
        log_mass = core.predict(model, inputs)
        mass = log_mass[0, z, y, x].exp().cpu().numpy()
        if not np.isfinite(mass).all() or np.any(mass <= 0):
            raise ValueError(f"Invalid selected validation event probability on {date}")
        masses.extend(mass)
        source_dates.extend([date] * len(mass))
        counts.append(len(mass))
    if len(masses) != 56:
        raise ValueError("Expected 56 selected validation events")
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, dates=np.asarray(source_dates), event_mass=np.asarray(masses), counts=np.asarray(counts))
    temp.replace(path)


def registration(study):
    files = ("energy_v4_1208_native_data.py", "train_energy_v4_1208_native.py", "energy_v4_data.py",
             "train_energy_v4.py", "native_decoder_v4.py", "replay_v3_data.py", "external_1208_data.py", "encoders.py")
    tracker = dict(site="1208", grid_m=5, grid_shape_zyx=study.geo.shape, settings=core.knobs(study, 5),
                   grid_edges_xyz_m={a: getattr(study.geo, f"{a}_edges").tolist() for a in "xyz"},
                   physical_volume_m3=float(study.geo.volume.sum(dtype=np.float64)),
                   seeds=SEEDS, arms=core.ARMS, scoring_only_positive_dates=True,
                   inputs=study.audit, device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                   plan_sha256=core.sha(OUT / "protocol.md"), parent_plan_sha256=core.sha(core.VERSION / "protocol.md"),
                   files_sha256={f: core.sha(ROOT / f) for f in files},
                   shared_decoder_sha256=core.sha(SOURCE / "src/triview_joint_field.py"),
                   frozen_cnn_event_sha256={str(seed): core.sha(frozen_cnn_path(seed)) for seed in SEEDS})
    identity = hashlib.sha256(json.dumps(tracker, sort_keys=True).encode()).hexdigest()
    path = OUT / "training_protocol.json"
    if path.is_file():
        if core.read_json(path)["protocol_sha256"] != identity:
            raise ValueError("Native 1208 protocol or input identity changed")
    else:
        core.write_json(path, {**tracker, "protocol_sha256": identity})
        core.write_json(OUT / "normalization.json", study.normalization)
        holdout = set(study.dates["evaluation"])
        core.write_csv(OUT / "issue_eligibility.csv", [{**row, "pre_origin_eligible": row["issued"],
                       "issued": int(row["date"] in holdout), "streamed_for_scoring": int(row["date"] in holdout)}
                      for row in study.eligibility])
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("probe", "train"), required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Expected CUDA in env2")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    study = load_1208_native_study()
    identity = registration(study)
    device = torch.device("cuda")
    if args.stage == "probe":
        core.probe_native(study, OUT, device)
        return
    if not core.read_json(OUT / "native_preflight.json")["feasible"]:
        raise ValueError("Native 1208 resource gate did not pass")
    # Reuse the frozen v4 optimizer and selection implementation with a compact validation sink.
    dense_validation_writer = core.validation_mass
    core.validation_mass = event_only_validation
    try:
        dates = study.dates["train"] + study.dates["validation"]
        for arm in core.ARMS:
            inputs = core.EnergyBatches(study, dates, arm, device, labels=True)
            for seed in SEEDS:
                folder = OUT / "training" / f"{arm}_seed{seed}"
                core.train(study, 5, inputs, arm, seed, core.run_identity(study, 5, identity, arm, seed), folder)
            del inputs
    finally:
        core.validation_mass = dense_validation_writer
    core.freeze_checkpoints(OUT, study, 5, identity)


if __name__ == "__main__":
    main()
