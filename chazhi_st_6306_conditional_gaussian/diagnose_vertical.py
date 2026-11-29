"""Describe the vertical redistribution of conditional probability during evaluation."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train import Experiment, HERE, batch_days


SELECTED = ("fixed_gaussian", "adaptive_gaussian", "fixed_residual", "adaptive_residual", "gru")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results_exact")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    experiment = Experiment("cuda" if torch.cuda.is_available() else "cpu")
    config = json.loads((args.results / "validation_lock.json").read_text(encoding="utf-8"))
    z_edges = experiment.data.edges[2]
    z_centers = (z_edges[:-1] + z_edges[1:]) / 2
    rows = []
    for split, days in experiment.cohorts.items():
        event_indices = np.concatenate([experiment.event_rows[day] for day in days])
        empirical = np.bincount(experiment.data.voxel[event_indices, 2], minlength=len(z_centers)) / len(event_indices)
        rows.extend({"split": split, "model": "observed_z", "z_m": z, "probability": p}
                    for z, p in zip(z_centers, empirical, strict=True))
    for arm in SELECTED:
        options = config["models"][arm]
        models = []
        for seed in config["seeds"][:len(options["epochs"])]:
            model = experiment.model(options["gaussian"], options["residual"], options["mode"], seed)
            state = torch.load(args.results / f"{arm}_seed{seed}.pt", weights_only=True, map_location="cpu")
            model.load_state_dict(state["model"])
            models.append(model.eval())
        days = experiment.cohorts["evaluation"]
        with torch.inference_mode():
            sample = experiment.inputs([days[0]])
            vertical = np.mean([model.vertical_mass(experiment.fine, experiment.grid, *sample).cpu().numpy()[0]
                                for model in models], axis=0)
            np.testing.assert_allclose(vertical, experiment.field(models, days[0]).sum(axis=(0, 1)), atol=2e-7, rtol=0)
            masses = np.concatenate([np.mean([model.vertical_mass(experiment.fine, experiment.grid, *experiment.inputs(batch)).cpu().numpy()
                                             for model in models], axis=0) for batch in batch_days(days)])
        weights = [len(experiment.event_rows[day]) for day in days]
        averages = np.average(masses, weights=weights, axis=0)
        rows.extend({"split": "evaluation", "model": arm, "z_m": z, "probability": p}
                    for z, p in zip(z_centers, averages, strict=True))
    pd.DataFrame(rows).to_csv(args.results / "vertical_profiles.csv", index=False)


if __name__ == "__main__":
    main()
