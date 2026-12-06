"""Apply the frozen temporal encoders to the pre-existing 93-day extension."""

import json
from unittest.mock import patch

import numpy as np
import torch

import run_new6_d2_encoder_ablation as experiment
import run_new6_strict_d2_extension as extension
from run_new6_strict_d2_threshold_100j import OUT as BASELINE


def main():
    spatial = experiment.strict
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    selection_path = experiment.OUT / "selected_encoder.json"
    locked = json.loads(selection_path.read_text(encoding="utf-8"))
    assert locked["selection_split"] == "validation"
    output = experiment.OUT / "extension_93days"
    output.mkdir(parents=True, exist_ok=True)
    source = extension.EXTENSION / "extension_events_local.csv"
    assert all(float(row["energy_j"]) >= 100 for row in spatial.read_csv(source))
    context, _ = experiment.make_context()
    grid = context["geo"]
    edges = grid.x_edges, grid.y_edges, grid.z_edges
    with patch.object(spatial, "OUT", BASELINE):
        cases, _ = extension.attach_extension(context, edges)
    model_values = experiment.static(context, device)
    volume = torch.as_tensor(np.diff(edges[2])[:, None, None] * np.diff(edges[1])[None, :, None]
                             * np.diff(edges[0])[None, None, :], device=device)
    indices = {str(day): index for index, day in enumerate(context["xy"].days)}
    archive = spatial.read_csv(BASELINE / "extension_93days/event_scores.csv")
    ref = {row["event_id"]: row for row in archive if row["model"] == "three_view"}
    rows = []
    for name in experiment.METHODS:
        assert locked["checkpoint_sha256"][name] == [spatial.sha(experiment.checkpoint_path(name, seed))
                                                    for seed in experiment.SEEDS]
        models = experiment.load_ensemble(name, device)
        for day, events in sorted(cases.items()):
            mass = experiment.predict_mass(models, context, indices[day], model_values, device)
            for (key, band, _, _), (nll, hit1, hit5) in zip(events, spatial.score(mass, events, volume), strict=True):
                row = {"date": day, "event_id": key[1], "source_row": key[0], "band": band, "model": name,
                       "xyz_density_nll": float(nll), "hit_1pct": int(hit1), "hit_5pct": int(hit5)}
                if name == "convgru":
                    frozen = ref[row["event_id"]]
                    assert abs(row["xyz_density_nll"] - float(frozen["xyz_density_nll"])) < 1e-4
                    assert all(row[field] == int(frozen[field]) for field in ("hit_1pct", "hit_5pct"))
                rows.append(row)
    rows += [{"date": row["date"], "event_id": row["event_id"], "source_row": row["source_row"],
              "band": int(row["band"]), "model": "KDE", "xyz_density_nll": float(row["xyz_density_nll"]),
              "hit_1pct": int(row["hit_1pct"]), "hit_5pct": int(row["hit_5pct"])}
             for row in archive if row["model"] == "KDE"]
    spatial.atomic_csv(output / "event_scores.csv", rows)
    summary = []
    for name in (*experiment.METHODS, "KDE"):
        for group, bands in (("C+D", (2, 3)), ("C", (2,)), ("D", (3,))):
            selected = [row for row in rows if row["model"] == name and row["band"] in bands]
            assert {"C+D": 10, "C": 9, "D": 1}[group] == len(selected)
            summary.append({"model": name, "energy_group": group, "events": len(selected),
                            "xyz_density_nll": float(np.mean([row["xyz_density_nll"] for row in selected])),
                            "hit_1pct": sum(row["hit_1pct"] for row in selected),
                            "hit_5pct": sum(row["hit_5pct"] for row in selected)})
    spatial.atomic_csv(output / "summary.csv", summary)
    spatial.atomic_json(output / "receipt.json", {"first": extension.FIRST, "last": extension.LAST,
                                                  "days": 93, "days_with_targets": len(cases),
                                                  "selected_encoder": locked["selected_encoder"],
                                                  "selection_sha256": spatial.sha(selection_path),
                                                  "catalogue_sha256": spatial.sha(source),
                                                  "frozen_convgru_reference_reproduced": True,
                                                  "role": "Post-selection descriptive check; no fitting or re-selection."})


if __name__ == "__main__":
    main()
