"""Frozen-cohort sensitivity to extending ETAS validation down to one grid cell."""

from dataclasses import asdict
import json

import torch

from run_spatial import (
    HERE, THRESHOLD, Estimate, SiteModel, load_site, save_csv, save_json,
    score_site, validation_targets,
)


def check_site(name, target, device):
    target.mkdir(exist_ok=True)
    site = load_site(name)
    old_lock = json.loads((HERE / name / "fit_lock.json").read_text(encoding="utf-8"))
    original = Estimate(**old_lock["fit"])
    validation = validation_targets(site)
    models, trials = {}, [original]
    for threshold in (1000.0, THRESHOLD):
        model = SiteModel(site, threshold)
        models[threshold] = model
        for width in (5.0, 7.5):
            for ratio in (0.5, 1.0):
                trials.append(model.fit(width, width * ratio, validation))
    selected = min(trials, key=lambda fit: fit.validation_nll)
    save_csv(target / "validation_candidates.csv", [asdict(fit) for fit in sorted(trials, key=lambda fit: fit.validation_nll)])
    selected_new = selected != original
    if not selected_new:
        return {"site": name, "expanded_validation_preference": "unchanged", **asdict(original)}
    model = models[selected.threshold_j]
    save_json(target / "fit_lock.json", {
        **old_lock, "fit": asdict(selected),
        "fixed_high_energy_fraction": model.q_high,
        "training_exposure_days": len(model.train_days),
        "training_fit_events": len(model.train_ids),
        "post_primary_methodology": "validation-only bandwidth sensitivity extended down to one horizontal grid cell",
        "previous_validation_selected_fit": asdict(original),
    })
    score_site(site, target, device, 256, reuse_fit=True)
    return {"site": name, "expanded_validation_preference": "changed", **asdict(selected)}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(3)
    directory = HERE / "narrow_bandwidth"
    directory.mkdir(exist_ok=True)
    summary = [check_site(site, directory / site, device) for site in ("6306", "1208")]
    save_csv(directory / "summary.csv", summary)


if __name__ == "__main__":
    main()
