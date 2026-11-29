"""Hold one measured front fixed and vary the recorded advance inputs."""

from copy import copy
import json

import numpy as np
import pandas as pd
import torch

from run_spatial import ROOT
from spatial_net import Scene, features, load_model
from analog_kde import Choice, Projection, available_fronts
from run_anchored import Fields
from fixed_protocol import engineering_inputs, source_count_model, threshold_for
from report_plots import morphology
from faces import load_all


@torch.inference_mode()
def compare(target, sources, device):
    case_date = "2023-04-01"
    day = int(np.flatnonzero(target.dates == case_date)[0])
    threshold = threshold_for(target)
    fold = ROOT / "fixed" / "nn" / target.name
    analog = ROOT / "fixed" / "analog" / target.name
    frozen = json.loads((analog / "frozen_source.json").read_text(encoding="utf8"))
    donor_thresholds = {site.name: threshold_for(site) for site in sources}
    if frozen["threshold_j"] != threshold or frozen["source_thresholds_j"] != donor_thresholds:
        raise ValueError(f"Frozen analogue cutoff mismatch for {target.name}: {analog}")
    analog_choice = Choice(frozen["analog_neighbors"], frozen["analog_kernel_m"], frozen.get("analog_across_to_along_ratio", 1.0))
    pool_choice = Choice(0, frozen["pooled_kernel_m"], frozen.get("pooled_across_to_along_ratio", 1.0))
    pairs = [(source, source.eligible) for source in sources]
    rate = source_count_model(pairs)
    models = {name: load_model(fold / f"{name}.pt", device) for name in ("unet", "unet_ab")}
    inputs = engineering_inputs(target)
    base = Fields(inputs, pairs, pool_choice)
    moving = bool(available_fronts(inputs)[day] and base.pools[True].size)
    pool = base.pools[moving]
    projection = Projection(inputs, day, pool, moving, base.uniform)
    gauss, pooled = base.prior(day)

    rows, predictions = [], {}
    for state, advance in (("observed_advance", target.advance[day]), ("lagged_advance_zero", np.zeros(3))):
        scenario = copy(inputs)
        scenario.advance = inputs.advance.copy()
        scenario.advance[day] = advance
        engineering = features(scenario)[[day]]
        mu = rate.forecast(engineering)[0]
        histogram = pool.neighborhood(pool.nearest(engineering[0]), analog_choice.neighbors)
        density, _ = pool.smooth(histogram, analog_choice, adaptive=True)
        predictions[state] = {"gaussian": gauss, "pooled_kde": pooled, "analog_kde": projection.field(density)}
        for name, (model, loc, scale) in models.items():
            scene = Scene(scenario, device, loc, scale)
            nodes = model(*scene.inputs(np.array([day])))[:, 0]
            predictions[state][name] = scene.mass(nodes)[0].cpu().numpy()
        for arm, field in predictions[state].items():
            case = {"site": target.name, "date": case_date, "threshold_j": threshold, "advance_condition": state,
                    "advance_day_m": advance[0], "advance_3d_m": advance[1], "advance_7d_m": advance[2],
                    "front_x_m": target.face_x[day], "model": arm, "expected_daily_events": mu}
            rows.append({**case, **morphology(field, *target.edges)})
    results = pd.DataFrame(rows)
    for arm, field in predictions["observed_advance"].items():
        shifted = predictions["lagged_advance_zero"][arm]
        results.loc[results.model == arm, "total_variation_between_conditions"] = np.abs(field - shifted).sum() / 2
    return results


if __name__ == "__main__":
    torch.set_num_threads(3)
    sites = load_all()
    donors = [site for name, site in sites.items() if name != "1208"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output = compare(sites["1208"], donors, device)
    output.to_csv(ROOT / "fixed" / "fixed_front_advance_sensitivity.csv", index=False)
