"""Compare cold-start fields when the first 400 m is known but no front report is used."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from d_initial_replay import (
    CUTOFF_M, DOMAIN, PROJECT, RECEIVER, SELECTIONS, Grid, _field_axes, _normalize,
    _paired_14day_interval, _read, _sha, _top_hits, _write, event_cells,
    load_outlines, make_geometry,
)


def _scenario_fields(fields, grid, bounds, step):
    cut_u, lower_v, _, upper_v = bounds
    fronts = cut_u + np.arange(0, CUTOFF_M + step / 2, step)
    sums = {key: np.zeros_like(mass) for key, mass in fields.items()}
    for front in fronts:
        row = {"face_u_m_d2": front, "v_min_m_d2": lower_v, "v_max_m_d2": upper_v}
        _, y_mass, x_mass, _ = _field_axes(grid, row, cut_u, historical_weight=0)
        factor = np.outer(y_mass, x_mass)
        for key, mass in fields.items():
            sums[key] += _normalize(mass * factor)
    return {key: _normalize(total / len(fronts)) for key, total in sums.items()}, fronts


def run(folder):
    selection_path = folder / "selection.json"
    scores_path = folder / "paired_events.csv"
    prior_path = folder / "frozen_6306_static_fields.npz"
    summary_path = folder / "summary.json"
    output_path = folder / "phase_only_sensitivity.csv"
    metadata_path = folder / "phase_only_sensitivity.json"
    if output_path.exists() or metadata_path.exists():
        raise FileExistsError("Phase-only sensitivity has already been written at this output.")
    selection, summary = _read(selection_path), _read(summary_path)
    assert _sha(selection_path) == summary["selection_sha256"]
    assert _sha(prior_path) == selection["frozen_6306_static_fields_sha256"]
    domain = _read(DOMAIN)
    polygons = load_outlines()
    geometry = make_geometry(RECEIVER, polygons, domain)
    grid = Grid.from_domain(domain)
    with np.load(prior_path) as frozen:
        for key, edge in zip(("x_edges", "y_edges"), geometry["edges"], strict=True):
            np.testing.assert_array_equal(frozen[key], edge)
        fields = {"geometry": frozen["geometry"],
                  **{name: frozen[f"{name}_selected"] for name in SELECTIONS}}
    # Uniform advance positions are scenarios, not inferred exposure durations.
    scenario, fronts = _scenario_fields(fields, grid, polygons[RECEIVER].bounds, domain["xy_cell_m"])

    scores = pd.read_csv(scores_path, parse_dates=["day"])
    scores = scores.loc[scores["comparison_family"].eq("static")].reset_index(drop=True)
    assert len(scores) == summary["primary_events"] and scores["event_id"].is_unique
    bins = event_cells(scores, geometry)
    base = scenario["geometry"].ravel()
    base_nll, base_hits = -np.log(base[bins]), _top_hits(base, bins, 0.2)
    rows = []
    for name in SELECTIONS:
        mass = scenario[name].ravel()
        score = -np.log(mass[bins])
        delta = score - base_nll
        hits = _top_hits(mass, bins, 0.2)
        rows.append({
            "selection": name,
            "weight": selection["routes"][name]["selected_weight"],
            "events": len(scores),
            "baseline_mean_nll": float(base_nll.mean()),
            "candidate_mean_nll": float(score.mean()),
            "delta_nll": float(delta.mean()),
            "paired_delta_nll_14day_95_interval": _paired_14day_interval(
                scores, pd.Timestamp(summary["first_issue_target_day"]), delta),
            "baseline_top20_hits": float(base_hits.sum()),
            "candidate_top20_hits": float(hits.sum()),
        })
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")
    _write(metadata_path, {
        "role": "Supplemental phase-aware comparison of the frozen spatial prior, with neither "
                "daily recipient fronts nor recipient monitoring history as predictors.",
        "definition": "The previous report specifies the first 400 m. Take the archived CAD "
                      "start-side U bound as the cut-eye proxy, evaluate common front multipliers "
                      "on equally spaced advance locations, and average the resulting normalized "
                      "maps equally in metres of advance. The average does not assume exposure "
                      "durations in the absence of daily face advance.",
        "front_positions_m_in_shared_U": fronts.tolist(),
        "unchanged_weight_selection_sha256": _sha(selection_path),
        "source_sha256": {str(path): _sha(path) for path in (
            prior_path, scores_path, summary_path, DOMAIN, Path(__file__),
            Path(__file__).with_name("d_initial_replay.py"), PROJECT / "dongtan_prior_experiment/spatial.py",
        )},
        "comparisons": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path,
                        default=PROJECT / "results/dongtan_d_mark_transfer_v1/cold_start")
    run(parser.parse_args().folder)
