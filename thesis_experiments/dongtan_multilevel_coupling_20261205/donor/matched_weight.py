"""Check energy composition at the same positive donor strength after source selection."""

import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from run_donor import (CAD_REGISTRATION, DOMAIN, MINING_ORDER, ROOT, _read, _scope, _sha, _write,
                       historical_frames, load_data, load_outlines, log_ratios, make_geometry,
                       monthly_fronts, score_receiver, summarize)


def run(source, output):
    output.mkdir(parents=True, exist_ok=False)
    frozen = _read(source)
    config = _read(DOMAIN)
    polygons = load_outlines()
    geometry = {face: make_geometry(face, polygons, config) for face in MINING_ORDER}
    cases, _ = historical_frames(geometry, polygons, _read(CAD_REGISTRATION))
    monthly = monthly_fronts(polygons)
    data = load_data()
    daily, _ = _scope(data)
    recipient = data.events.rename(columns={"local_x_m": "u_m", "local_y_m": "v_m"}).assign(in_map=True)
    periods = {"all": recipient,
               "initial_le400": recipient.loc[recipient["day"].isin(daily.index[daily["in_primary_scope"]])],
               "2023_2024": recipient.loc[recipient["day"].ge("2023-01-01")]}
    scored = []
    for mode, face in (("primary", "6306"), ("to_6303", "6303")):
        fits = frozen[mode]
        site = geometry[face]
        ratios = log_ratios(fits["fits"], site)
        cohorts = periods if face == "6306" else {"all": cases[face]}
        # A common positive weight of one-half is in the original candidate grid.
        # It is deliberately fixed for this diagnostic and is not a revised selector.
        half = {tuple(key.split("/")): {**value, "weight": 0.5} for key, value in fits["selection"].items()}
        for scope, points in cohorts.items():
            scored.append(score_receiver(face, site, ratios, half, points, monthly, scope, daily).assign(mode=mode))
    result = summarize(pd.concat(scored, ignore_index=True))
    result.to_csv(output / "summary.csv", index=False, encoding="utf-8-sig")
    _write(output / "protocol.json", {"weight": 0.5, "role": "fixed common positive donor weight diagnostic, no test-based selection",
                                      "strength_and_models": "reuse frozen chronological donor-only fits and selected shape strengths",
                                      "frozen_fits_sha256": _sha(source), "summary_sha256": _sha(output / "summary.csv")})
    return result


if __name__ == "__main__":
    directory = ROOT / "dongtan_multilevel_coupling_20261205/donor"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=Path, default=directory / "results/frozen_donor_fits.json")
    parser.add_argument("--output", type=Path, default=directory / "matched_weight")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.fits, args.output)
    print(result.query("arm == 'multilevel' and reference == 'direct'").to_string(index=False))
