"""Issue a 24-hour research forecast from inputs available by Beijing midnight."""

from __future__ import annotations

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import gammainc

import energy_head
import time_head
from model import (
    CUTOFFS, ENERGY_EDGES, INDEPENDENT, PROJECT, RESULTS, SITES, TIME_BINS,
    localize_events, p_any, read_json, sha, time_and_energy, write_json,
)

sys.path.insert(0, str(INDEPENDENT))
import release as prior


def add_availability(coverage, path, issue_at):
    asof = {row["date"]: row.get("available_at") for row in prior._rows(path, {"date", "status"})}
    for row in coverage:
        day = date.fromisoformat(row["date"])
        row["available_at"] = prior.availability(asof[row["date"]], day, issue_at)


def require_forward_evidence(args, coverage, site, mining_audit, face_known_at):
    if args.historical_replay:
        return
    if any(row["status"] == "coverage_unknown" or row["available_at"] is None for row in coverage):
        raise ValueError("Forward mode requires an availability timestamp and non-unknown coverage for all nine days")
    if site.event_arrival_verified != len(site.times):
        raise ValueError("Forward mode requires the pre-issue availability time of each recent event")
    if mining_audit is not None and mining_audit["available_at"] is None:
        raise ValueError("Forward mode requires the availability time of supplied mining data")
    if args.face_x_d2 is not None and face_known_at is None:
        raise ValueError("Forward mode requires the availability time of the supplied workface coordinate")


def maximum_density_cell(p, edges):
    widths = [np.diff(ax) for ax in edges]
    density = p / widths[0][:, None, None] / widths[1][None, :, None] / widths[2][None, None, :]
    idx = np.unravel_index(np.argmax(density), p.shape)
    bounds = {axis: edge[i:i + 2].tolist() for axis, edge, i in zip("xyz", edges, idx, strict=True)}
    return {"bounds_m": bounds, "probability_mass_given_event": float(p[idx])}


def forecast(args):
    heads_path = RESULTS / f"{args.site}_heads.json"
    prior_path = INDEPENDENT / "results" / f"{args.site}_forecast_state.json"
    heads = read_json(heads_path)
    packet = read_json(prior_path)
    if packet["site"] != args.site or heads["site"] != args.site or heads["count_spatial_state_sha256"] != sha(prior_path):
        raise ValueError("Mismatched frozen model packets")
    if args.date <= date.fromisoformat(CUTOFFS[args.site]):
        raise ValueError("Issue date must follow the site model's selection cutoff")
    issue_at = datetime.combine(args.date, time.min, tzinfo=prior.BEIJING)
    site = prior._load_history(packet["spatial"], args.date, args.events)
    coverage = prior._load_coverage(site, args.coverage)
    add_availability(coverage, args.coverage, issue_at)
    counts, counts_audit = prior.read_count_history(args.count_history, packet["count"], site, coverage, issue_at)
    mining, mining_audit = prior.read_mining(args.mining, issue_at)
    face_day = args.date - timedelta(days=2)
    if args.face_available_at is not None and args.face_x_d2 is None:
        raise ValueError("A workface availability timestamp needs a coordinate")
    if args.face_x_d2 is not None and not np.isfinite(args.face_x_d2):
        raise ValueError("The workface X coordinate must be finite")
    face_known_at = prior.availability(args.face_available_at, face_day, issue_at)
    require_forward_evidence(args, coverage, site, mining_audit, face_known_at)

    history = localize_events(pd.read_csv(args.events, dtype={"timestamp": "string", "energy_j": float}))
    history["date"] = history.event_time.dt.normalize()
    issue_local = pd.Timestamp(args.date)
    time_method = "uniform" if args.uniform_time else heads["time"]["selected"]
    p_time = time_head.predict(heads["time"], history, issue_local, model=time_method)
    energy = energy_head.predict(heads["energy"], history, issue_local)
    mu = prior.predict_count(packet["count"], counts, mining)
    marks = time_and_energy(mu, p_time, energy.band_probabilities)
    p_xyz, xyz_mass, _ = prior.materialize(packet["spatial"], site, args.face_x_d2, "local_marked", packet["local_alpha"])
    expected_count = mu * p_xyz.astype(np.float64)

    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.site}_{args.date.isoformat()}"
    sources = {"heads": heads_path, "count_and_spatial": prior_path, "events": args.events,
               "coverage": args.coverage, "count_history": args.count_history}
    if args.mining is not None:
        sources["mining"] = args.mining
    with TemporaryDirectory(prefix="forecast_", dir=out) as staged:
        stage = Path(staged)
        grid = stage / f"{prefix}.npz"
        np.savez_compressed(
            grid, p_xyz=p_xyz, expected_count_xyz=expected_count, p_time=p_time,
            p_energy=energy.band_probabilities, energy_edges_j=ENERGY_EDGES,
            x_edges_m=site.edges[0], y_edges_m=site.edges[1], z_edges_m=site.edges[2],
            mu_cd=mu, issue_at=issue_at.isoformat(),
        )
        summary = {
            "site": args.site, "issue_at": issue_at.isoformat(),
            "valid_until_exclusive": (issue_at + timedelta(days=1)).isoformat(),
            "mode": "historical_replay" if args.historical_replay else "forward_research_forecast",
            "model": "separable marked Poisson forecast of catalog events",
            "time_method": time_method, "energy_method": heads["energy"]["method"],
            "forecast_hours": 24, "mu_cd": float(mu),
            "p_at_least_one": float(p_any(mu)), "p_at_least_two": float(gammainc(2, mu)),
            "energy_min_j": int(ENERGY_EDGES[0]),
            "energy_bands": [
                {"lower_j": int(lo), "upper_j": int(ENERGY_EDGES[i + 1]) if i < len(ENERGY_EDGES) - 1 else None}
                for i, lo in enumerate(ENERGY_EDGES)
            ],
            "time_bins_beijing": TIME_BINS, "forecast": marks,
            "energy_quantiles_given_event_j": {
                str(q): float(energy.quantile(q)) for q in (0.1, 0.5, 0.9)
            },
            "xyz": {"file": grid.name, "shape_xyz": list(p_xyz.shape), "probability_mass": xyz_mass,
                    "total_expected_count": float(expected_count.sum()), "densest_cell": maximum_density_cell(p_xyz, site.edges)},
            "sources_sha256": {name: sha(path) for name, path in sources.items()},
            "grid_sha256": sha(grid),
            "nine_day_coverage": coverage, "recent_events_with_available_at": site.event_arrival_verified,
            "count_history": counts_audit, "mining": mining_audit,
            "face_x_d2": {"source_date": face_day.isoformat(), "x_m": args.face_x_d2, "available_at": face_known_at},
            "usage": "research output; operational alerting requires prospective site validation",
        }
        report = stage / f"{prefix}.json"
        write_json(report, summary)
        grid.replace(out / grid.name)
        report.replace(out / report.name)
    print(out / report.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", required=True, choices=SITES)
    parser.add_argument("--date", required=True, type=date.fromisoformat)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--coverage", required=True, type=Path)
    parser.add_argument("--count-history", required=True, type=Path)
    parser.add_argument("--mining", type=Path)
    parser.add_argument("--face-x-d2", type=float)
    parser.add_argument("--face-available-at")
    parser.add_argument("--historical-replay", action="store_true")
    parser.add_argument("--uniform-time", action="store_true", help="use the uniform six-hour baseline")
    parser.add_argument("--output", type=Path, default=PROJECT / "forecasts")
    forecast(parser.parse_args())


if __name__ == "__main__":
    main()
