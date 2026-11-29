"""Run 6306 continuously while using forecast draws as the next issue's C+D history."""

from argparse import ArgumentParser
from collections import deque
from datetime import date, timedelta
import json

import numpy as np
import pandas as pd
import torch

from main_replay import (ArchivedForecast, HERE, SEEDS, catalog_site, day_catalog, day_cells,
                         empty_day, explicit_probability, fit_catalog_generator, normalizers,
                         project, record_scores, volume_ranks)


def mining_inputs(engine, day_str):
    """Read the identical official engineering slices without fetching observed history frames."""
    ctx, day = engine.context, engine.t_index[day_str]
    arrays = {"xy": ctx["mine"], "xz": ctx["pm"]["xz"], "yz": ctx["pm"]["yz"]}
    return {view: (None, torch.as_tensor(np.concatenate((value[day - 2, :10], value[day, 10:]))[None],
                                          device=engine.device)) for view, value in arrays.items()}


def feedback_day(day, seed, params, face, edges, field):
    """Same predetermined event totals; replace high-energy sample positions by forecast draws."""
    xyz, times, energy = day_catalog(day, seed, "gaussian", params, face, edges)
    cd = energy >= 1e4
    if cd.any():
        rng = np.random.default_rng([seed, day, 49031])
        draws = rng.choice(field.size, size=np.count_nonzero(cd), p=field.ravel())
        cells = np.unravel_index(draws, field.shape)[::-1]
        for axis, (edge, index) in enumerate(zip(edges, cells, strict=True)):
            xyz[cd, axis] = rng.uniform(edge[index], edge[index + 1])
    return xyz, times, energy


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    forecast = ArchivedForecast("6306")
    engine, site = forecast.engine, forecast.site
    common = forecast.candidate_archive[forecast.candidate_archive.cohort == "common"]
    groups = dict(tuple(common.groupby("date")))
    packet, face = engine.r3.to_packet(), engine.r3.face
    params, scales = fit_catalog_generator(site, face), normalizers(engine)
    x, y, z = (np.diff(edges) for edges in site.edges)
    volume = z[:, None, None] * y[None, :, None] * x[None, None, :]
    seeds = SEEDS[:args.seeds]
    windows = {seed: deque([empty_day()], maxlen=9) for seed in seeds}
    scored, catalog_counts = [], []
    for step in range(args.days):
        day_str = (args.start + timedelta(days=step)).isoformat()
        day = forecast.dates[day_str]
        mining = mining_inputs(engine, day_str)
        mixture = np.zeros(volume.shape, dtype=np.float64)
        paths = {}
        for seed in seeds:
            history = catalog_site(site, list(windows[seed]))
            assert (history.times < day).all()
            path = explicit_probability(engine, packet, face, scales, history, day, day_str, mining)
            catalog_today = feedback_day(day, seed, params, face, site.edges, path)
            windows[seed].append(catalog_today)
            paths[seed] = path
            mixture += path / len(seeds)
            catalog_counts.append({"date": day_str, "simulation_day": step + 1, "seed": seed,
                                   "synthetic_ab": int((catalog_today[2] < 1e4).sum()),
                                   "synthetic_cd": int((catalog_today[2] >= 1e4).sum()),
                                   "input_ab": int((history.energy_j < 1e4).sum()),
                                   "input_cd": int((history.energy_j >= 1e4).sum())})
        day_events = groups.get(day_str)
        if day_events is not None:
            cells = day_cells(day_events)
            for seed, predicted in {**paths, "mean_field": mixture}.items():
                result = record_scores(day_events, volume_ranks(predicted, volume, cells), "feedback", str(seed))
                scored.append(result.assign(simulation_day=step + 1))
        if day_str == args.example:
            example = {f"{axis}_edges": edge for axis, edge in zip("xyz", site.edges, strict=True)}
            project(mixture, example, "feedback")
            example["date"] = np.asarray(day_str)
            np.savez_compressed(args.output / "example_maps.npz", **example)
        if step == 0 or (step + 1) % 10 == 0 or step + 1 == args.days:
            print(f"Synthetic feedback {step + 1}/{args.days} calendar days | {day_str}", flush=True)
        if scored and (step + 1) % 10 == 0:
            pd.concat(scored, ignore_index=True).to_csv(args.output / "events_in_progress.csv", index=False)

    rows = pd.concat(scored, ignore_index=True)
    rows.to_csv(args.output / "events.csv", index=False)
    pd.DataFrame(catalog_counts).to_csv(args.output / "synthetic_daily_counts.csv", index=False)
    summary = rows.groupby("seed").agg(events=("event_id", "size"), mass_nll=("mass_nll", "mean"),
                                        hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum")).reset_index()
    summary.to_csv(args.output / "summary.csv", index=False)
    audit = {"simulation_start": args.start.isoformat(), "simulation_days": args.days, "forecast_seeds": seeds,
             "training_rates_by_energy_band_per_day": params["band_rates"], "scored_events": int(rows.event_id.nunique()),
             "scored_positive_days": int(rows.date.nunique()), "origin": "Empty history before first issue",
             "generative_order": "Issue using previous synthetic catalog only; draw today's A+B from Gaussian and C+D "
                                 "from today's forecast; append for future issues. Train-only fixed Poisson count per band.",
             "scoring": "All calendar days run without observed catalog input. Only strict evaluation events scored."}
    (args.output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (args.output / "events_in_progress.csv").unlink(missing_ok=True)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2023, 4, 10))
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seeds", type=int, default=len(SEEDS), choices=(1, 2, 3))
    parser.add_argument("--example", default="2023-06-09")
    parser.add_argument("--output", type=type(HERE), default=HERE / "feedback")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
