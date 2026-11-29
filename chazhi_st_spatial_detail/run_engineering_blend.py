"""Select a convex spatial blend on donor-only held-workface dates."""

from argparse import ArgumentParser
from functools import cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_engineering_additive import MODEL as ADDITIVE, SpatialGrid, fit, load_all
from analog_kde import available_fronts, prior_field
from evaluate import BLOCK_LENGTH, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, Evaluator, compare
from fixed_protocol import engineering_inputs, source_priors, threshold_for
from model import physical_uniform
from report_plots import morphology
from run_combination import HPD_LEVELS, calibration


HERE = Path(__file__).resolve().parent
ROOT = HERE / "next_experiments" / "engineering_scenarios"
MODEL = "engineering_blend"
WEIGHTS = np.array([0., .25, .50, .75, 1.])
METRICS = ("mass_nll", "hit_5", "hit_10")


def validation_dates(site):
    eligible = np.flatnonzero(site.eligible)
    return eligible[int(.8 * len(eligible)):]


def validate(grids, inner, training, paired_fit):
    held = grids[inner]
    days = validation_dates(held.site)
    shape, priors, stats = paired_fit(training)
    pure = engineering_inputs(held.site)
    uniform = physical_uniform(pure.edges)
    moving = available_fronts(pure) & (priors[1] is not None)
    losses = np.zeros(len(WEIGHTS))
    counts = held.tallies[days]
    for day in days[counts > 0]:
        ix, iy = held.event_cells[held.event_day == day].T
        g = prior_field(pure, day, priors, moving[day], uniform)[ix, iy]
        a = held.mass(shape, day)[ix, iy].astype(float)
        probabilities = (1 - WEIGHTS[:, None]) * g[None] + WEIGHTS[:, None] * a[None]
        losses -= np.log(probabilities).sum(axis=1)
    return [{"inner_held_face": inner, "threshold_j": threshold_for(inner), "training_faces": ",".join(training),
             "training_thresholds_j": json.dumps({face: threshold_for(face) for face in training}),
             "training_event_count": stats["source_events"], "first_validation_issue": held.dates[days[0]],
             "last_validation_issue": held.dates[days[-1]], "validation_days": len(days),
             "validation_events": int(counts.sum()), "additive_share": share, "location_nll_sum": loss}
            for share, loss in zip(WEIGHTS, losses, strict=True)]


def choose(grids, outer, paired_fit):
    donors = tuple(sorted(set(grids) - {outer}))
    rows = [row for inner in donors for row in validate(grids, inner, tuple(name for name in donors if name != inner), paired_fit)]
    detail = pd.DataFrame(rows)
    tally = detail.groupby("additive_share", as_index=False)[["location_nll_sum", "validation_events", "validation_days"]].sum()
    if tally.validation_events.eq(0).any():
        raise ValueError(f"No source-only validation events for {outer}")
    tally["location_nll_per_event"] = tally.location_nll_sum / tally.validation_events
    winner = tally.sort_values(["location_nll_sum", "additive_share"], kind="stable").iloc[0]
    return float(winner.additive_share), detail, tally


def matched_archives(target, gaussian_folder, additive_folder):
    indexes = []
    for folder in (gaussian_folder, additive_folder):
        with np.load(folder / "daily_index.npz", allow_pickle=False) as archive:
            indexes.append({key: archive[key] for key in ("dates", "x_edges", "y_edges", "threshold_j", "expected_count")})
    for key, values in indexes[0].items():
        np.testing.assert_array_equal(values, indexes[1][key], err_msg=f"Full-fold archives disagree on {key}")
    native = indexes[0]
    eligible = np.flatnonzero(target.site.eligible)
    np.testing.assert_array_equal(native["dates"], target.dates[eligible])
    np.testing.assert_array_equal(native["x_edges"], target.site.edges[0])
    np.testing.assert_array_equal(native["y_edges"], target.site.edges[1])
    np.testing.assert_equal(native["threshold_j"], threshold_for(target.site))
    if native["expected_count"].shape != (len(eligible),) or not np.isfinite(native["expected_count"]).all():
        raise ValueError(f"Invalid common count archive for {target.site.name}")
    fields = tuple(np.load(folder / f"daily_{arm}.npy", mmap_mode="r", allow_pickle=False)
                   for folder, arm in ((gaussian_folder, "gaussian"), (additive_folder, ADDITIVE)))
    shape = (len(eligible), *target.area.shape)
    if any(field.shape != shape or field.dtype != np.float32 for field in fields):
        raise ValueError(f"Expected native float32 field archives with shape {shape} for {target.site.name}")
    return native, fields


def case_templates(directory):
    skip = {"gaussian_xy", "unet_core_xy", "unet_engineering_xy"}
    cases = {}
    for path in sorted((directory / "cases").glob("*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            cases[path.stem] = {name: archive[name] for name in archive.files if name not in skip}
    return cases


def paired_components(output, folders, dates):
    ids = ["date", "event_id", "ix", "iy"]
    blend = pd.read_csv(output / "event_scores.csv").sort_values(ids).reset_index(drop=True)
    start = pd.Timestamp(str(dates[0]))
    blocks = (pd.to_datetime(blend.date) - start).dt.days.to_numpy() // BLOCK_LENGTH
    block_count = int((pd.Timestamp(str(dates[-1])) - start).days // BLOCK_LENGTH + 1)
    sample = np.random.default_rng(BOOTSTRAP_SEED).integers(block_count, size=(BOOTSTRAP_DRAWS, block_count))
    comparisons = []
    for folder, arm in zip(folders, ("gaussian", ADDITIVE), strict=True):
        source = pd.read_csv(folder / "event_scores.csv")
        matched = source.loc[source.model.eq(arm)].sort_values(ids).reset_index(drop=True)
        pd.testing.assert_frame_equal(matched[ids], blend[ids])
        comparisons.extend(compare(arm, MODEL, metric, matched[metric], blend[metric], blocks, sample,
                                   min_blocks=4, min_records=10) for metric in METRICS)
    pd.DataFrame(comparisons).to_csv(output / "paired_vs_components.csv", index=False)


def score_fold(output, target, gaussian_folder, additive_folder, share):
    native, (gaussian, additive) = matched_archives(target, gaussian_folder, additive_folder)
    cases = case_templates(gaussian_folder)
    if cases:
        (output / "cases").mkdir(exist_ok=True)
    fields = np.lib.format.open_memmap(output / f"daily_{MODEL}.npy", mode="w+", dtype=np.float32, shape=gaussian.shape)
    days = np.flatnonzero(target.site.eligible)
    season = set(days[np.rint(np.linspace(0, len(days) - 1, 25)).astype(int)])
    evaluator = Evaluator(output, threshold_for(target.site))
    shapes, calibration_days = [], []
    for index, day in enumerate(days):
        if share == 0:
            mass = gaussian[index]
        elif share == 1:
            mass = additive[index]
        else:
            mass = ((1 - share) * gaussian[index].astype(float) + share * additive[index]).astype(np.float32)
        fields[index] = mass
        mu = float(native["expected_count"][index])
        evaluator.score(target.site, day, MODEL, mass, mu)
        date = str(target.dates[day])
        events = target.event_day == day
        if day in season:
            shapes.append({"site": target.site.name, "date": date, "model": MODEL, "season_sample": True,
                           **morphology(mass, *target.site.edges)})
        covered = calibration(target.event_cells[events], mass, target.area)
        calibration_days.append({"site": target.site.name, "date": date, "model": MODEL, "events": int(events.sum()),
                                 **{f"hpd_{int(level * 100)}_covered": count for level, count in zip(HPD_LEVELS, covered, strict=True)}})
        if date in cases:
            packet = cases[date]
            np.testing.assert_array_equal(packet["observed_xy"], target.event_xy[events])
            np.savez_compressed(output / "cases" / f"{date}.npz", **packet,
                                learned_additive_share=np.asarray(share), **{f"{MODEL}_xy": mass,
                                f"{MODEL}_expected_count": np.asarray(mu), f"{MODEL}_prob_any_xy": -np.expm1(-mu * mass)})
    fields.flush()
    del fields
    np.savez_compressed(output / "daily_index.npz", **native)
    pd.DataFrame(shapes).to_csv(output / "morphology_sample.csv", index=False)
    pd.DataFrame(calibration_days).to_csv(output / "daily_calibration.csv", index=False)
    summary = evaluator.finish(reference=MODEL)
    paired_components(output, (gaussian_folder, additive_folder), native["dates"])
    return summary


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "blend")
    parser.add_argument("--gaussian", type=Path, default=ROOT / "neural")
    parser.add_argument("--additive", type=Path, default=ROOT / "additive")
    args = parser.parse_args()
    grids = {name: SpatialGrid(site) for name, site in load_all().items()}

    @cache
    def paired_fit(names):
        training = [grids[name] for name in names]
        beta, stats = fit(training)
        priors = source_priors([(grid.site, grid.site.eligible) for grid in training])
        return beta, priors, stats

    summaries = []
    for name, target in grids.items():
        output = args.output / name
        output.mkdir(parents=True, exist_ok=True)
        share, validation, tally = choose(grids, name, paired_fit)
        validation.insert(0, "outer_held_face", name)
        validation.to_csv(output / "inner_validation.csv", index=False)
        tally.to_csv(output / "weight_selection.csv", index=False)
        summary = score_fold(output, target, args.gaussian / name, args.additive / name, share)
        metadata = {"target": name, "threshold_j": threshold_for(name), "donors": {other: threshold_for(other) for other in grids if other != name},
                    "selected_additive_share": share, "selected_gaussian_share": 1 - share, "candidate_additive_shares": WEIGHTS.tolist(),
                    "selection": "Rotate each of the three source faces through an inner holdout. Fit Gaussian and additive shape on the other two, evaluate last 20% eligible issues of the inner held source. Minimize summed per-event location NLL. Break ties with smaller additive share.",
                    "interpretation": "Shares mix normalized conditional XY probability cell mass. The daily event rate is the existing, verified shared full-fold rate.",
                    "full_fold_archives": {"gaussian": str((args.gaussian / name).resolve()), "additive": str((args.additive / name).resolve())}}
        (output / "fits.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summaries.append(summary.assign(additive_share=share))
        print(f"{name}: selected {share:.2f} additive share from donor-only validation | {int(summary.events.iloc[0])} target events", flush=True)
    pd.concat(summaries, ignore_index=True).to_csv(args.output / "all_summary.csv", index=False)


if __name__ == "__main__":
    main()
