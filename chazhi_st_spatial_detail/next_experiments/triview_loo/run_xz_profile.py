"""Keep the transported XZ marginal fixed and test lateral probability corrections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "xz_profile"
FACES = ("6306", "1208", "7303", "7304")
KEYS = ["date", "event_id", "ix", "iy", "iz"]
BASELINE = "transported_xz"
ORIGINAL = "original_xz"
CONDITIONALS = {
    "anisotropic": HERE / "anisotropic" / "whole_face",
    "transported": HERE / "transported" / "whole_face",
}
WEIGHTS = {"primary_25": .25, "sensitivity_50": .5}
METRICS = ("xyz_nll", "xz_nll", "z_nll", "y_given_xz_nll")
PERTURBATIONS = tuple(f"{source}_{preset}" for source in CONDITIONALS for preset in WEIGHTS)


def read_arm(folder, arm):
    values = pd.read_csv(folder / "event_scores.csv", dtype={"event_id": str})
    values = values.loc[values.model.eq(arm)].set_index(KEYS).sort_index()
    if not len(values) or values.index.has_duplicates:
        raise ValueError(f"Invalid event scoring keys in {folder} arm {arm}")
    values = values[["xyz_nll", "xz_nll", "z_nll"]].copy()
    values["y_given_xz_nll"] = values.xyz_nll - values.xz_nll
    if not np.isfinite(values).all(axis=None) or values.y_given_xz_nll.min() < -2e-6:
        raise ValueError(f"Invalid conditional event probabilities in {folder} arm {arm}")
    return values


def check_recipe(folder, face):
    recipe = json.loads((folder / "fit.json").read_text(encoding="utf-8"))
    if (recipe["target"] != face or set(recipe["sources"]) != set(FACES) - {face}
            or recipe["scope"] != "whole_face"):
        raise ValueError(f"Unexpected donor provenance at {folder}")


def mix_scores(anchor, other, weight):
    values = anchor.copy()
    # Work in log probability to preserve small genuine tail likelihoods.
    base_log = -anchor.y_given_xz_nll.to_numpy()
    other_log = -other.y_given_xz_nll.to_numpy()
    values["y_given_xz_nll"] = -np.logaddexp(np.log1p(-weight) + base_log, np.log(weight) + other_log)
    values["xyz_nll"] = values.xz_nll + values.y_given_xz_nll
    return values


def fold_scores(face):
    transport = CONDITIONALS["transported"] / face
    anchor = read_arm(transport, "xz_only")
    check_recipe(transport, face)
    original = read_arm(HERE / "fits" / face, "xz_only")
    pd.testing.assert_index_equal(anchor.index, original.index)
    all_scores = {ORIGINAL: original, BASELINE: anchor}
    for source, root in CONDITIONALS.items():
        check_recipe(root / face, face)
        other = read_arm(root / face, "triview")
        pd.testing.assert_index_equal(anchor.index, other.index)
        for preset, weight in WEIGHTS.items():
            all_scores[f"{source}_{preset}"] = mix_scores(anchor, other, weight)
    dates = pd.read_csv(transport / "day_scores.csv").date
    return all_scores, pd.Timestamp(dates.min()), pd.Timestamp(dates.max()), dates.nunique()


def paired(scores, first, last):
    index = scores[BASELINE].index
    dates = index.get_level_values("date")
    block = ((pd.to_datetime(dates) - first).days.to_numpy() // 14).astype(int)
    width = (last - first).days // 14 + 1
    selection = np.random.default_rng(63061208).integers(width, size=(5_000, width))
    den = np.bincount(block, minlength=width)[selection].sum(1)
    output = []
    for arm in (BASELINE, *PERTURBATIONS):
        for reference in (ORIGINAL, BASELINE):
            if arm == reference:
                continue
            for metric in METRICS:
                delta = (scores[arm][metric] - scores[reference][metric]).to_numpy()
                nums = np.bincount(block, delta, minlength=width)[selection].sum(1)
                lo, hi = np.quantile(nums[den > 0] / den[den > 0], [.025, .975])
                output.append(dict(model=arm, reference=reference, metric=metric, events=len(delta),
                                   delta=delta.mean(), q025=lo, q975=hi))
    return output


def marginal_reduce(field, keep):
    return field.sum(tuple(i for i in range(3) if i not in keep), dtype=float)


def build_maps(base, other, weight):
    xz = base.sum(1, keepdims=True, dtype=float)
    conditional = other / other.sum(1, keepdims=True, dtype=float)
    combined = (1 - weight) * base.astype(float) + weight * xz * conditional
    np.testing.assert_allclose(combined.sum(1, keepdims=True), xz, rtol=3e-14, atol=1e-17)
    np.testing.assert_allclose(combined.sum(), 1., rtol=0, atol=2e-6)
    return combined.astype(np.float32)


def verify_cases(face, scores, output):
    anchor_folder = CONDITIONALS["transported"] / face / "cases"
    alternative_cases = {label: {file.name: file for file in (root / face / "cases").glob("*.npz")}
                         for label, root in CONDITIONALS.items()}
    names = {file.name for file in anchor_folder.glob("*.npz")}
    if not names or any(set(cases) != names for cases in alternative_cases.values()):
        raise ValueError(f"Different archived case calendars for {face}")
    cases_folder = output / "cases"
    cases_folder.mkdir(parents=True, exist_ok=True)
    checks = []
    for file in sorted(anchor_folder.glob("*.npz")):
        with np.load(file, allow_pickle=False) as packet:
            context = {key: packet[key] for key in ("date", "edges_x", "edges_y", "edges_z",
                                                    "obs_xyz", "obs_id", "past_xyz")}
            base = packet["xz_only"]
        reference = marginal_reduce(base, (0, 2))
        output_maps = {BASELINE: base}
        stamp = file.stem
        for label, paths in alternative_cases.items():
            with np.load(paths[file.name], allow_pickle=False) as packet:
                for key, expected in context.items():
                    np.testing.assert_array_equal(packet[key], expected)
                other = packet["triview"]
            for preset, weight in WEIGHTS.items():
                name = f"{label}_{preset}"
                field = build_maps(base, other, weight)
                difference = float(np.abs(marginal_reduce(field, (0, 2)) - reference).max())
                np.testing.assert_allclose(marginal_reduce(field, (0, 2)), reference, rtol=7e-7, atol=1e-12)
                mask = scores[name].index.get_level_values("date") == stamp
                day = scores[name].loc[mask]
                np.testing.assert_array_equal(np.sort(context["obs_id"]), np.sort(day.index.get_level_values("event_id")))
                if len(day):
                    cells = day.index.to_frame(index=False)[["ix", "iy", "iz"]].to_numpy()
                    observed = -np.log(field[tuple(cells.T)].astype(float))
                    np.testing.assert_allclose(observed, day.xyz_nll, rtol=0., atol=1.5e-5)
                    delta = float(np.max(np.abs(day.xyz_nll - observed)))
                else:
                    delta = 0.
                checks.append(dict(site=face, date=stamp, model=name, verified_events=len(day),
                                   max_xz_delta=difference, max_xyz_nll_parity_error=delta))
                output_maps[name] = field
        np.savez_compressed(cases_folder / file.name, **context, **output_maps)
    return checks


def run(destination):
    destination.mkdir(parents=True, exist_ok=True)
    summary, pairs, cases = [], [], []
    for face in FACES:
        scores, first, last, days = fold_scores(face)
        output = destination / face
        output.mkdir(parents=True, exist_ok=True)
        for model, rows in scores.items():
            summary.append(dict(site=face, model=model, scored_days=days, events=len(rows), **rows.mean().to_dict()))
        pd.concat([rows.assign(model=model).reset_index() for model, rows in scores.items()],
                  ignore_index=True).to_csv(output / "event_scores.csv", index=False)
        pairs.extend(dict(site=face, **row) for row in paired(scores, first, last))
        cases.extend(verify_cases(face, scores, output))
    pd.DataFrame(summary).to_csv(destination / "summary.csv", index=False)
    pd.DataFrame(pairs).to_csv(destination / "paired_14d.csv", index=False)
    pd.DataFrame(cases).to_csv(destination / "case_audit.csv", index=False)
    protocol = {
        "scope": "Exploratory after earlier held-out result review. Four whole-face outer folds, frozen donor-trained fields.",
        "anchor": "Keep transported XZ expert's XZ marginal exactly for each daily field",
        "conditionals": {"anisotropic": "anisotropic three-view expert",
                         "transported": "transported three-view expert"},
        "weights": WEIGHTS,
        "weight_selection": "Preset for every target and date; no target-fitted weights or post-hoc selection",
        "formula": "anchor(XZ) * ((1-weight) * anchor(Y|XZ) + weight * three_view(Y|XZ))",
        "scoring": "XYZ, XZ and Z matched event NLL (plus XYZ minus XZ conditional NLL); 14-day paired calendar-block bootstrap",
        "limitation": "No full-day XY, YZ or 3D volume coverage claims for these new branches. Only sampled full maps replayed.",
    }
    (destination / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(pairs).query("metric == 'xyz_nll'").round(6).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
