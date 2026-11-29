"""Conservative, validation-selected blend of a J-kernel field and frozen count share."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import pandas as pd

from direct_energy_data import WORKSPACE, load_site
from optimize_energy_spatial_independent import EnergyKernels, OUTPUT, score_mixture, score_rows
from train_direct_energy import records
from train_energy_spatial_head import factory


ARCHIVE = WORKSPACE / "chazhi_st_etas_challenge"
STRENGTHS = (0., .05, .10, .20, .35)
ROOT = Path(__file__).resolve().parent


def frozen_validation(site, days, events):
    if site == "6306":
        path = ARCHIVE / "trained_optimization/6306/extended/validation_events.csv"
        counts = pd.read_csv(path).query("epoch == 20 and strength == 1.0")
    else:
        path = ARCHIVE / "1208_optimization/protected/validation_forecasts.csv"
        counts = pd.read_csv(path).query("method == 'protected_calibration' and cohort == 'common'")
    counts = counts[["date", "event_id", "mass_nll", "ix", "iy", "iz"]]
    attached = events.merge(counts, on=["date", "event_id"], how="left", validate="one_to_one")
    targets = np.concatenate([day.targets_zyx for day in days])
    np.testing.assert_array_equal(attached[["iz", "iy", "ix"]].to_numpy(), targets)
    assert len(counts) == len(events) and attached.mass_nll.notna().all()
    return np.exp(-attached.mass_nll.to_numpy())


def mixture_from_protocol(directory, kernels):
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    values = protocol["parameters"][protocol["selected_model"]]
    return np.array([values[component.name] for component in kernels.configs])


def select(site, kernels, directory):
    days, events, probability = score_rows(site, kernels, "validation")
    frozen = frozen_validation(site.name, days, events)
    kernels_mix = mixture_from_protocol(directory, kernels)
    combined = np.column_stack([frozen, probability @ kernels_mix])
    trial = pd.DataFrame([{"alpha": value, **score_mixture(events, combined, np.array([1 - value, value]))}
                          for value in STRENGTHS])
    base = trial.iloc[0]
    allowed = trial[(trial.energy_nll < base.energy_nll) & (trial.equal_day_nll < base.equal_day_nll)
                    & (trial.energy_nll_without_peak < base.energy_nll_without_peak)]
    winner = float(allowed.loc[allowed.rank_nll.idxmin(), "alpha"]) if len(allowed) else 0.
    return kernels_mix, trial, winner


def evaluate(site, kernels, mixture, alpha, directory):
    archived = pd.read_csv(ROOT / "direct_energy_experiment" / site.name / "spatial_events.csv",
                           dtype={"event_id": str}, float_precision="round_trip")
    archived = archived[archived.model.eq("frozen_count_share")]
    archived = archived.set_index(["date", "event_id"], verify_integrity=True)
    if not alpha:
        return archived.reset_index().assign(model="count_energy_blend")
    frozen = factory(site.name)
    reports = []
    positive = [site.day(date) for date in site.splits["evaluation"]]
    positive = [day for day in positive if day.n_cd]
    for j, day in enumerate(positive, 1):
        issued = frozen.prepare(day.date)
        count = issued.fields().probability
        key = list(zip([day.date] * day.n_cd, day.event_ids, strict=True))
        anchor = archived.loc[key]
        np.testing.assert_array_equal(anchor.observed_j.to_numpy(), day.energy_j)
        cells = tuple(day.targets_zyx.T)
        np.testing.assert_allclose(-np.log(count[cells]), anchor.nll_mass, atol=3e-5, rtol=0)
        estimate = kernels.field(day, mixture)
        mixed = (1 - alpha) * count + alpha * estimate
        report = records("count_energy_blend", site, day, mixed, kernels.volumes)
        reports.append(report)
        if j % 15 == 0 or j == len(positive):
            print(f"{site.name} checked {j}/{len(positive)} holdout locations", flush=True)
    return pd.concat(reports, ignore_index=True)


def main(name):
    site = load_site(name)
    candidates = []
    directory = OUTPUT / "blend" / name
    directory.mkdir(exist_ok=True, parents=True)
    for source in ("independent", "mining_aligned"):
        kernels = EnergyKernels(site, mining_aligned=source == "mining_aligned")
        params, validation, alpha = select(site, kernels, OUTPUT / source / name)
        validation.insert(0, "source", source)
        score = float(validation.loc[validation.alpha.eq(alpha), "rank_nll"].item())
        candidates.append((score, source, kernels, params, validation, alpha))
    _, source, kernels, params, _, alpha = min(candidates, key=lambda entry: (entry[0], entry[-1]))
    pd.concat([entry[4] for entry in candidates]).to_csv(directory / "validation.csv", index=False)
    (directory / "protocol.json").write_text(
        json.dumps({"site": name, "selected_source": source, "selected_alpha": alpha,
                    "selection": "three positive validation NLL diagnostics; choose minimum frozen .40/.35/.25 composite",
                    "strengths": STRENGTHS}, indent=2),
        encoding="utf-8",
    )
    print(f"{name} from validation: {source}, J-field weight {alpha:g}", flush=True)
    events = evaluate(site, kernels, params, alpha, directory)
    events.to_csv(directory / "events.csv", index=False)
    print(f"{name}: NLL {np.average(events.nll_mass, weights=events.observed_j):.5f}; "
          f"1% capture {np.average(events['hit_0.01'], weights=events.observed_j):.3%}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("site", choices=("6306", "1208"))
    main(parser.parse_args().site)

