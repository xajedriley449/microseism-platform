"""Read-only integration of the D-2 three-view model with a catalogue spatial prior."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BENCHMARK = PROJECT.parent / "chazhi_st_release_benchmark"
sys.path[:0] = [str(PROJECT / "fusion_check"), str(BENCHMARK)]
from space_replay import BUDGETS, Grid, KEYS, XYZ, frozen_run
from summarize_space import paired_interval
import release_t_6306 as neural


WEIGHTS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
PRIORS = {"fixed": 0.0, "local": 1.0}
NEURAL = BENCHMARK / "t_6306/event_scores.csv"


def read_targets(split):
    prior = pd.read_csv(PROJECT / "fusion_check/6306" / f"{split}_events.csv", dtype={"event_id": str})
    reference = pd.read_csv(NEURAL, dtype={"seed": str, "event_id": str})
    reference = reference.loc[reference.seed.eq("mean_p") & reference.method.eq(neural.MODEL_METHOD) & reference.split.eq(split)]
    expected = prior.loc[prior.local_weight.eq(1)].copy()[KEYS]
    keep = [*KEYS, "mass", "density_nll", "mass_nll", "budget", "hit"]
    each = {}
    for label, fraction in BUDGETS:
        joined = expected.merge(reference.loc[reference.budget.eq(fraction), keep], on=KEYS, validate="one_to_one")
        if len(joined) != len(expected):
            raise ValueError(f"Unequal target support for {split}, budget {fraction}")
        each[label] = joined[[*KEYS, "mass", "density_nll", "mass_nll", "hit"]].rename(columns={"hit": f"hit_{label}"})
    full = each["1"].merge(each["2p5"][[*KEYS, "hit_2p5"]], on=KEYS, validate="one_to_one")
    full = full.rename(columns={"mass": "main_mass"})
    full["log_volume"] = full.density_nll - full.mass_nll
    full = full.rename(columns={"hit_1": "main_hit_1", "hit_2p5": "main_hit_2p5"})
    for arm, w in PRIORS.items():
        rows = prior.loc[prior.local_weight.eq(w), [*KEYS, "mass_nll", "hit_1", "hit_2p5"]].copy()
        rows[f"{arm}_mass"] = np.exp(-rows.pop("mass_nll"))
        rows = rows.rename(columns={f"hit_{label}": f"{arm}_hit_{label}" for label, _ in BUDGETS})
        full = full.merge(rows, on=KEYS, validate="one_to_one")
    if len(full) != len(expected):
        raise ValueError(f"Unmatched prior keys in {split}")
    return full


def select():
    validation = read_targets("validation")
    records = []
    for prior in PRIORS:
        for w in WEIGHTS:
            mass = w * validation.main_mass + (1 - w) * validation[f"{prior}_mass"]
            records.append({"prior": prior, "neural_weight": w, "events": len(mass),
                            "density_nll": (validation.log_volume - np.log(mass)).mean()})
    ranks = pd.DataFrame(records)
    selected = ranks.sort_values(["density_nll", "neural_weight", "prior"]).groupby("prior").first()
    ranks.to_csv(HERE / "validation_weights.csv", index=False)
    return selected.neural_weight.to_dict()


def load_frozen_models(device):
    folder = BENCHMARK / "t_6306"
    digest = neural.sha(folder / "protocol.json")
    models = []
    for seed in neural.SEEDS:
        path = folder / "training/checkpoints" / f"T_seed{seed}_best.pt"
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if saved["seed"] != seed or saved["protocol_hash"] != digest:
            raise ValueError(f"Checkpoint differs from the completed D-2 refit: {path}")
        model = neural.train.build_model("T", seed, device)
        model.load_state_dict(saved["model"])
        models.append(model.eval())
    return models


def replay(selected):
    targets = read_targets("evaluation")
    site, frozen, _ = frozen_run.get_site("6306")
    strict_days, _ = frozen_run.cohort(site, "evaluation")
    days = {d.isoformat(): i for i, d in enumerate(site.dates)}
    grid = Grid.from_site(site)
    targets["in_strict"] = targets.date.isin(strict_days).astype(int)
    widths = frozen_run.bandwidths(frozen)
    lock = json.loads((frozen_run.RESULTS / "selection.json").read_text(encoding="utf-8"))
    if lock["files"] != frozen_run.source_fingerprints():
        raise ValueError("Frozen spatial prior inputs changed")
    alpha = lock["selected"]["6306"]["local"]
    device = torch.device("cuda:0")
    models = load_frozen_models(device)
    context = neural.train.context()
    geometry = context["geo"]
    for original, current in zip((geometry.x_edges, geometry.y_edges, geometry.z_edges), site.edges, strict=True):
        np.testing.assert_allclose(original, current, rtol=0, atol=1e-9)
    modes = {"fixed_prior": ("fixed", 0), "local_prior": ("local", 0), "main": ("local", 1),
             "local_10pct_main": ("local", 0.10),
             **{f"{prior}_selected": (prior, value) for prior, value in selected.items()}}
    all_rows = []
    for progress, (date, group) in enumerate(targets.groupby("date"), 1):
        day = days[date]
        batch, static = neural.prediction_inputs(context, "T", day, device)
        ensemble = np.zeros(grid.shape, dtype=np.float64)
        for model in models:
            field = neural.replay.predict(model, batch, static).astype(np.float64)
            ensemble += field / field.sum() / len(models)
        main = (ensemble / ensemble.sum()).transpose(2, 1, 0)
        arms, xyz, history_weights = frozen_run.history(frozen, day)
        fixed = arms["raw_dynamic"]
        factors = frozen_run.scales_from_history(xyz, history_weights, widths, alpha)
        local = frozen_run.rescale_frozen(fixed, site, widths, factors)
        fields = {"fixed": fixed.density_field(), "local": local.density_field()}
        cells = group[XYZ].to_numpy(int)
        target = np.ravel_multi_index(cells[:, ::-1].T, grid.shape)
        np.testing.assert_allclose(main[tuple(cells.T)], group.main_mass, rtol=1e-5, atol=1e-13)
        rankings = {}
        for name, (prior, w) in modes.items():
            key = (prior if w < 1 else None, w)
            mixed = w * group.main_mass + (1 - w) * group[f"{prior}_mass"]
            rows = group[[*KEYS, "in_strict"]].assign(
                arm=name, prior=prior, neural_weight=w, density_nll=group.log_volume - np.log(mixed))
            if key not in rankings:
                field = main if w == 1 else fields[prior] if w == 0 else w * main + (1 - w) * fields[prior]
                np.testing.assert_allclose(field[tuple(cells.T)], mixed, rtol=2e-5, atol=1e-13)
                rankings[key] = grid.density_rank(field)
            for label, fraction in BUDGETS:
                region, volume = grid.region(rankings[key], fraction)
                rows[f"hit_{label}"] = np.isin(target, region).astype(int)
                rows[f"realized_{label}"] = volume
                archived = "main" if w == 1 else prior if w == 0 else None
                if archived:
                    np.testing.assert_array_equal(rows[f"hit_{label}"], group[f"{archived}_hit_{label}"])
            all_rows.append(rows)
        if progress % 10 == 0:
            print(f"6306 {progress}/{targets.date.nunique()} positive days completed", flush=True)
    return pd.concat(all_rows, ignore_index=True)


def report(results):
    summaries, pair_rows = [], []
    for name, events in (("strict", results.loc[results.in_strict.eq(1)]), ("report_assisted", results)):
        aggregate = events.groupby("arm", as_index=False).agg(events=("event_id", "size"), neural_weight=("neural_weight", "first"),
                    density_nll=("density_nll", "mean"), hit_1=("hit_1", "sum"), hit_2p5=("hit_2p5", "sum"))
        summaries.append(aggregate.assign(cohort=name))
        for arm, candidate in events.groupby("arm"):
            for baseline in ("main", "local_prior"):
                original = events.loc[events.arm.eq(baseline)]
                pairs = candidate.merge(original, on=KEYS, suffixes=("_new", "_old"), validate="one_to_one").set_index("date")
                for metric in ("density_nll", "hit_1", "hit_2p5"):
                    delta = pairs[f"{metric}_new"] - pairs[f"{metric}_old"]
                    stats = {} if metric == "density_nll" else {"gained": int(delta.gt(0).sum()), "lost": int(delta.lt(0).sum())}
                    for block in ("month", "14d"):
                        pair_rows.append({"cohort": name, "candidate": arm, "reference": baseline, "metric": metric,
                                          **stats, **paired_interval(delta, block)})
    summaries = pd.concat(summaries, ignore_index=True)
    summaries.to_csv(HERE / "summary.csv", index=False)
    with np.errstate(invalid="ignore"):
        pd.DataFrame(pair_rows).to_csv(HERE / "paired.csv", index=False)
    print(summaries.to_string(index=False))


def main():
    torch.set_num_threads(1)
    selected = select()
    (HERE / "selection.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    print(f"6306 locked main weights from 33 events: {selected}", flush=True)
    results = replay(selected)
    results.to_csv(HERE / "events.csv", index=False)
    report(results)


if __name__ == "__main__":
    main()
