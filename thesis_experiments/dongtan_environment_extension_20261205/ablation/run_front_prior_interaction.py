"""Test whether a frozen planar donor prior offsets missing dynamic front input."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

import run_ablation as ablation


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "dongtan_multilevel_coupling_20261205/donor/results/prior_6306.npz"
OUT = HERE / "front_prior_interaction"
ABLATION_OUTPUT = HERE / "results"
ALPHAS = (0., .125, .25, .5, 1.)
MODELS = ("full", "no_front")


def correction(probability, log_ratio, alpha):
    corrected = probability * torch.exp(alpha * log_ratio)[None]
    return corrected / corrected.sum()


def array_of_events(events, device):
    return tuple(torch.as_tensor([event[2][axis] for event in events], device=device) for axis in range(3))


def select_alpha(models, cases, context, ids, values, volume, ratio, device):
    totals = np.zeros(len(ALPHAS))
    count = 0
    for (split, day), events in cases.items():
        if split != "validation":
            continue
        p = ablation.encoder.predict_mass(models, context, ids[day], values, device).double()
        where = array_of_events(events, device)
        for i, alpha in enumerate(ALPHAS):
            cells = correction(p, ratio, alpha)[where] / volume[where]
            totals[i] -= float(cells.clamp_min(1e-300).log().sum())
        count += len(events)
    assert count == 36
    winner = int(totals.argmin())
    return ALPHAS[winner], {str(alpha): float(total / count) for alpha, total in zip(ALPHAS, totals, strict=True)}


def report(rows):
    by_group = defaultdict(dict)
    for row in rows:
        by_group[row["split"], row["model"], row["prior"]][row["event_id"]] = row
    summaries = []
    for split, n in (("evaluation", 139), ("extension", 10)):
        for model in MODELS:
            for prior in ("none", "D"):
                group = list(by_group[split, model, prior].values())
                assert len(group) == n
                summaries.append({"split": split, "base_model": model, "prior": prior, "alpha": group[0]["alpha"],
                                  "events": n, "density_nll": np.mean([row["nll"] for row in group]),
                                  "hits_1pct": sum(row["hit_1pct"] for row in group),
                                  "hits_5pct": sum(row["hit_5pct"] for row in group)})
    interaction = []
    for split in ("evaluation", "extension"):
        series = [by_group[split, model, prior] for model in MODELS for prior in ("none", "D")]
        assert all(group.keys() == series[0].keys() for group in series)
        month = defaultdict(list)
        for event_id in series[0]:
            full, full_plus, removed, removed_plus = (group[event_id] for group in series)
            assert len({row["date"] for row in (full, full_plus, removed, removed_plus)}) == 1
            month[full["date"][:7]].append((removed_plus["nll"] - removed["nll"]) - (full_plus["nll"] - full["nll"]))
        sizes = np.array([len(month[key]) for key in sorted(month)])
        sums = np.array([sum(month[key]) for key in sorted(month)])
        sample = np.random.default_rng(20261205).integers(len(sizes), size=(3000, len(sizes)))
        lower, upper = np.quantile(sums[sample].sum(1) / sizes[sample].sum(1), (.025, .975))
        interaction.append({"split": split, "events": int(sizes.sum()), "months": len(sizes),
                            f"delta_correction_{MODELS[1]}_minus_full": sums.sum() / sizes.sum(), "q025": lower, "q975": upper})
    ablation.strict.atomic_csv(OUT / "scores.csv", rows)
    ablation.strict.atomic_csv(OUT / "summary.csv", summaries)
    ablation.strict.atomic_csv(OUT / "interaction_month_blocks.csv", interaction)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    strict = ablation.strict
    digest = strict.sha(ABLATION_OUTPUT / "protocol.json")
    context, _ = ablation.encoder.make_context()
    cases = ablation.cases_with_extension(context)
    grid = context["geo"]
    volume = torch.from_numpy(np.diff(grid.z_edges)[:, None, None] * np.diff(grid.y_edges)[None, :, None]
                              * np.diff(grid.x_edges)[None, None, :]).to(device)
    values = strict.static(context, device)
    ids = {str(day): i for i, day in enumerate(context["xy"].days)}
    with np.load(PRIOR, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["x_edges"], grid.x_edges)
        np.testing.assert_array_equal(archive["y_edges"], grid.y_edges)
        ratio = torch.from_numpy(np.log(archive["direct_d"]) - np.log(archive["geometry"])).to(device)
    models = {model: ablation.load_models(ABLATION_OUTPUT, model, device, digest) for model in MODELS}
    choices = {name: select_alpha(items, cases, context, ids, values, volume, ratio, device)
               for name, items in models.items()}
    removed_field = "dynamic front" if MODELS[1] == "no_front" else "production features"
    lock = {"choices": choices, "alphas": ALPHAS, "prior_sha256": strict.sha(PRIOR), "ablation_protocol_sha256": digest,
            "interpretation": (f"Observed C+D events. Compare D donor correction between full and without {removed_field}. "
                               f"More negative interaction means larger gain when {removed_field} is missing. Validation target: 36 events.")}
    path = OUT / "locked_weights.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf-8")) == json.loads(json.dumps(lock))
    else:
        strict.atomic_json(path, lock)
    rows = []
    for name, items in models.items():
        for (split, day), events in cases.items():
            if split == "validation":
                continue
            p = ablation.encoder.predict_mass(items, context, ids[day], values, device).double()
            for prior, alpha in (("none", 0.), ("D", choices[name][0])):
                for (key, band, _, _), prediction in zip(events, strict.score(correction(p, ratio, alpha), events, volume), strict=True):
                    nll, h1, h5 = prediction
                    rows.append({"split": split, "date": day, "event_id": key[1], "band": band,
                                 "model": name, "prior": prior, "alpha": alpha, "nll": float(nll),
                                 "hit_1pct": int(h1), "hit_5pct": int(h5)})
        print(f"Scored {name} with validation alpha {choices[name][0]}", flush=True)
    report(rows)


if __name__ == "__main__":
    main()
