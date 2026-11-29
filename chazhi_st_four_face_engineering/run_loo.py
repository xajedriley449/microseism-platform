"""Four entire-face holdouts comparing Gaussian and fully neural engineering-only fields."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from faces import HERE, load_all
from evaluate import Evaluator
from field_net import FieldNet, SiteGrid, features, fit_priors, standardization
from model import EngineeringCount


ARMS = ("gaussian_nn", "direct_nn")
CASES = {"6306": "2023-06-09", "1208": "2023-04-01", "7303": "2023-10-01", "7304": "2025-04-15"}
SEED = 63077304


def days_split(site):
    days = np.flatnonzero(site.eligible)
    if len(days) < 12:
        raise ValueError(f"Too few source monitoring dates in {site.name}")
    valid = min(len(days) // 4, max(5, len(days) // 5))
    inner, val = np.zeros(len(site.dates), dtype=bool), np.zeros(len(site.dates), dtype=bool)
    inner[days[:-valid]], val[days[-valid:]] = True, True
    return inner, val


def grid_bundle(items, threshold, device):
    moment = standardization(items)
    priors = fit_priors(items, threshold)
    return {site.name: SiteGrid(site, priors, *moment, threshold, device) for site, _ in items}, priors, moment


def batches(grids, sets, rng=None):
    agenda = []
    for key, mask in sets.items():
        days = np.flatnonzero(mask)
        if rng is not None:
            days = rng.permutation(days)
        agenda.extend((grids[key], days[left:left+32]) for left in range(0, len(days), 32))
    if rng is not None:
        return [agenda[index] for index in rng.permutation(len(agenda))]
    return agenda


def validation(model, grids, val):
    model.eval()
    values = {name: [0.,0] for name in val}
    with torch.inference_mode():
        for grid, dates in batches(grids, val):
            loss = float(grid.train_loss(model, dates))
            values[grid.site.name][0] += loss * len(dates)
            values[grid.site.name][1] += len(dates)
    return float(np.mean([value / n for value, n in values.values()]))


def fit(arm, grids, train, device, *, val=None, epochs=30, init_rate=1.0):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = FieldNet(arm).to(device)
    model.count.bias.data.fill_(float(np.log(np.expm1(init_rate)) if init_rate < 18 else init_rate))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
    selected = 0
    best = validation(model,grids,val) if val is not None else None
    frozen = deepcopy(model.state_dict()) if val is not None else None
    trace = [] if best is None else [best]
    for epoch in range(1, epochs+1):
        model.train()
        for grid, days in batches(grids, train, rng):
            optimizer.zero_grad(set_to_none=True)
            loss = grid.train_loss(model, days)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Invalid {arm} loss on source face {grid.site.name}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 6.)
            optimizer.step()
        if val is not None:
            score = validation(model,grids,val)
            trace.append(score)
            if score < best - 1e-4:
                selected, best, frozen = epoch, score, deepcopy(model.state_dict())
            if epoch - selected >= 6:
                break
    if frozen is not None:
        model.load_state_dict(frozen)
    return model.eval(), (selected if val is not None else epochs), trace


def source_count(items, threshold):
    labels = []
    for site, days in items:
        event_days = site.event_day[site.event_energy >= threshold]
        labels.append(np.bincount(event_days, minlength=len(site.dates))[days])
    values = np.concatenate([features(site)[days] for site, days in items])
    flat = np.concatenate(labels)
    return EngineeringCount.fit(values,flat), float(max(flat.mean(),0.001))


def run_fold(target, sources, threshold, output, metrics, device, epochs):
    splits = {site.name: days_split(site) for site in sources}
    rest, val = {key: pair[0] for key,pair in splits.items()}, {key: pair[1] for key,pair in splits.items()}
    internal = [(site, rest[site.name]) for site in sources]
    stage, _, _ = grid_bundle(internal, threshold, device)
    _, first_rate = source_count(internal, threshold)
    selection, curves = {}, {}
    for arm in ARMS:
        _, selection[arm], curves[arm] = fit(arm, stage, rest, device, val=val, epochs=epochs, init_rate=first_rate)
    del stage
    full = [(site,site.eligible) for site in sources]
    grids, priors, moment = grid_bundle(full, threshold, device)
    count_fit, rate = source_count(full, threshold)
    full_mask = {site.name: mask for site,mask in full}
    nets = {arm: fit(arm, grids, full_mask, device, epochs=selection[arm], init_rate=rate)[0] for arm in ARMS}
    del grids
    fold = output / target.name
    fold.mkdir(parents=True, exist_ok=True)
    source_counts = {site.name: {"verified_or_catalog_eligible_days": int(mask.sum()),
        "positive_records": int((mask[site.event_day] & (site.event_energy >= threshold)).sum()),
        "source_archive_first_used": str(site.dates[mask][0]), "source_archive_last_used": str(site.dates[mask][-1]),
        "source_internal_validation_start": str(site.dates[val[site.name]][0])} for site,mask in full}
    model_packet = {"target_excluded": target.name, "source_faces": source_counts, "threshold_j": threshold,
        "static_gaussian": asdict(priors[0]) if priors[0] is not None else None,
        "moving_gaussian": asdict(priors[1]) if priors[1] is not None else None,
        "feature_location": moment[0].tolist(), "feature_scale": moment[1].tolist(), "poisson": asdict(count_fit),
        "selected_epochs": selection, "validation_loss_curves": curves,
        "input_clock": "Only engineering frame and reported D-2 progress (or absent flags); source catalogue events are labels",
        "split_scope": "Whole-face transfer reading the other three face archives; calendar windows can overlap or follow the target"}
    (fold / "frozen_source.json").write_text(json.dumps(model_packet, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    for name,model in nets.items():
        torch.save(model.state_dict(),fold / f"{name}.pt")
    test = SiteGrid(target, priors, *moment, threshold, device)
    statistical_rate = count_fit.forecast(features(target))
    for day in np.flatnonzero(target.eligible):
        prediction = {"gaussian": (test.predict(day)[0], float(statistical_rate[day]))}
        for arm, net in nets.items():
            prediction[arm] = test.predict(day, net)
        prediction["uniform"] = (test.uniform if test.spatial else None, rate)
        for arm, (mass, mu) in prediction.items():
            metrics.score(target, day, arm, mass, mu)
        if test.spatial and target.dates[day] == CASES[target.name]:
            selected = (target.event_day == day) & (target.event_energy >= threshold)
            x,y = target.edges
            _,_,low,high = target.panel_bounds
            maps = {}
            for arm, (mass, mu) in prediction.items():
                maps[f"{arm}_xy"] = mass
                maps[f"{arm}_expected_count"] = np.asarray(mu)
                maps[f"{arm}_prob_any_xy"] = -np.expm1(-mu*mass)
            np.savez_compressed(fold / "example.npz", date=target.dates[day], x_edges=x,y_edges=y,
                face_x=target.face_x[day],face_y_bounds=[low,high], observed_xy=target.event_xy[selected],
                **maps)
    print(f"E≥{threshold} | held out {target.name} | {int(target.eligible.sum())} days | validation epochs {selection} | map {test.spatial}",flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE/"results")
    parser.add_argument("--thresholds", nargs="+", type=int, default=(10_000, 5_000))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--counts-only",action="store_true")
    args=parser.parse_args()
    if min(args.thresholds) <= 0 or args.epochs < 1:
        parser.error("Thresholds and epoch count must be positive")
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sites = load_all()
    if args.counts_only:
        sites = {name: SimpleNamespace(**{**vars(site), "panel_bounds": None}) for name,site in sites.items()}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"data_scope.json").write_text(json.dumps({name: site.provenance for name,site in sites.items()},
                                                         ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    for threshold in args.thresholds:
        out = args.output / ("cd" if threshold == 10000 else f"e{threshold}")
        metrics = Evaluator(out, threshold=threshold)
        for name,target in sites.items():
            run_fold(target,[site for key,site in sites.items() if key!=name],threshold,out,metrics,device,args.epochs)
        metrics.finish(reference="gaussian")


if __name__ == "__main__":
    main()
