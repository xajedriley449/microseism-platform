"""Fit the locked four-face no-order experiment, including separate prelaunch time guards."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from cold_start_plan import make_target_spec
from engineering_scenarios import scenario_table
from fixed_protocol import threshold_for
from pooled_spatial_data import (COLD, OUTPUT, PREVIOUS, SEEDS, PooledGrid, check_permutations,
                                 read_json, statistical_fit, write_json)
from pooled_spatial_net import (BATCH, EPOCHS, MASK_PROBS, SOURCE_DAYS_PER_EPOCH, TRAIN_MASKS,
                                FaceData, fit_seed, split_sources)
from run_cold_start import masks_for
from run_engineering_additive import FEATURES, load_all
from run_history_order import forward_plans
from temporal_design import whole_face_plans


def digest(mask):
    return sha256(np.ascontiguousarray(mask).tobytes()).hexdigest()


def fold_list(sites):
    for mode, plans in (("whole_face", whole_face_plans(sites)), ("rolling_forward", forward_plans(sites))):
        for name, plan in plans.items():
            yield mode, name, plan
    for name, site in sites.items():
        spec = make_target_spec(site)
        allowed = {n:m for n,m in masks_for(sites, spec, "strict_forward").items() if m.any()}
        if allowed:
            yield "prelaunch_forward", name, SimpleNamespace(target=name, donors=tuple(allowed), train_masks=allowed,
                                                              training_exclusive_cutoff=spec.strict_before)


def setup():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["train", "stats","scale_loss"])
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    setup()
    sites = load_all()
    grids = {n:PooledGrid(s) for n,s in sites.items()}
    if args.part == "scale_loss":
        write_json(OUTPUT/"scale_loss"/"protocol.json",{
            "reason":"After primary results, three of four pooled CNNs had higher conditional 150 m spatial residual than the simple pooled model. This is an exploratory sensitivity on these reused targets.",
            "change":"One fixed alteration of training spatial loss: 80% native, 10% conditional binned log score at 50m, 10% at 150m. Unchanged Poisson count term, model, seeds, masks, training budget, source-only checkpoint criterion on the original native validation metric.",
            "primary":"Compare to the original CNN at the same information set, dates and scenario. No target-based sweep or re-selection.",
        })
        data = {name:FaceData(grid,args.device) for name,grid in grids.items()}
        for scene in data.values():
            scene.enable_scale_loss()
    elif args.part == "train":
        write_json(OUTPUT / "protocol.json", {
            "target": "Daily above-threshold event location p and absolute expected count mu",
            "threshold_j": {n:threshold_for(n) for n in sites},
            "engineering": list(FEATURES), "training_workfaces": "All three other faces for each whole-face fold",
            "history": "Real D-8 through D-2, two energy bands, means per available band-day, missing mask separate. One pooled window without date identifiers.",
            "spatial_history": "Two pooled 65 m kernel channels, shared by CNN and statistical comparators; the pure CNN predicts on engineering channels alone.",
            "blind": "Previously frozen catalogue-free engineering packet, fixed independent grid, four physical scenario rates mixed at weights 1/2,1/6,1/6,1/6.",
            "scores": "Primary per-event spatial NLL, then fixed 1/5/10% area, 80% area, count NLL, Brier, calibration and multiscale residuals. Four distinct targets are development evidence.",
            "cases": "Rolling maps at 15/50/85% of H7-full & front-available dates; cold maps at 15/50/85% of evaluable dates. Choose by calendar only.",
            "neural": "Direct three-scale 2D CNN spatial and engineering count heads. Frozen base and additive optional CNN update. Three equal-weight seeds: arithmetic mean of normalized location fields and mean count defines one forecast for each scenario.",
            "seed": list(SEEDS), "max_epochs": EPOCHS, "batch": BATCH, "source_dates_per_epoch_cap": SOURCE_DAYS_PER_EPOCH,
            "selection": "Equal weight per source face in validation. Last 20% of donor issue dates; exclude eight calendar days immediately before validation from training. Refit selected epochs on all admitted donor dates. Frozen development base for update selection, final base for update refit.",
            "outage_training": dict(zip(TRAIN_MASKS, MASK_PROBS)), "outage_test": "Simulate none, last one, last three, earlier four, all seven on the same originally complete target dates.",
            "frozen_hyperparameters": "Prespecified for all folds; comparison and checkpoint choice never use target scores.",
            "resolution": "20 m nominal CNN nodes, bilinear interpolation of positive intensity, integrated/scored on native 5 m cells; 2.5% spatial uniform floor for the direct CNN.",
            "count_model": "Direct log-Poisson CNN count from engineering summaries. Per-scenario mixture occurrence probabilities are mixed componentwise.",
        })
        data = {name:FaceData(grid, args.device) for name,grid in grids.items()}
    else:
        tables = {name:scenario_table(site) for name,site in sites.items()}
    for scope, name, plan in fold_list(sites):
        if args.targets and name not in args.targets:
            continue
        if name in plan.train_masks:
            raise ValueError("The target entered the donor split")
        source_days = {n:{"days":int(m.sum()), "first":str(grids[n].dates[m][0]), "last":str(grids[n].dates[m][-1]),
                          "sha256_mask":digest(m)} for n,m in plan.train_masks.items()}
        key = sha256(repr(sorted((n,x["sha256_mask"]) for n,x in source_days.items())).encode()).hexdigest()[:12]
        root = OUTPUT/"scale_loss" if args.part=="scale_loss" else OUTPUT
        folder = root / "fits" / f"{name}_{key}"
        folder.mkdir(parents=True, exist_ok=True)
        if args.part == "stats":
            if scope == "prelaunch_forward":
                continue
            prev = PREVIOUS / ("whole_face" if scope == "whole_face" else "strict_forward") / name
            archived = read_json(prev / "fit.json")
            if set(archived["source_dates"]) != set(plan.donors):
                raise ValueError("Stored statistical baseline has different donors")
            for n, meta in archived["source_dates"].items():
                if not all(meta[k] == source_days[n][k] for k in ("days","first","last")):
                    raise ValueError("Stored statistical baseline has different donor dates")
            stat_file = folder / "statistics.json"
            if not stat_file.exists():
                stats = statistical_fit(grids, tables, plan, archived)
                write_json(stat_file, {**stats, "sources":source_days, "baseline_file":str(prev/"fit.json")})
            print(f"statistics {scope} {name} done", flush=True)
            continue
        early, valid, full = split_sources(data, plan.train_masks)
        if plan.training_exclusive_cutoff:
            for n in full:
                assert source_days[n]["last"] < plan.training_exclusive_cutoff
        audit = {"site":name, "scope":scope, "exclusive_cutoff":plan.training_exclusive_cutoff, "sources":source_days,
                 "weights":str(folder.relative_to(OUTPUT)), "seed_files":[f"seed_{s}.pt" for s in SEEDS],
                 "source_validation":{n:{"train_last":str(grids[n].dates[early[n][-1]]), "val_first":str(grids[n].dates[valid[n][0]]),
                                          "val_days":len(valid[n])} for n in full}}
        if scope != "prelaunch_forward":
            days = np.flatnonzero(grids[name].site.eligible)[::53]
            audit["permutation_checks"] = check_permutations(grids[name], days)
        write_json(root / "folds" / scope / f"{name}.json", audit)
        for seed in SEEDS:
            file = folder/f"seed_{seed}.pt"
            if file.exists():
                continue
            print(f"training {scope} {name} seed {seed}", flush=True)
            result = fit_seed(data, plan.train_masks, seed, need_history=(scope!="prelaunch_forward"))
            result.update({"sources":source_days, "held_out":name})
            tmp = file.with_suffix(".partial")
            torch.save(result, tmp)
            tmp.replace(file)
            print(f"saved {name} seed {seed}, epochs {result['base_epochs']}/{result.get('update_epochs',0)}", flush=True)
    print(f"{args.part} complete", flush=True)


if __name__ == "__main__":
    main()
