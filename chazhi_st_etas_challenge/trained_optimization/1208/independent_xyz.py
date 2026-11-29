"""Replay the separately validation-selected raw-XYZ + learned three-view arm."""

import argparse
import json

import torch

import learn_spatial as learn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    work = learn.HERE
    primary = json.loads((work / "fit_lock.json").read_text(encoding="utf-8"))
    file = work / "validation_summary.csv"
    lookup = {candidate[3]: candidate for candidate in primary["candidates"] if candidate[0] == learn.RAW_ARM and candidate[1] != "base"}
    ranked = [row for row in learn.old.read_rows(file) if row["method"] in lookup]
    candidate = lookup[min(ranked, key=lambda x: float(x["mass_nll"]))["method"]]
    state = {"candidate": candidate, "validation_summary_sha256": learn.old.sha(file),
             "training_fit_lock_sha256": learn.old.sha(work / "fit_lock.json")}
    lock = work / "independent_xyz_lock.json"
    if args.lock_only:
        learn.write_json(lock, state)
        print(f"Validation-only raw-XYZ winner: {candidate[3]}", flush=True)
        return
    if state != json.loads(lock.read_text(encoding="utf-8")):
        raise ValueError("Independent-arm validation lock has changed")
    study = learn.Study()
    name = candidate[1]
    path = work / f"residual_ridge{name}.pt"
    if learn.old.sha(path) != primary["models_sha256"][name]:
        raise ValueError("Frozen trained residual weights changed")
    model = learn.ThreeViewResidual().to(study.device)
    model.load_state_dict(torch.load(path, map_location=study.device, weights_only=True))
    scores = study.infer("evaluation", {name: model.eval()}, [tuple(candidate)])
    primary_scores = [{**row, "mass_nll": float(row["mass_nll"]), "hit_1": int(row["hit_1"]), "hit_2p5": int(row["hit_2p5"])}
                      for row in learn.old.read_rows(work / "evaluation_forecasts.csv")]
    learn.old.save_csv(work / "independent_xyz_summary.csv", learn.old.summarize(scores))
    learn.old.save_csv(work / "independent_xyz_forecasts.csv", scores)
    outputs = []
    for reference in (learn.RAW_ARM, learn.ROUTE_ARM):
        outputs.extend(learn.paired(scores + primary_scores, candidate[3], reference))
    learn.old.save_csv(work / "independent_xyz_pairs.csv", outputs)


if __name__ == "__main__":
    main()
