"""Test a small U-Net against a per-cell MLP and ridge on identical held-out Dongtan faces."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from run_rolling_transfer import (MINING_ORDER, THRESHOLDS, WEIGHTS, Replay, _top_hits, _write,
                                  eligible_events, event_cells, feature_only, predict_engineering_log_mass)


SEEDS = (42, 43, 44)
MODELS = ("ridge", "pixel_mlp", "compact_unet")
FAMILIES = ("static", "lagged_front")


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv2d(7, 4, 3, padding=1, padding_mode="replicate")
        self.low = nn.Conv2d(4, 8, 3, padding=1, padding_mode="replicate")
        self.decode = nn.Conv2d(12, 4, 3, padding=1, padding_mode="replicate")
        self.out = nn.Conv2d(4, 1, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, image):
        skip = F.silu(self.encoder(image))
        down = F.silu(self.low(F.avg_pool2d(skip, 2, ceil_mode=True)))
        up = F.interpolate(down, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.out(F.silu(self.decode(torch.cat([skip, up], dim=1))))


def get_mlp():
    model = nn.Sequential(nn.Conv2d(7, 26, 1), nn.SiLU(), nn.Conv2d(26, 26, 1), nn.SiLU(), nn.Conv2d(26, 1, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


def tensorize(g, device):
    features = torch.tensor(g["features"], dtype=torch.float32, device=device).T.reshape(1, 7, *g["shape"])
    baseline = torch.tensor(g["log_base"], dtype=torch.float32, device=device)
    return features, baseline


def fit_predict(replay, donors, target, threshold, device):
    data = []
    for site in donors:
        g = replay.geometry[site]
        cells = event_cells(eligible_events(replay.cases[site], threshold), g)
        data.append((*tensorize(g, device), torch.tensor(cells, device=device)))
    recipient, base = tensorize(replay.geometry[target], device)
    ridge, _ = replay.fit(donors, threshold)
    forecasts = {"ridge":np.exp(predict_engineering_log_mass(feature_only(replay.geometry[target]), ridge))}
    diagnostics = []
    for name, constructor in (("pixel_mlp", get_mlp), ("compact_unet", SmallUNet)):
        predicted = []
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = constructor().to(device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.007, weight_decay=0.01)
            for _ in range(45):
                optimizer.zero_grad(set_to_none=True)
                losses = []
                for feature, offset, index in data:
                    residual = model(feature).flatten()
                    log_prob = F.log_softmax(offset + residual, dim=0)
                    losses.append(-log_prob[index].mean() + 0.03 * residual.square().mean())
                loss = torch.stack(losses).mean()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                p = (base + model(recipient).flatten()).double().softmax(dim=0).cpu().numpy()
            assert np.isfinite(p).all() and (p > 0).all() and abs(p.sum() - 1) < 1e-10
            predicted.append(p)
            diagnostics.append({"target":target,"donors":",".join(donors),"threshold":threshold,"model":name,"seed":seed,
                                "parameters":sum(p.numel() for p in model.parameters()),"last_loss":float(loss.detach())})
        forecasts[name] = np.mean(predicted, axis=0)
    return forecasts, diagnostics


def score(replay, target, donors, threshold, maps, weights, setup):
    geom = replay.geometry[target]
    source = eligible_events(replay.cases[target], threshold)
    matches, contexts = replay.context(target, threshold)
    rows = []
    for family in FAMILIES:
        data = source if family == "static" else matches
        for day, events in data.groupby("day"):
            cells = event_cells(events, geom)
            base = geom["log_base"]
            offset = 0 if family == "static" else contexts[events["event_id"].iloc[0]][1] - base
            reference = softmax(base + offset)
            for name, mass in maps.items():
                for scale in weights[(family, name)]:
                    candidate = reference if scale == 0 else softmax(np.log((1-scale) * np.exp(base) + scale * mass) + offset)
                    rows.append(events[["event_id", "day", "energy_j"]].assign(
                        face=target, donors=",".join(donors), threshold=threshold, mode=setup, family=family, model=name,
                        weight=scale, ref_nll=-np.log(reference[cells]), model_nll=-np.log(candidate[cells]),
                        ref_hit20=_top_hits(reference, cells, 0.20), model_hit20=_top_hits(candidate, cells, 0.20)))
    return pd.concat(rows, ignore_index=True)


def weights_from(archive, threshold):
    keys = ["family", "model", "weight"]
    summary = archive.query("threshold == @threshold").groupby(["face", *keys], as_index=False)["model_nll"].mean()
    pooled = summary.groupby(keys, as_index=False)["model_nll"].mean()
    best = pooled.sort_values(["model_nll", "weight"]).drop_duplicates(["family", "model"])
    return {(x.family,x.model): (x.weight,) for x in best.itertuples()}


def run(out, device):
    out.mkdir(parents=True, exist_ok=False)
    replay = Replay()
    fits, scores, tuning = [], [], []
    all_weights = {(f,m):WEIGHTS for f in FAMILIES for m in MODELS}
    for i, target in enumerate(MINING_ORDER[1:], start=1):
        if target == "6306":
            selection = {t: weights_from(pd.concat(tuning, ignore_index=True), t) for t in THRESHOLDS}
            _write(out / "frozen_selection.json", {f"{t}/{f}/{m}":w[0] for t, config in selection.items() for (f,m), w in config.items()})
            replay.load_receiver()
        donors = MINING_ORDER[:i]
        for t in THRESHOLDS:
            maps, costs = fit_predict(replay, donors, target, t, device)
            fits.extend(costs)
            if target == "6306":
                scores.append(score(replay, target, donors, t, maps, selection[t], "chronological_frozen"))
                scores.append(score(replay, target, donors, t, maps, {k:(1.0,) for k in all_weights}, "fourfold_raw"))
            else:
                tuning.append(score(replay, target, donors, t, maps, all_weights, "earlier_fold"))
    for target in MINING_ORDER[:-1]:
        donors = tuple(face for face in MINING_ORDER if face != target)
        for t in THRESHOLDS:
            maps, costs = fit_predict(replay, donors, target, t, device)
            fits.extend(costs)
            scores.append(score(replay, target, donors, t, maps, {k:(1.0,) for k in all_weights}, "fourfold_raw"))
    result = pd.concat(scores, ignore_index=True)
    is_initial = result["day"].isin(replay.daily.index[replay.daily["in_primary_scope"]]) & result["face"].eq("6306")
    subsets = pd.concat([result.assign(scope="all"), result.loc[is_initial].assign(scope="initial_le400"),
                         result.loc[result["face"].eq("6306") & result["day"].ge("2023-01-01")].assign(scope="main_holdout")])
    groups = ["mode", "face", "scope", "threshold", "family", "model", "weight"]
    summary = subsets.groupby(groups, as_index=False).agg(events=("event_id", "size"), ref_nll=("ref_nll","mean"),
        model_nll=("model_nll","mean"), ref_hit20=("ref_hit20","sum"), model_hit20=("model_hit20","sum"))
    summary["delta"] = summary["model_nll"] - summary["ref_nll"]
    equal_faces = summary.query("mode == 'fourfold_raw' and scope == 'all'").groupby(["threshold", "family", "model"], as_index=False)["delta"].mean()
    summary.to_csv(out / "summary.csv", index=False)
    equal_faces.to_csv(out / "fourfold_equal_face.csv", index=False)
    result.to_csv(out / "event_scores.csv", index=False)
    pd.DataFrame(fits).to_csv(out / "training_receipt.csv", index=False)
    pd.concat(tuning, ignore_index=True).to_csv(out / "earlier_selection_scores.csv", index=False)
    _write(out / "protocol.json", {"inputs":"same seven relative engineering channels and same positive geometry offset",
        "fits":"3 fixed seeds, 45 epochs, equal face NLL, output residual penalty; face-level validation only",
        "stage":"shared preceding CAD front used by each scoring arm; publication date lacks independent confirmation",
        "scope":"chronological 6306 fit excludes 6306 targets and history; raw fourfold diagnostic can train on later faces",
        "device":str(device)})
    print(equal_faces.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.out.resolve(), torch.device("cuda" if torch.cuda.is_available() else "cpu"))
