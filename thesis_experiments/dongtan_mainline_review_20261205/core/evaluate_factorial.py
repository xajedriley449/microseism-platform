"""Compare production and layer encoding on matched XYZ fields, before and after calibration."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEEP = ROOT / "dongtan_deep_experiments_20261205"
sys.path.insert(0, str(DEEP / "cross_view"))
from paired_effects import compare, paired_interval
from run_causal_fusion import CACHE, FLOOR, WEIGHTS, load, marginal_residual, mass_change, memory, projections


SPECS = ("base", "rate_legacy", "rate_refit", "vertical_only", "multienergy")


def volume_hits(p, volume, coords):
    shape = volume.shape
    density = (p / volume).ravel()
    actual = np.ravel_multi_index(coords, shape)
    limits = volume.sum() * np.array([0.01, 0.05])
    all_volume = volume.ravel()
    ranks = np.array([all_volume[density > density[i]].sum()
                     + all_volume[:i][density[:i] == density[i]].sum() for i in actual])
    return {f"hit{limit}":ranks + all_volume[actual] <= target + 1e-10 for limit,target in zip((1,5),limits)}


def field_scores(p, coords, volume, axes):
    return {**projections(p, volume, coords, axes, hits=False), **volume_hits(p, volume, coords)}


def model_set(caches, names):
    paths = {"full":CACHE / "mass_cache.npy", "no_strata":DEEP / "vertical/results/mass_no_static.npy",
             "no_production":caches / "mass_no_production.npy", "front_only":caches / "mass_front_only.npy"}
    return {name:np.load(paths[name], mmap_mode="r") for name in names}


def run(caches, out, names, existing):
    out.mkdir(parents=True, exist_ok=False)
    dates = json.loads((CACHE / "cohort.json").read_text(encoding="utf-8"))
    with np.load(CACHE / "axes.npz") as f:
        axes = tuple(f[f"{o}_edges"] for o in "zyx")
    dz, dy, dx = map(np.diff, axes)
    volume = dz[:,None,None] * dy[None,:,None] * dx[None,None,:]
    events, rates = load()
    archives = model_set(caches, names)
    assert all(a.shape == (len(dates), *volume.shape) for a in archives.values())
    training, scored, selection = [], [], None
    for i, info in enumerate(dates):
        split = info["split"]
        day = pd.Timestamp(info["date"])
        observed = pd.DataFrame(info["events"]).assign(split=split, day=day).drop(columns="position_zyx")
        coords = tuple(np.asarray(observed["cell"].tolist()).T)
        high, active = memory(events, day, axes, volume, rates, (10_000, np.inf))
        low, active_low = memory(events, day, axes, volume, rates, (100, 10_000))
        combined = 0.6 * high + 0.4 * low if active_low else high
        mu = rates.at[day, "mu"]
        gate = mu/(mu+0.35) if active else 0.0
        if split != "validation" and selection is None:
            grid = pd.DataFrame(training).groupby(["base", "scheme", "weight"], as_index=False).agg(
                mean_nll=("nll", "mean"), events=("nll", "size"))
            selection = grid.sort_values(["mean_nll", "weight", "base", "scheme"]).drop_duplicates(["base", "scheme"])
            assert selection["events"].eq(36).all()
            grid.to_csv(out / "validation_grid.csv", index=False)
            selection.to_csv(out / "validation_choices.csv", index=False)
            winner = selection.iloc[0]
            (out / "selection.json").write_text(json.dumps({"base":winner["base"],"scheme":winner["scheme"],
                "weight":float(winner["weight"]),"validation_nll":float(winner["mean_nll"]),
                "rule":"minimum 2022 mean C+D NLL; lower weight breaks ties"}, indent=2), encoding="utf-8")
        for base, arr in archives.items():
            q = np.maximum(arr[i].astype(np.float64), FLOOR)
            q /= q.sum()
            a,b,c = marginal_residual(q, high)
            schemes = {"base":(None,"all_views"),"rate_legacy":((a+b+c)/3*gate,"all_views"),
                       "rate_refit":((a+b+c)/3*gate,"all_views"),
                       "vertical_only":((b+c)/2*bool(active),"xz_yz_given_xy"),
                       "multienergy":(sum(marginal_residual(q,combined))/3*bool(active or active_low),"all_views")}
            for label, (effect, kind) in schemes.items():
                if split == "validation":
                    grid_weights = {"base":(0.0,),"rate_legacy":(1.0,)}.get(label, WEIGHTS)
                    for w in grid_weights:
                        p = mass_change(q, effect, w, kind)
                        likelihood = -np.log(p[coords]/volume[coords])
                        training.extend({"base":base, "scheme":label, "weight":w,"nll":float(val)} for val in likelihood)
                    continue
                weight = float(selection.loc[selection["base"].eq(base) & selection["scheme"].eq(label), "weight"].iloc[0])
                p = mass_change(q, effect, weight, kind)
                assert abs(p.sum() - 1) < 1e-10
                if label == "vertical_only":
                    np.testing.assert_allclose(p.sum(axis=0),q.sum(axis=0),atol=1e-14,rtol=0)
                scored.append(observed.drop(columns="cell").assign(base=base, scheme=label, weight=weight,
                    arm=f"{base}/{label}", **field_scores(p, coords, volume, axes)))
    result = pd.concat(scored, ignore_index=True)
    if existing is not None:
        baseline = pd.read_csv(existing / "event_scores.csv", parse_dates=["day"])
        result = pd.concat([baseline, result], ignore_index=True)
        names = tuple(result["base"].unique())
        grid = pd.concat([pd.read_csv(existing / "validation_grid.csv"), pd.read_csv(out / "validation_grid.csv")])
        grid = grid.sort_values(["mean_nll", "weight", "base", "scheme"])
        grid.to_csv(out / "validation_grid.csv", index=False)
        selected = grid.drop_duplicates(["base", "scheme"])
        selected.to_csv(out / "validation_choices.csv", index=False)
        winner = selected.iloc[0]
        (out / "selection.json").write_text(json.dumps({"base":winner["base"],"scheme":winner["scheme"],
            "weight":float(winner["weight"]),"validation_nll":float(winner["mean_nll"]),
            "rule":"minimum 2022 mean C+D NLL; lower weight breaks ties"}, indent=2), encoding="utf-8")
    validate(result)
    all_groups = pd.concat([result.assign(group="C+D"), result.loc[result["band"].eq(3)].assign(group="D")])
    keys = ["split","group","base","scheme","weight"]
    summary = all_groups.groupby(keys,as_index=False).agg(events=("event_id","size"), xyz_nll=("xyz_nll","mean"),
        xy_nll=("xy_nll","mean"), z_given_xy_nll=("z_given_xy_nll","mean"), xz_nll=("xz_nll","mean"),
        yz_nll=("yz_nll","mean"), hit1=("hit1","sum"), hit5=("hit5","sum"))
    result.to_csv(out / "event_scores.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "summary.csv", index=False)
    contrasts = [(f"{base}/{scheme}", "full/base") for base in names for scheme in SPECS if base != "full" or scheme != "base"]
    contrasts.extend((f"{base}/rate_legacy",f"{base}/base") for base in names if base != "full")
    contrasts.extend((f"{base}/rate_legacy","full/rate_legacy") for base in names if base != "full")
    compare(result, contrasts).to_csv(out / "paired_month_blocks.csv", index=False)
    if len(names) == 4:
        effects(result).to_csv(out / "factorial_interactions.csv", index=False)
    print(summary.query("group == 'C+D'").to_string(index=False))


def validate(result):
    assert not result.duplicated(["split", "event_id", "arm"]).any()
    reference = pd.read_csv(ROOT / "dongtan_environment_extension_20261205/ablation/results/event_scores.csv")
    head = {"full":"full", "no_strata":"no_strata", "no_production":"no_production"}
    for base in result["base"].unique():
        if base not in head:
            continue
        observed = result.query("base == @base and scheme == 'base'").set_index("event_id")
        archived = reference.query("model == @base").set_index("event_id").loc[observed.index]
        np.testing.assert_allclose(observed["xyz_nll"], archived["nll"], atol=1e-5, rtol=0)
        for budget in (1,5):
            np.testing.assert_array_equal(observed[f"hit{budget}"].astype(int),archived[f"hit_{budget}pct"])
    previous = pd.read_csv(DEEP / "cross_view/results/event_scores.csv").query("arm == 'all_views_rate_gated'").set_index("event_id")
    replayed = result.query("base == 'full' and scheme == 'rate_legacy'").set_index("event_id")
    np.testing.assert_allclose(replayed["xyz_nll"],previous.loc[replayed.index,"xyz_nll"],atol=1e-8,rtol=0)


def effects(result):
    contrasts = []
    for split, rows in result.groupby("split"):
        for group, frame in (("C+D",rows),("D",rows.loc[rows["band"].eq(3)])):
            values = frame.pivot(index=["day","event_id"], columns="arm", values="xyz_nll").reset_index()
            front = values["front_only/base"]-values["no_production/base"]-values["no_strata/base"]+values["full/base"]
            interaction = (values["no_production/rate_legacy"]-values["no_production/base"]
                           -values["full/rate_legacy"]+values["full/base"])
            for label, diff in (("remove_daily_x_remove_layer",front),("remove_daily_x_existing_rate_correction",interaction)):
                low, high = paired_interval(values["day"], diff)
                contrasts.append({"split":split,"group":group,"term":label,"events":len(diff),
                                  "nll_interaction":diff.mean(),"ci_low":low,"ci_high":high})
    return pd.DataFrame(contrasts)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--caches", type=Path, required=True)
    arg.add_argument("--out", type=Path, required=True)
    arg.add_argument("--without-new-fit", action="store_true")
    arg.add_argument("--existing-results", type=Path)
    opts = arg.parse_args()
    names = ("full","no_strata","no_production") if opts.without_new_fit else ("full","no_strata","no_production","front_only")
    if opts.existing_results is not None:
        assert not opts.without_new_fit
        names = ("front_only",)
    with threadpool_limits(limits=1):
        run(opts.caches.resolve(), opts.out.resolve(), names, opts.existing_results)
