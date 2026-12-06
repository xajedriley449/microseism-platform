"""Replay frozen 6306 distributions and score a prespecified range of volume budgets."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "dongtan_deep_experiments_20261205/cross_view"))
from run_causal_fusion import CACHE, FLOOR, load, marginal_residual, mass_change, memory, projections

BUDGETS = (0.5, 1, 2, 3, 5, 7.5, 10)
FORMAL = {"evaluation": ("2023-01-01", "2024-01-18"), "extension": ("2024-01-19", "2024-04-20")}
CONTRASTS = (("paper_triview", "recent_59"), ("same_xy_sections", "full_base"))
CORE = ROOT / "dongtan_mainline_review_20261205/core"
DEEP = ROOT / "dongtan_deep_experiments_20261205/cross_view"


def minimum_budget(field, volume, coords):
    dens = (field / volume).ravel()
    vol = volume.ravel()
    flat_obs = np.ravel_multi_index(coords, volume.shape)
    # Complete voxel enters the budget. Break exact density ties in legacy flattened-grid order.
    taken = [vol[dens > dens[i]].sum() + vol[:i][dens[:i] == dens[i]].sum() + vol[i] for i in flat_obs]
    return np.asarray(taken) / vol.sum() * 100


def iter_fields():
    events, rates = load()
    with np.load(CACHE / "axes.npz") as source:
        edges = tuple(source[f"{axis}_edges"] for axis in "zyx")
    dz, dy, dx = map(np.diff, edges)
    volume = dz[:,None,None] * dy[None,:,None] * dx[None,None,:]
    # Strong-KDE implementation explicitly filters the half-open physical grid before applying memory().
    for col, edge in zip(("z_m", "local_y_m", "local_x_m"), edges):
        events = events.loc[events[col].ge(edge[0]) & events[col].lt(edge[-1])]
    cases = json.loads((CACHE / "cohort.json").read_text("utf-8"))
    complete = np.load(CACHE / "mass_cache.npy", mmap_mode="r")
    lean = np.load(CORE / "caches/mass_front_only.npy", mmap_mode="r")
    vertical_weight = json.loads((DEEP / "results/frozen_weights.json").read_text("utf-8"))["xz_yz_given_xy"]
    prior = json.loads((CORE / "results/selection.json").read_text("utf-8"))
    assert prior["base"] == "front_only" and prior["scheme"] == "rate_legacy" and prior["weight"] == 1.0
    for case, raw_full, raw_lean in zip(cases, complete, lean, strict=True):
        day = pd.Timestamp(case["date"])
        kde, n = memory(events, day, edges, volume, rates, (10_000, np.inf))
        full = np.maximum(raw_full.astype(np.float64), FLOOR)
        full /= full.sum()
        compact = np.maximum(raw_lean.astype(np.float64), FLOOR)
        compact /= compact.sum()
        compact_components = marginal_residual(compact, kde)
        comp_weight = rates.at[day, "mu"] / (rates.at[day, "mu"] + 0.35) if n else 0.0
        compact = mass_change(compact, sum(compact_components) / 3, comp_weight, "all_views")
        _, xz, yz = marginal_residual(full, kde)
        conditioned = mass_change(full, (xz + yz) / 2, vertical_weight if n else 0.0, "xz_yz_given_xy")
        np.testing.assert_allclose(conditioned.sum(axis=0), full.sum(axis=0), rtol=0, atol=1e-13)
        coords = tuple(np.array([ev["cell"] for ev in case["events"]], dtype=int).T)
        observed = pd.DataFrame(case["events"])[["event_id","band","source_row"]].assign(day=day,split=case["split"])
        fields = {"recent_59": kde, "full_base": full, "paper_triview": compact, "same_xy_sections": conditioned}
        yield observed, volume, coords, edges, fields


def run_fields():
    rows = []
    for observed, volume, coords, edges, fields in iter_fields():
        for arm, p in fields.items():
            np.testing.assert_allclose(p.sum(), 1, rtol=0, atol=1e-12)
            scores = projections(p, volume, coords, edges, hits=False)
            smallest = minimum_budget(p, volume, coords)
            rows.append(observed.assign(model=arm, minimum_pct=smallest, **scores))
    return pd.concat(rows, ignore_index=True)


def verify_anchors(scores):
    baselines = pd.read_csv(ROOT / "dongtan_astra_review_20261205/baselines/event_comparison.csv").query("model=='recent_only'")
    variants = pd.read_csv(CORE / "results/event_scores.csv").query("arm=='front_only/rate_legacy'")
    vertical = pd.read_csv(DEEP / "results/event_scores.csv")
    refs = {
        "recent_59": (baselines, "nll"),
        "paper_triview": (variants, "xyz_nll"),
        "full_base": (vertical.query("arm=='baseline'"), "xyz_nll"),
        "same_xy_sections": (vertical.query("arm=='xz_yz_given_xy'"), "xyz_nll"),
    }
    for arm,(history,expected_nll_name) in refs.items():
        p = scores.loc[scores["model"].eq(arm) & scores["split"].isin(FORMAL)].set_index("event_id").sort_index()
        h = history.set_index("event_id").sort_index()
        assert p.index.equals(h.index), arm
        np.testing.assert_allclose(p["xyz_nll"], h[expected_nll_name], atol=1e-8, rtol=0, err_msg=arm)
        for b in (1, 5):
            np.testing.assert_array_equal(p["minimum_pct"].le(b + 1e-11), h[f"hit{b}"].astype(bool), err_msg=arm)


def intervals(days, diff, dates):
    day_index = pd.DatetimeIndex(days)
    sums = pd.DataFrame({"d":diff, "n":1.0}, index=day_index).groupby(level=0).sum()
    sums = sums.reindex(pd.date_range(*dates),fill_value=0)
    monthly = sums.groupby(sums.index.to_period("M")).sum()
    ref = sums.index[0]
    fixed = sums.groupby((sums.index - ref).days // 14).sum()
    def draw(values):
        arr = values.to_numpy()
        rng = np.random.default_rng(630607)
        draws = arr[rng.integers(len(arr),size=(10000,len(arr)))].sum(axis=1)
        ok = draws[:,1] > 0
        return np.quantile(draws[ok,0] / draws[ok,1], [0.025,0.975])
    lo,hi = draw(monthly)
    l14,h14 = draw(fixed)
    drop = monthly.sum().to_numpy() - monthly.to_numpy()
    drop = drop[drop[:,1] > 0]
    loo = drop[:,0] / drop[:,1]
    return {"month_lower":lo,"month_upper":hi,"block14_lower":l14,"block14_upper":h14,
            "leave_month_min":loo.min(),"leave_month_max":loo.max()}


def summarize(scores):
    summary, pairs = [], []
    for split, frame in scores.groupby("split"):
        for name, d in (("C+D",frame),("D",frame[frame["band"].eq(3)])):
            for arm,p in d.groupby("model"):
                need = p["minimum_pct"]
                summary.append(dict(split=split,band=name,model=arm,n=len(need),median=need.median(),
                      quantile90=need.quantile(.9),**{f"hits_at_{b:g}": int(need.le(b + 1e-11).sum()) for b in BUDGETS},
                      average_hit_0_to_5=np.maximum(1-need/5,0).mean(),average_hit_0_to_10=np.maximum(1-need/10,0).mean()))
            if split not in FORMAL or name == "D":
                continue
            for candidate,reference in CONTRASTS:
                p = d.loc[d["model"].eq(candidate)].set_index("event_id").sort_index()
                q = d.loc[d["model"].eq(reference)].set_index("event_id").sort_index()
                assert p.index.equals(q.index)
                np.testing.assert_array_equal(p["day"],q["day"])
                ps,qs = p.minimum_pct.to_numpy(),q.minimum_pct.to_numpy()
                metrics = {
                    "xyz_nll": p.xyz_nll.to_numpy() - q.xyz_nll.to_numpy(),
                    "z_given_xy_nll": p.z_given_xy_nll.to_numpy() - q.z_given_xy_nll.to_numpy(),
                    "xy_nll": p.xy_nll.to_numpy() - q.xy_nll.to_numpy(),
                }
                for b in BUDGETS:
                    metrics[f"hit_at_{b:g}"] = (ps <= b+1e-11).astype(float) - (qs <= b+1e-11).astype(float)
                for b in (5,10):
                    metrics[f"average_hit_0_to_{b}"] = np.maximum(1-ps/b,0)-np.maximum(1-qs/b,0)
                for metric,diff in metrics.items():
                    row = {"split":split,"candidate":candidate,"reference":reference,
                           "metric":metric,"n":len(diff),"delta":diff.mean()}
                    row.update(intervals(p["day"],diff,FORMAL[split]))
                    pairs.append(row)
    return pd.DataFrame(summary),pd.DataFrame(pairs)


def plot(scores):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties
    f = FontProperties(fname="C:/Windows/Fonts/msyh.ttc")
    labels={"recent_59":"59日近期KDE","paper_triview":"精简三视图＋近期校正",
            "full_base":"完整三视图基础场","same_xy_sections":"固定XY＋双剖面校正"}
    colors={"recent_59":"#42545f","paper_triview":"#007a7a","full_base":"#9a5b3d","same_xy_sections":"#17639c"}
    fig, axes = plt.subplots(1,2,figsize=(11,4.35),sharey=True)
    for ax,(split,n,heading) in zip(axes,[("evaluation",139,"主评价期"),("extension",10,"顺延期")],strict=True):
        panel = scores[scores["split"].eq(split)]
        for arm,p in panel.groupby("model",sort=False):
            ranked=np.sort(p.minimum_pct.to_numpy())
            stop=np.searchsorted(ranked,10,side="right")
            ax.step(np.r_[0,ranked[:stop],10],np.r_[0,np.arange(1,stop+1)*100/n,stop*100/n],
                    where="post",label=labels[arm],c=colors[arm],linewidth=1.65)
        for b in (1,5):
            ax.axvline(b,ls=":",lw=1,color="#b1b9bf")
        ax.set_title(f"{heading}（{n}起）",fontproperties=f)
        ax.set_xlabel("圈定体积占研究域的比例（%）",fontproperties=f)
        ax.set_xlim(0,10)
        ax.set_ylim(0,104)
        ax.grid(alpha=.2,axis="y")
    axes[0].set_ylabel("被圈定的实测震源占比（%）",fontproperties=f)
    fig.legend(*axes[0].get_legend_handles_labels(),prop=f,ncol=4,frameon=False,loc="lower center")
    fig.tight_layout(rect=(0,.08,1,1))
    fig.savefig(HERE/"6306体积预算命中曲线.png",dpi=180,bbox_inches="tight")


if __name__ == "__main__":
    result = run_fields()
    verify_anchors(result)
    summary,pairs = summarize(result)
    result.to_csv(HERE/"event_ranks.csv",encoding="utf-8-sig",index=False)
    summary.to_csv(HERE/"summary.csv",encoding="utf-8-sig",index=False)
    pairs.to_csv(HERE/"paired_intervals.csv",encoding="utf-8-sig",index=False)
    plot(result)
    print(summary.query("band=='C+D'").to_string(index=False))
    print(pairs.loc[pairs["metric"].isin(["average_hit_0_to_5","hit_at_1","hit_at_5","z_given_xy_nll"])].to_string(index=False))

