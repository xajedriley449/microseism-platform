"""Replay archived Z probability marginals against the 170 reference column."""
from pathlib import Path
import csv
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PARENT = HERE.parent
PROJECT = PARENT.parent
ROOT = PROJECT.parent
REGIONAL = PROJECT / "regional_replay_6306"
NEW6 = ROOT / "chazhi_6306_new6"
PROFILE = NEW6 / "stratified_count_reconstruction/profile_excerpt.csv"
EVENTS = NEW6 / "data/source/events_local.csv"
TRAINED = PROJECT / "trained_optimization"
EVAL_LOCK = TRAINED / "6306/extended/evaluation_events.csv"
COHORT = ROOT / "chazhi_st_event_process/results/v3_marked_process/6306/cohort.csv"
sys.path.insert(0, str(REGIONAL))
from score_regions import block_resamples, bootstrap_interval, poisson_nll


def load_layers():
    with PROFILE.open(encoding="utf-8-sig", newline="") as f:
        layers = [r for r in csv.DictReader(f) if r["borehole_id"] == "170" and r["bank"] == "drilling"][5:20]
    assert len(layers) == 15 and {r["is_observed_3d_truth"] for r in layers} == {"False"}
    return pd.DataFrame([{
        "layer":f"L{i + 6:02d}",
        "lithology":r["raw_lithology"],
        "top":float(r["conditional_top_z_m"]),
        "bottom":float(r["conditional_bottom_z_m"]),
        "source_interval_id":r["interval_id"],
        "source_sha256":r["source_sha256"],
    } for i, r in enumerate(layers)])


def geometry(layers, z_edges, shift):
    top = layers.top.to_numpy() + shift
    bottom = layers.bottom.to_numpy() + shift
    widths = np.diff(z_edges)
    assert (widths > 0).all()
    fractions = np.maximum(0., np.minimum(z_edges[1:, None], top)
                           - np.maximum(z_edges[:-1, None], bottom)) / widths[:, None]
    assert (fractions.sum(axis=1) <= 1 + 1e-10).all()
    unknown = np.maximum(0., 1 - fractions.sum(axis=1))
    unknown[unknown < 1e-10] = 0
    result = np.column_stack((fractions, unknown))
    result /= result.sum(axis=1, keepdims=True)
    return top, bottom, result


def raw_labels(height, top, bottom):
    # Topmost endpoint is assigned by the same high-to-low interval convention.
    membership = (height[:, None] >= bottom) & (height[:, None] < top)
    membership[:, 0] |= np.isclose(height, top[0], rtol=0, atol=1e-9)
    assert (membership.sum(axis=1) <= 1).all()
    return np.where(membership.any(axis=1), membership.argmax(axis=1), len(top))


def footprint(arr):
    return (arr >= 0).all() and np.allclose(arr.sum(axis=1), 1., rtol=0, atol=2e-9)


def event_set(event_table, dates, strict):
    matched = strict.merge(event_table, on="event_id", how="left", validate="one_to_one")
    assert len(matched) == 137 and matched.z_m.notna().all()
    assert matched.timestamp.str[:10].eq(matched.date).all() and matched.energy_j.ge(10_000.).all()
    assert set(matched.date) <= set(dates)
    return matched


def hist_event_set(event_table):
    # Reuse the same loader as the frozen prediction and the locked training cohort.
    sys.path.insert(0, str(REGIONAL))
    from replay_regions import replay
    site = replay.frozen_replay.load_site("6306")
    days = np.array([d.isoformat() for d in site.dates])
    strict = pd.read_csv(COHORT, dtype={"date":str}).query("split == 'train' and eligible == 1")
    dates_events = days[site.times.astype(int)]
    mask = np.isin(dates_events, strict.date.to_numpy()) & (site.energy_j >= 10_000.)
    events = event_table.loc[event_table.timestamp.str[:10].isin(strict.date) & event_table.energy_j.ge(10_000.)]
    selected = getattr(site, "event_ids", getattr(site, "event_id", None))
    if selected is not None:
        event_ids = np.array(selected)[mask]
        result = pd.DataFrame({"event_id":event_ids,
                               "date":dates_events[mask]}).merge(event_table, on="event_id", validate="one_to_one")
    else:
        assert "source_row" in events and hasattr(site, "source_row")
        result = pd.DataFrame({"source_row":np.array(site.source_row)[mask],
                               "date":dates_events[mask]}).merge(events, on="source_row", validate="one_to_one")
    assert len(result) == int(mask.sum()) == strict.n_cd.sum() == 415
    np.testing.assert_array_equal(result.groupby("date").size().reindex(strict.date, fill_value=0),
                                  strict.n_cd)
    return result


def pack():
    with np.load(PARENT / "probability_marginals.npz") as archive:
        data = {key:archive[key].copy() for key in ("dates","mu","z_edges","reference_z","corrected_z")}
    assert len(data["dates"]) == 254 and len(set(data["dates"])) == 254
    assert footprint(data["reference_z"]) and footprint(data["corrected_z"])
    assert data["mu"].shape == (254,) and np.isfinite(data["mu"]).all() and (data["mu"] > 0).all()
    return data


def metric_diff(base, candidate, groups):
    n_boot, generation = 20_000, np.random.default_rng(6306170)
    delta = candidate - base
    res = {"ref":float(base.mean()), "corr":float(candidate.mean()), "diff":float(delta.mean())}
    for key, blocks in groups.items():
        res[key] = bootstrap_interval(delta, block_resamples(blocks, n_boot, generation))
    return res


def location_diff(daily, event_counts, base, candidate, groups):
    """Score actual events so a resampled block uses its actual event denominator."""
    rng = np.random.default_rng(1706306)
    diff = daily[candidate] - daily[base]
    out = {"ref":float(daily[base].sum() / event_counts.sum()),
           "corr":float(daily[candidate].sum() / event_counts.sum()),
           "diff":float(diff.sum() / event_counts.sum())}
    for key, blocks in groups.items():
        inv, draw, _ = block_resamples(blocks, 20_000, rng)
        by_block = np.bincount(inv, weights=diff)
        observed_by_block = np.bincount(inv, weights=event_counts)
        denominator = observed_by_block[draw].sum(axis=1)
        valid = denominator > 0
        scores = by_block[draw[valid]].sum(axis=1) / denominator[valid]
        out[key] = np.quantile(scores, [.025, .975]).tolist()
    return out


def assess(data, layers, observed_events, hist_events, shift):
    date_idx = {date:i for i,date in enumerate(data["dates"])}
    top, bottom, overlap = geometry(layers, data["z_edges"], shift)
    categories = [*layers.layer, "unknown"]
    labels = raw_labels(observed_events.z_m.to_numpy(), top, bottom)
    actual = np.zeros((254, len(categories)), int)
    np.add.at(actual, (observed_events.date.map(date_idx).to_numpy(), labels), 1)
    hist = raw_labels(hist_events.z_m.to_numpy(), top, bottom)
    hist_n = np.bincount(hist, minlength=len(categories))
    available = np.any(overlap > 0, axis=0)
    assert not np.any(actual[:, ~available]) and not np.any(hist_n[~available])
    static = (hist_n + available) / (hist_n.sum() + available.sum())
    probabilities = {
        "reference":data["reference_z"] @ overlap,
        "corrected":data["corrected_z"] @ overlap,
        "static":np.broadcast_to(static, actual.shape)
    }
    expected = {k:v * data["mu"][:, None] for k, v in probabilities.items()}
    for value in probabilities.values(): assert footprint(value)
    for value in expected.values(): np.testing.assert_allclose(value.sum(axis=1), data["mu"], atol=1e-8, rtol=0)
    scores = {k:poisson_nll(actual, v).sum(axis=1) for k,v in expected.items()}
    ae = {k:np.abs(v - actual).sum(axis=1) for k,v in expected.items()}
    at_event = actual > 0
    cat_nll = {k:float(-(np.log(v[at_event]) * actual[at_event]).sum() / actual.sum()) for k,v in probabilities.items()}
    time = pd.to_datetime(data["dates"])
    groups = {"paired_month_ci95":time.strftime("%Y-%m"),
              "paired_14d_ci95":(time - time[0]).days.to_numpy() // 14}
    daily_location = {}
    for name, probabilities_by_day in probabilities.items():
        parts = np.zeros_like(probabilities_by_day)
        parts[at_event] = -np.log(probabilities_by_day[at_event]) * actual[at_event]
        daily_location[name] = parts.sum(axis=1)
    event_counts = actual.sum(axis=1)
    treatment = {
        "location_layer_nll_per_event":location_diff(daily_location,event_counts,"reference","corrected",groups),
        "static_vs_corrected_location_nll":location_diff(daily_location,event_counts,"static","corrected",groups),
        "layer_pois_nll_per_day":metric_diff(scores["reference"], scores["corrected"], groups),
        "static_vs_corrected_pois_nll":metric_diff(scores["static"], scores["corrected"], groups),
        "layer_abs_error_sum_per_day":metric_diff(ae["reference"], ae["corrected"], groups),
        "static_vs_corrected_abs_error":metric_diff(ae["static"], ae["corrected"], groups),
        "values":{k:{"nll_per_day":float(scores[k].mean()),
                    "absolute_error_sum_per_day":float(ae[k].mean()),
                    "categorical_nll_per_event":cat_nll[k]} for k in expected},
        "weighted_geometric_nll_equivalence":float((scores["corrected"] - scores["reference"]).sum() / actual.sum()),
    }
    assert np.isclose(treatment["weighted_geometric_nll_equivalence"], cat_nll["corrected"] - cat_nll["reference"], atol=1e-11)
    counts = {k:v.sum(axis=0) for k, v in expected.items()}
    result = layers.copy()
    result = pd.concat([result, pd.DataFrame([{"layer":"unknown","lithology":"未归属"}])], ignore_index=True)
    result["observed"] = actual.sum(axis=0)
    result["training"] = hist_n
    for key in counts:
        result[f"expected_{key}"] = counts[key]
        result[f"share_{key}"] = counts[key] / data["mu"].sum()
    assignments = observed_events[["date","event_id","source_row","z_m"]].copy()
    assignments["reference_layer"] = np.array(categories)[labels]
    daily = pd.DataFrame({"date":np.repeat(data["dates"], len(categories)),
                          "layer":np.tile(categories, len(data["dates"])),
                          "mu":np.repeat(data["mu"],len(categories)),
                          "observed":actual.ravel(),
                          **{f"p_{k}":v.ravel() for k,v in probabilities.items()},
                          **{f"expected_{k}":v.ravel() for k,v in expected.items()}})
    return treatment, result, assignments, daily


def draw(result, score):
    font = Path("C:/Windows/Fonts/msyh.ttc")
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family":font_manager.FontProperties(fname=str(font)).get_name(),
                         "axes.unicode_minus":False, "axes.spines.top":False, "axes.spines.right":False})
    fig, ax = plt.subplots(figsize=(12.4,5.95), dpi=165)
    fig.subplots_adjust(left=.077,right=.986,top=.79,bottom=.22)
    x = np.arange(len(result))
    ax.bar(x-.25, result.observed, width=.24, color="#233852", label="目录计数", zorder=5)
    ax.bar(x, result.expected_reference, width=.24, color="#92a9bc", label="逐震参考场", zorder=5)
    ax.bar(x+.25, result.expected_corrected, width=.24, color="#007b87", label="三视图校正", zorder=5)
    static_plot, = ax.plot(x, result.expected_static, "--D", lw=1.3, ms=3.7,
                           color="#b66d2d", label="训练期固定比例", zorder=6)
    ax.set_xticks(x, [*result.layer[:-1],"未归属"], fontsize=11)
    ax.set_ylabel("254 日累计事件数", fontsize=13, color="#34475a")
    ax.set_xticklabels([*result.layer[:-1],"未归属"],fontsize=11)
    ax.grid(axis="y", alpha=.24, zorder=0)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([h for h in handles if h is not static_plot] + [static_plot], ["目录计数","逐震参考场","三视图校正","训练期固定比例"], frameon=False, fontsize=11, ncol=4, loc="lower left", bbox_to_anchor=(0,1.015), borderaxespad=0)
    fig.text(.077,.93,"170 号孔参考层段的活动分配", fontsize=23, fontweight="bold", color="#22344a")
    fig.text(.077,.087,"按 Z 格与层段重叠厚度汇总概率，并乘以同一日总次数估计。",fontsize=13,color="#3e5269")
    fig.text(.077,.033,"单孔水平投影，反映参考高度层段，不能核定实际震源岩性。",fontsize=11,color="#536579")
    fig.savefig(HERE/"参考层段分配.png",dpi=165,facecolor="white")
    plt.close(fig)


def main():
    layers = load_layers()
    dataset = pack()
    event_table = pd.read_csv(EVENTS, dtype={"event_id":str})
    strict = pd.read_csv(EVAL_LOCK, dtype={"event_id":str}).query("cohort == 'common'")[["event_id","date"]]
    observed_events = event_set(event_table, dataset["dates"], strict)
    history = hist_event_set(event_table)
    summary = {"days":len(dataset["dates"]),"observed_total":len(observed_events),
               "mu_total":float(dataset["mu"].sum()),"reference_levels":"170 L06–L20 + unknown",
               "training_events":len(history),"z_shift_sensitivity":{}}
    for offset in (0,-5,5):
        values, result, assignments, daily = assess(dataset,layers,observed_events,history,offset)
        if offset == 0:
            summary["main"] = values
            summary["layers"] = result[["layer","lithology","observed","expected_reference","expected_corrected","expected_static"]].to_dict("records")
            result.to_csv(HERE/"layer_totals.csv",index=False,encoding="utf-8-sig")
            assignments.to_csv(HERE/"event_layer_assignments.csv",index=False,encoding="utf-8-sig")
            daily.to_csv(HERE/"daily_layer_expectations.csv",index=False,encoding="utf-8-sig")
            draw(result, values)
        else:
            summary["z_shift_sensitivity"][str(offset)] = values
    (HERE/"strata_summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()


