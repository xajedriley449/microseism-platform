"""Compare fixed high-threshold input ablations and render honest spatial maps."""
from pathlib import Path
import numpy as np
import pandas as pd

from common import metrics, baselines, alarm_weights, digest, save_json
from run_6306_levels import select_period
from review_6306_thesis import coverage_curves, paired_bootstrap
from finish_6306 import verify_run, run_name, read_json, require

LABELS = {"all": "Count + energy", "count": "Count input only", "energy": "Energy input only",
          "history_count": "Recent count baseline", "history_energy": "Recent energy baseline"}
BUDGETS = (5, 10, 20)


def rank_map(a):
    """Tied values share a midrank; a constant map is 0.5 everywhere."""
    a = np.asarray(a)
    require(np.isfinite(a).all(), "Nonfinite map")
    _, inverse, counts = np.unique(a.ravel(), return_inverse=True, return_counts=True)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    ranks = (starts+(counts-1)/2)/max(a.size-1, 1)
    return ranks[inverse].reshape(a.shape)


def case_indices(target):
    """All positive dates + first/middle/last negative date. No score-based selection."""
    positive = np.asarray(target).any((1, 2))
    chosen = {int(i): "all_high_event_days" for i in np.flatnonzero(positive)}
    negative = np.flatnonzero(~positive)
    if len(negative):
        for i in negative[[0, len(negative)//2, len(negative)-1]]:
            chosen[int(i)] = "calendar_selected_no_high_event_day"
    return sorted(chosen.items())


def same_metric(actual, old, where):
    for key in ("days", "events", "positive_cells", "cell_average_precision", "brier", "log_loss"):
        if key not in actual:
            continue
        if actual[key] is None:
            require(old.get(key) is None, f"Stored metric mismatch: {where}/{key}")
        else:
            require(old.get(key) is not None and np.isclose(actual[key], old[key], rtol=1e-7, atol=1e-10),
                    f"Stored metric mismatch: {where}/{key}")
    for b in BUDGETS:
        for key in ("event_recall", "mean_alarm_area"):
            x, y = actual[f"top{b}"][key], old[f"top{b}"][key]
            require((x is None and y is None) or (x is not None and y is not None and np.isclose(x, y)),
                    f"Stored coverage mismatch: {where}/{b}/{key}")


def plot_case(out, period, date, reason, maps, events, counts, xe, ye):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Rectangle
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)
    titles = [("history_count", False), ("history_energy", False), ("all", False),
              ("count", True), ("energy", True), ("all", True)]
    xx, yy = xe-xe[0], ye-ye[0]
    for ax, (method, probability) in zip(axes.ravel(), titles):
        a = maps[method]
        if probability:
            im = ax.pcolormesh(xx, yy, np.maximum(a, 1e-7), shading="flat", cmap="magma",
                               norm=LogNorm(vmin=1e-7, vmax=1))
            fig.colorbar(im, ax=ax, label="Probability estimate; uncalibrated (log colors)", shrink=.78)
        else:
            im = ax.pcolormesh(xx, yy, rank_map(a), shading="flat", cmap="magma", vmin=0, vmax=1)
            fig.colorbar(im, ax=ax, label="Within-day midrank; NOT probability", shrink=.78)
        weights = alarm_weights(a, .10)
        for iy, ix in zip(*np.nonzero(weights)):
            ax.add_patch(Rectangle((xx[ix], yy[iy]), xx[ix+1]-xx[ix], yy[iy+1]-yy[iy],
                         fill=False, edgecolor="#25cbd3", linewidth=.65,
                         linestyle="-" if weights[iy, ix] == 1 else ":"))
        if len(events):
            ax.scatter(events.x-xe[0], events.y-ye[0], marker="*", s=110,
                       facecolors="none", edgecolors="#34ee34", linewidths=1.3)
        hits = float((weights*counts).sum())
        ax.set(title=f"{LABELS[method]} | hits {hits:.2f}/{int(counts.sum())} @10%",
               xlabel="X offset (m)", ylabel="Y offset (m)", aspect="equal",
               xlim=(xx[0], xx[-1]), ylim=(yy[0], yy[-1]))
    fig.suptitle(f"{period} | {date} | E >= 100,000 J | seed42 | next-day historical backtest\n"
                 f"{reason}; origin X={xe[0]:.2f}, Y={ye[0]:.2f}\n"
                 "Green stars: observed event coordinates; cyan cells: 10% budget; dotted: fractional tie allocation",
                 fontsize=11)
    stem = out/f"{period}_{date}_ge1e5"
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def build_report(runs, session, out, ctx, seeds=(42,)):
    out, runs, session = Path(out), Path(runs), Path(session)
    require(not out.exists(), f"Report directory exists: {out}")
    arr, cfg = ctx["arr"], ctx["cfg"]
    g = int(np.prod(arr["target"].shape[-2:]))
    rows, daily_rows, curve_rows, sources, cache = [], [], [], {}, {}
    single = dict(arr, target=arr["target"][:, 1], event_counts=arr["event_counts"][:, 1])
    for period in ("A", "B"):
        ti, ei = select_period(ctx["samples"], period)
        dates, y, n = arr["dates"][ei], single["target"][ei], single["event_counts"][ei]
        maps = {(name, -1): value[0] for name, value in baselines(single, ei, ti, cfg["seq_len"]).items()
                if name in ("history_count", "history_energy")}
        for seed in seeds:
            for mode in ("all", "count", "energy"):
                folder = (runs if mode == "all" else session)/run_name(period, mode, seed)
                p, hashes = verify_run(folder, period, mode, seed, ctx)
                actual = metrics(p, y, n, True)
                same_metric(actual, read_json(folder/"evaluation/summary.json")["ge1e5"]["convlstm"], str(folder))
                sources[str(folder.resolve())] = hashes
                maps[(mode, seed)] = p
        cache[period] = dict(dates=dates, y=y, n=n, maps=maps, curves={})
        for (method, seed), p in maps.items():
            m = metrics(p, y, n, seed != -1)
            curves = coverage_curves(p, n)
            cache[period]["curves"][(method, seed)] = curves
            row = dict(period=period, method=method, seed=seed, days=len(dates), events=int(n.sum()),
                       positive_days=int(y.any((1, 2)).sum()), AP=m["cell_average_precision"],
                       brier=m.get("brier"), log_loss=m.get("log_loss"))
            for b in BUDGETS:
                k = int(np.floor(g*b/100))
                row.update({f"hits_{b}": float(curves[:, k].sum()),
                            f"recall_{b}": m[f"top{b}"]["event_recall"], f"actual_area_{b}": k/g})
            rows.append(row)
            for j, date in enumerate(dates):
                daily_rows.append(dict(period=period, date=str(date), method=method, seed=seed,
                    events=int(n[j].sum()), mean_score=float(p[j].mean()), max_score=float(p[j].max()),
                    **{f"hits_{b}": float(curves[j, int(np.floor(g*b/100))]) for b in BUDGETS}))
            for k, hits in enumerate(curves.sum(0)):
                curve_rows.append(dict(period=period, method=method, seed=seed, cells=k, area=k/g,
                    events=int(n.sum()), hits=float(hits), recall=float(hits/n.sum()) if n.sum() else None))
    # Combine event counts and hits only. Scores/AP are NOT pooled across differently fitted A/B models.
    for key in cache["A"]["maps"]:
        a, b = [next(r for r in rows if r["period"] == period and (r["method"], r["seed"]) == key)
                for period in ("A", "B")]
        total = a["events"]+b["events"]
        combined = dict(period="A+B", method=key[0], seed=key[1], days=a["days"]+b["days"],
                        positive_days=a["positive_days"]+b["positive_days"], events=total,
                        AP=None, brier=None, log_loss=None)
        for budget in BUDGETS:
            hits = a[f"hits_{budget}"]+b[f"hits_{budget}"]
            combined.update({f"hits_{budget}": hits, f"recall_{budget}": hits/total if total else None,
                             f"actual_area_{budget}": int(np.floor(g*budget/100))/g})
        rows.append(combined)
        hits = cache["A"]["curves"][key].sum(0)+cache["B"]["curves"][key].sum(0)
        for k, hit in enumerate(hits):
            curve_rows.append(dict(period="A+B", method=key[0], seed=key[1], cells=k, area=k/g,
                events=total, hits=float(hit), recall=float(hit/total) if total else None))
    differences = []
    for seed in seeds:
        for comparator in ("count", "energy", "history_energy"):
            base_seed = -1 if comparator == "history_energy" else seed
            for budget in BUDGETS:
                k = int(np.floor(g*budget/100))
                parts = [(v["dates"], v["curves"][("all", seed)][:, k]-v["curves"][(comparator, base_seed)][:, k],
                          v["n"].sum((1, 2))) for v in cache.values()]
                for block in (7, 14, 28):
                    result = paired_bootstrap(parts, block, 2000, 20261031)
                    differences.append(dict(seed=seed, contrast=f"all minus {comparator}",
                        nominal_budget=budget/100, block_days=block, **result))
    out.mkdir(parents=True)
    (out/"cases").mkdir()
    pd.DataFrame(rows).to_csv(out/"metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(daily_rows).to_csv(out/"daily_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(curve_rows).to_csv(out/"coverage_curves.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(differences).to_csv(out/"paired_differences.csv", index=False, encoding="utf-8-sig")
    case_rows, cells, observed = [], [], []
    xe, ye = arr["x_edges"], arr["y_edges"]
    xc, yc = (xe[:-1]+xe[1:])/2, (ye[:-1]+ye[1:])/2
    for period, v in cache.items():
        for j, reason in case_indices(v["y"]):
            date = str(v["dates"][j])
            maps = {method: p[j] for (method, seed), p in v["maps"].items() if seed in (-1, 42)}
            e = ctx["events"][(ctx["events"].date == date) & (ctx["events"].energy_J >= 1e5)]
            require(len(e) == int(v["n"][j].sum()), f"Case event coordinates do not match targets: {date}")
            plot_case(out/"cases", period, date, reason, maps, e, v["n"][j], xe, ye)
            case_rows.append(dict(period=period, date=date, reason=reason, high_events=len(e),
                                  figure=f"cases/{period}_{date}_ge1e5.png", seed=42))
            for r in e.itertuples(index=False):
                observed.append(dict(period=period, date=date, event_id=r.event_id, x=r.x, y=r.y, energy_J=r.energy_J))
            for method, p in maps.items():
                ranks, weights = rank_map(p), alarm_weights(p, .10)
                for iy, ix in np.ndindex(p.shape):
                    cells.append(dict(period=period, date=date, method=method, iy=iy, ix=ix,
                        x_center=xc[ix], y_center=yc[iy], raw_score=float(p[iy, ix]),
                        within_day_midrank=float(ranks[iy, ix]), weight_top10=float(weights[iy, ix]),
                        target_high_events=int(v["n"][j, iy, ix])))
    pd.DataFrame(case_rows).to_csv(out/"case_index.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cells).to_csv(out/"case_grid_values.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(observed, columns=["period", "date", "event_id", "x", "y", "energy_J"]).to_csv(
        out/"case_observed_events.csv", index=False, encoding="utf-8-sig")
    plot_summary(out, pd.DataFrame(rows), pd.DataFrame(curve_rows), seeds)
    save_json(out/"provenance.json", dict(data_identity=ctx["identity"], core_code=ctx["code_identity"],
        source_hashes=ctx["source_hashes"], runs=sources, protocol_sha256=digest(session/"protocol.json"),
        report_code_sha256=digest(Path(__file__)), seeds=list(seeds), case_seed=42,
        prediction_verification="dates, targets, counts, grids, training settings/scales and saved metrics matched"))
    lines = ["# 6306 高能事件输入融合补充实验", "",
             f"种子：{list(seeds)}。目标：未来一个自然日 E>=100000 J 事件的空间单元占据。", "",
             "## 结果", "", "|期间|输入/方法|种子|事件数|AP|10%覆盖（主）|5%覆盖（补充）|",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        ap = "—" if r["AP"] is None else f'{r["AP"]:.6f}'
        lines.append(f'|{r["period"]}|{LABELS[r["method"]]}|{r["seed"]}|{r["events"]}|{ap}|'
                     f'{r["hits_10"]:.2f}/{r["events"]}|{r["hits_5"]:.2f}/{r["events"]}|')
    lines += ["", "## 阅读和论文口径", "",
        "- 本实验只改变输入通道。energy仍有低能/高能两个通道；all有三个，count有一个。输入通道数导致参数量略有不同，属于实用输入消融，不能声称严格等参数实验。",
        "- 10%是原定主要面积预算。5%、20%及完整曲线作补充，不从曲线反选最有利阈值。面积针对固定评价矩形，尚非核验后的工作面边界。",
        "- A+B仅相加事件数和命中数；AP保留分期结果。不同种子不是新增独立事件，不能将事件数乘种子数。",
        "- paired_differences.csv比较all与仅频次、仅能量和近期能量基线。14日为主块长，7/28日作敏感性分析；区间按给定拟合与目录重采样，不是外部验证，也未校正多重比较。",
        "- 若差异跨0、随期间变号或随种子波动，应报告没有稳定融合增益；不自动加网络、换阈值或延长训练寻找好结果。",
        "- 所有高能日期均作图，另取每期首/中/末无高能日期。星号为原始真实坐标，未来事件只用于事后核验。所有案例固定seed42。",
        "- 上排为日内相对排名，颜色不代表跨日风险高低；下排为原始未校准概率估计，所有日期固定1e-7至1的对数色标。0仅为显示映射至下限，原始数值见case_grid_values.csv。",
        "- 青色格按10%面积预算绘制，点线为分数并列时的分配权重；不是把期望覆盖说成确定报警。高能为空的日子仍画图并计入评价。",
        "- 每日固定面积筛选衡量空间排序，并未验证哪天应报警。不能以9/9覆盖写成100%准确率或工程预警成功。",
        "- unknown空目录日仍为exploratory。能量单位、爆破/人工事件、停机日志与工作面边界须由现场资料核对；不自动填写资料。",
        "", "## 文件", "", "metrics.csv / daily_metrics.csv / coverage_curves.csv / paired_differences.csv：量化结果。",
        "case_index.csv / cases/*.png、*.pdf：全部高能案例和固定规则无高能日。",
        "case_grid_values.csv / case_observed_events.csv：原始预测值、排名、面积权重和真实坐标。",
        "provenance.json / completed.json：数据、代码、原始训练结果来源及完成状态。"]
    (out/"REPORT.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    save_json(out/"completed.json", dict(status="verified_postprocessing_complete", seeds=list(seeds),
        compared_network_fits=6*len(seeds), added_fits=4*len(seeds), cases=len(case_rows),
        calibration="unverified", inference_scope="retrospective spatial ranking"))


def plot_summary(out, frame, curves, seeds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(all="#a81f39", count="#386cb0", energy="#1b9e77", history_count="#777777", history_energy="#cc8800")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for ax, period in zip(axes, ("A", "B", "A+B")):
        f = curves[curves.period.eq(period)]
        for method in LABELS:
            sub = f[f.method.eq(method)]
            # Average performance curves across seeds, NOT predictions or events.
            avg = sub.groupby("area").recall.mean()
            ax.plot(avg.index, avg.values, label=LABELS[method], color=colors[method])
        ax.axvline(.10, color="black", linestyle=":", linewidth=.8)
        ax.set(title=period, xlabel="Fraction of evaluation rectangle", ylabel="High-event coverage",
               xlim=(0, 1), ylim=(0, 1.03))
        ax.grid(alpha=.2)
    axes[-1].legend(fontsize=7, loc="lower right")
    fig.suptitle("E >= 100,000 J | full coverage curves | seed-mean performance")
    fig.savefig(out/"coverage.png", dpi=180); fig.savefig(out/"coverage.pdf"); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for j, method in enumerate(LABELS):
        for i, period in enumerate(("A", "B")):
            sub = frame[frame.period.eq(period) & frame.method.eq(method)]
            vals = pd.to_numeric(sub.AP, errors="coerce").dropna().to_numpy()
            if len(vals):
                ax.scatter(np.full(len(vals), i)+(j-2)*.12, vals, color=colors[method],
                           label=LABELS[method] if i == 0 else None, s=30)
    ax.set(xticks=[0, 1], xticklabels=["A", "B"], ylabel="Average precision (AP)",
           title="Each point is one seed; baselines have one value")
    ax.legend(fontsize=8); ax.grid(axis="y", alpha=.2)
    fig.savefig(out/"average_precision.png", dpi=180); fig.savefig(out/"average_precision.pdf"); plt.close(fig)
