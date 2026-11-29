"""Window ranking, physical-volume coverage, lead-day attribution and saved maps."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from risk_6306_multiscale._engine._compat.metrics import budget_weights, normalized
from .data import HISTORY, HORIZON, target

BUDGET = .05


def probability(count):
    return -np.expm1(-np.asarray(count, dtype=np.float64))


def ap(y, p):
    return float(average_precision_score(y, p)) if np.any(y) else np.nan


def temporal_rows(fold, dates, daily_high, rates, baselines):
    rows = []
    main = set(fold.primary)
    for h in range(1, HORIZON+1):
        prior, activity = baselines[h]
        counts = target(daily_high, fold.daily, h).sum(1)
        for method, ps in [("network", probability(rates[:, :h].sum(1))),
                           ("train_prior", np.full(len(counts), prior)), ("recent10_logistic", activity)]:
            for i, count, p in zip(fold.daily, counts, ps):
                rows.append((str(dates[i]), str(dates[i+h-1]), i in main, h, method, int(count), float(p),
                             float(rates[i-fold.daily[0], :h].sum()) if method == "network" else np.nan))
    return pd.DataFrame(rows, columns=["issue", "end", "primary", "horizon_days", "method", "events", "probability", "predicted_count"])


def score_temporal(rows):
    result = []
    for cohort, subset in [("nonoverlap_3d_origins", rows[rows.primary]), ("daily_rolling", rows)]:
        for (h, method), block in subset.groupby(["horizon_days", "method"]):
            y = block.events.to_numpy() > 0
            p = block.probability.to_numpy()
            result.append(dict(cohort=cohort, horizon_days=h, method=method, windows=len(y),
                               positive_windows=int(y.sum()), prevalence=y.mean(), average_precision=ap(y, p),
                               brier=np.mean((p-y)**2), mean_probability=p.mean()))
    return pd.DataFrame(result)


def spatial_events(fold, dates, field, high, all_counts, volume, catalog):
    tr_days = (fold.train[:, None]+np.arange(HORIZON)).ravel()
    training = high[tr_days].sum(0, dtype=np.float64)
    prior = normalized(training + normalized(volume))
    events = []
    for i in fold.primary:
        selected = catalog[catalog.day_index.between(i, i+2)]
        f = field[i-fold.daily[0]].astype(np.float64)
        xyz = f.sum(0)
        recent = all_counts[i-HISTORY:i].sum(0) + prior
        weights = {name: budget_weights(grid, volume, (BUDGET,))[BUDGET] for name, grid in
                   [("network", xyz), ("recent10_hotspot", recent), ("train_spatial", prior)]} if len(selected) else {}
        td = normalized(f.sum((1, 2, 3)))
        best = td == td.max()
        for e in selected.itertuples():
            j = int(e.day_index-i)
            ix = (int(e.z_bin), int(e.y_index), int(e.x_index))
            p_t_xyz = float(f[(j, *ix)] / max(xyz[ix], 1e-30))
            row = dict(event_id=e.event_id, issue=str(dates[i]), event_date=str(dates[e.day_index]),
                       lead_day=j+1, energy_J=e.energy_J, z_bin=ix[0], y_bin=ix[1], x_bin=ix[2],
                       z_clipped=bool(e.clipped_z), day_probability_given_event=td[j],
                       day_nll=-np.log(max(td[j], 1e-12)), day_nll_given_xyz=-np.log(max(p_t_xyz, 1e-12)),
                       day_top1_expected=best[j]/best.sum(), uniform_day_nll=np.log(3.),
                       uniform_top1_expected=1/3)
            row.update({k+"_hit5": w[ix] for k, w in weights.items()})
            events.append(row)
    frame = pd.DataFrame(events)
    expected = int(target(high.sum((1, 2, 3)), fold.primary).sum())
    if len(frame) != expected or (expected and not frame.event_id.is_unique):
        raise ValueError("Nonoverlapping origin/event accounting failed")
    return frame


def summaries(events):
    if events.empty:
        return pd.DataFrame([{"unique_events": 0}])
    names = ["network_hit5", "recent10_hotspot_hit5", "train_spatial_hit5", "day_top1_expected",
             "uniform_top1_expected", "day_nll", "uniform_day_nll", "day_nll_given_xyz"]
    return pd.DataFrame([{"unique_events": len(events), **events[names].mean().to_dict()}])


def save_maps(folder, dates, origins, fields, high, geometry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Ensemble projections only; three daily 3D grids for every issue remain in fields_ensemble.npy.
    maps = {k: fields.sum(axes) for k, axes in
            {"xy": (1, 2), "xz": (1, 3), "yz": (1, 4), "tx": (2, 3), "ty": (2, 4), "tz": (3, 4)}.items()}
    np.savez_compressed(folder/"projections.npz", issue=np.asarray(dates[origins], dtype=str),
                        lead_day=[1, 2, 3], x_edges=geometry["x_edges"], y_edges=geometry["y_edges"],
                        z_edges=geometry["z_edges"], cell_area_m2=geometry["cell_area_m2"], **maps)
    x, y = np.asarray(geometry["x_edges"]), np.asarray(geometry["y_edges"])
    centers = ((x[1:]+x[:-1])/2, (y[1:]+y[:-1])/2)
    cases = folder/"cases"
    cases.mkdir(exist_ok=True)
    for i in origins[::3]:
        truth = high[i:i+3].sum(1)
        if not truth.any():
            continue
        xy = fields[i-origins[0]].sum(1)
        cumulative = xy.sum(0)
        fig, axs = plt.subplots(2, 2, figsize=(8.6, 6), constrained_layout=True)
        for j, (ax, panel, obs) in enumerate(zip(axs.flat, [*xy, cumulative], [*truth, truth.sum(0)])):
            vmax = max(float(xy.max() if j < 3 else cumulative.max()), 1e-12)
            im = ax.pcolormesh(x, y, np.ma.masked_where(np.asarray(geometry["cell_area_m2"])<=0, panel),
                               cmap="inferno", shading="flat", vmin=0, vmax=vmax)
            iy, ix = np.nonzero(obs)
            ax.scatter(centers[0][ix], centers[1][iy], c="cyan", marker="x", s=40)
            ax.set(title=f"Lead day {j+1}" if j < 3 else "Three-day sum",
                   xlabel="Advance X (m)", ylabel="Transverse Y (m)", aspect="equal")
            fig.colorbar(im, ax=ax, label="Expected count")
        fig.suptitle(f"Issued {dates[i]}  |  crosses: observed occupied cells")
        fig.savefig(cases/f"{dates[i]}.png", dpi=130)
        plt.close(fig)
        # Individual panels use their own scale; the exported arrays preserve mass.
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), constrained_layout=True)
        z, time = np.asarray(geometry["z_edges"]), np.array([.5, 1.5, 2.5, 3.5])
        observed = high[i:i+3]
        layouts = [("xy", x, y, (0, 1)), ("xz", x, z, (0, 2)), ("yz", y, z, (0, 3)),
                   ("tx", x, time, (1, 2)), ("ty", y, time, (1, 3)), ("tz", z, time, (2, 3))]
        for ax, (name, horizontal, vertical, reduce_axes) in zip(axes.flat, layouts):
            count = maps[name][i-origins[0]]
            im = ax.pcolormesh(horizontal, vertical, count, cmap="inferno", shading="flat")
            iy, ix = np.nonzero(observed.sum(reduce_axes))
            ax.scatter(((horizontal[:-1]+horizontal[1:])/2)[ix], ((vertical[:-1]+vertical[1:])/2)[iy],
                       c="cyan", marker="x", s=38)
            hlabel, vlabel = {"xy":("X","Y"), "xz":("X","Z"), "yz":("Y","Z"),
                              "tx":("X","T"), "ty":("Y","T"), "tz":("Z","T")}[name]
            ax.set(xlabel=hlabel+" (m)", ylabel="Lead day" if vlabel=="T" else vlabel+" (m)", title=name.upper())
            if vlabel == "T":
                ax.set_yticks([1, 2, 3])
            fig.colorbar(im, ax=ax)
        fig.suptitle(f"Issued {dates[i]} | expected counts, panel-specific scale | crosses: observations")
        fig.savefig(cases/f"{dates[i]}_six_views.png", dpi=130)
        plt.close(fig)
