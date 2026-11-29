"""One issue date, ten observed daily frames, three future calendar-day labels."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from risk_6306_multiscale._engine._compat._frozen._snapshot import features
from risk_6306_multiscale._engine._compat._frozen._snapshot._legacy._vendor import data as source
from risk_6306_multiscale._engine._compat.metrics import physical_weights

HISTORY, HORIZON = 10, 3
PERIODS = {"A": ("2023-01-01", "2023-06-30"), "B": ("2023-07-01", "2024-01-17")}


@dataclass
class Fold:
    train: np.ndarray
    daily: np.ndarray
    primary: np.ndarray


def split(dates, start, end):
    dates = pd.DatetimeIndex(dates)
    if not dates.equals(pd.date_range(dates[0], dates[-1], freq="D")):
        raise ValueError("Expected a continuous, sorted calendar")
    first, last = dates.get_loc(start), dates.get_loc(end)
    train = np.arange(first - HORIZON, HISTORY, -HORIZON)[::-1]
    days = np.arange(first, last - HORIZON + 2)
    if not len(train) or not len(days) or train[-1] + HORIZON > first:
        raise ValueError("Insufficient complete pre-cutoff windows")
    return Fold(train, days, days[::HORIZON])


def load(project):
    rotated = project / "output_6306_rotated_v1/session_20261101_083443_739680"
    ctx = source.load_source(project, rotated)
    audit = pd.read_csv(project / "input_6306_levels/daily_audit.csv")
    np.testing.assert_array_equal(audit.date, ctx["arr"]["dates"])
    np.testing.assert_array_equal(audit.n_high, ctx["arr"]["event_counts"][:, 1].sum((1, 2)))
    if (audit.n_events < audit.n_high).any() or audit.n_events.isna().any():
        raise ValueError("Invalid daily catalogue counts")
    reports, _, hashes, _ = features.load_reports(project / "risk_6306_mining/source/reports_raw.csv")
    aux, lineage = features.build_aux(reports, ctx["arr"])
    delta = pd.to_datetime(lineage.frame_date) - pd.to_datetime(lineage.report_date)
    if not delta.eq(pd.Timedelta(days=1)).all():
        raise ValueError("Engineering frame/report lag changed")
    ctx["fingerprints"].update(hashes)
    return ctx, aux, audit


def prepare(ctx, aux, fold):
    # bins=4 is required only by the historical preprocessing API. Its intraday
    # labels are discarded; no old T labels or clock inputs reach this model.
    old = source.prepare_stage(ctx, fold.train, bins=4, z_bins=16)
    stage = features.attach(old, aux, fold.train)
    arr, events = ctx["arr"], ctx["events"].copy()
    ze = np.asarray(stage["audit"]["z_edges"])
    events["z_bin"] = np.searchsorted(ze, events.z, side="right").clip(1, len(ze)-1)-1
    events["clipped_z"] = (events.z < ze[0]) | (events.z > ze[-1])
    area = np.asarray(stage["area"], float)
    volume = physical_weights(area, ze, np.arange(4))[1]
    shape = (len(arr["dates"]), *volume.shape)
    # Two integer daily grids. A training/inference batch selects only the
    # relevant dates. Multiple events in the same voxel remain multiple counts.
    def counts(frame):
        grid = np.zeros(shape, np.int32)
        np.add.at(grid, tuple(frame[k].to_numpy(int) for k in
                              ("day_index", "z_bin", "y_index", "x_index")), 1)
        return grid

    high_events = events.loc[events.energy_J >= 1e5].copy()
    high = counts(high_events)
    np.testing.assert_array_equal(high.sum(1), arr["event_counts"][:, 1])
    return stage["views"], high, counts(events), volume, high_events, {
        "z_edges": ze.tolist(), "x_edges": arr["x_edges"].tolist(),
        "y_edges": arr["y_edges"].tolist(), "cell_area_m2": area.tolist(),
        "scales": stage["audit"]["scales"],
        "advance_scale": stage["audit"]["engineering"]["advance_scale"],
        "history_fit_end": stage["audit"]["fit_history_end"],
        "latest_report": "issue date minus two calendar days",
        "z_policy": "clip to training bounds; count retained",
    }


def target(days, ids, horizon=HORIZON):
    return days[np.asarray(ids)[:, None] + np.arange(horizon)]


def activity_probabilities(daily_counts, high_counts, fold):
    past = np.r_[0, np.cumsum(daily_counts, dtype=np.float64)]
    def x(ids):
        return np.log1p(past[ids] - past[ids - HISTORY])[:, None]
    probs = {}
    for horizon in range(1, HORIZON+1):
        y = target(high_counts, fold.train, horizon).sum(1) > 0
        prior = float(y.mean())
        if np.unique(y).size < 2:
            raise ValueError(f"Only one outcome class among {horizon}-day training windows")
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1, tol=1e-11, max_iter=1000))
        model.fit(x(fold.train), y)
        probs[horizon] = (prior, model.predict_proba(x(fold.daily))[:, 1])
    return probs
