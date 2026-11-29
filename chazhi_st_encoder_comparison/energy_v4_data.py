"""Shared chronological inputs for the paired two-band/four-band experiment."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from external_1208_data import VIEW_AXES, load_external
from replay_data import POSITIONS, ROOT, VIEWS, load_replay, read_rows, replay_protocol
from replay_v3_data import prior, replay_1208
from mining_features import build as build_mining_history
from triview_joint_field import GridGeometry
from vertical_mining_ablation import borehole170_proxy
from vertical_projection_baseline import domain_edges


VERSION = ROOT / "results/paired_v4_energy_groups"
MIN_SCALE = 1e-6
ARMS = ("two_band", "four_band")
SLOTS = {"two_band": ("AB", None, "CD", None), "four_band": ("A", "B", "C", "D")}


def group_arm(name):
    aliases = {"two": "two_band", "four": "four_band", "ab_cd": "two_band", "abcd": "four_band"}
    arm = aliases.get(name, name)
    if arm not in ARMS:
        raise ValueError(f"Unknown energy-group arm {name!r}")
    return arm


class EnergyProjections:
    """Keep exact daily ABCD integer counts sparsely; fit on training-history cells."""

    def __init__(self, events, shape, fit_days):
        self.shapes = {view: tuple(shape[axis] for axis in pair) for view, pair in VIEW_AXES.items()}
        self.counts = {view: {} for view in VIEWS}
        self.fit_days = tuple(fit_days)
        for day, (coords, bands) in events.items():
            for view, (vertical, horizontal) in VIEW_AXES.items():
                flat = np.ravel_multi_index((bands, coords[:, vertical], coords[:, horizontal]),
                                            (4, *self.shapes[view]))
                self.counts[view][day] = np.unique(flat, return_counts=True)
        self.fit = {arm: {view: self.fit_view(view, arm) for view in VIEWS} for arm in ARMS}

    def sparse(self, view, source, arm):
        index, counts = self.counts[view][source]
        if arm == "four_band":
            return index, counts
        size = int(np.prod(self.shapes[view]))
        band, cell = np.divmod(index, size)
        merged, gather = np.unique(2 * (band // 2) * size + cell, return_inverse=True)
        sums = np.zeros(len(merged), dtype=np.int64)
        np.add.at(sums, gather, counts)
        return merged, sums

    def fit_view(self, view, arm):
        size = int(np.prod(self.shapes[view]))
        total = np.zeros(4, dtype=np.float64)
        squares = np.zeros(4, dtype=np.float64)
        events = np.zeros(4, dtype=np.int64)
        for day in self.fit_days:
            index, counts = self.sparse(view, day, arm)
            band = index // size
            signal = np.log1p(counts.astype(np.float64))
            total += np.bincount(band, weights=signal, minlength=4)
            squares += np.bincount(band, weights=signal * signal, minlength=4)
            np.add.at(events, band, counts)
        samples = len(self.fit_days) * size
        mean = total / samples
        std = np.sqrt(np.maximum(0., squares / samples - mean**2))
        scale = np.where(std > 0., np.maximum(MIN_SCALE, std), 1.)
        return mean, std, scale, events

    def normalization_audit(self):
        return {
            "rule": "separate arm/view/slot population moments over cells of unique training-positive target D-9..D-1 source days",
            "minimum_scale": MIN_SCALE,
            "fit_history_days": list(self.fit_days),
            "fit_history_day_count": len(self.fit_days),
            "slots": SLOTS,
            "arms": {arm: {view: dict(mean=mean.tolist(), std=std.tolist(), scale=scale.tolist(), events=events.tolist(),
                                      cells_per_slot=len(self.fit_days) * int(np.prod(self.shapes[view])))
                           for view, (mean, std, scale, events) in self.fit[arm].items()}
                     for arm in ARMS},
        }

    def raw(self, sources):
        """Return the untransformed four-band integer projections, on requested dates."""
        views = {}
        for view, shape in self.shapes.items():
            output = np.zeros((len(sources), 4, *shape), dtype=np.int32)
            for frame, day in zip(output, sources, strict=True):
                index, counts = self.counts[view][day]
                frame.ravel()[index] = counts
            views[view] = output
        return views

    def projection(self, sources, arm):
        arm = group_arm(arm)
        views = {}
        for view, shape in self.shapes.items():
            size = int(np.prod(shape))
            mean, _, scale, _ = self.fit[arm][view]
            output = np.empty((len(sources), 4, *shape), dtype=np.float16)
            output[:] = (-mean / scale).astype(np.float16)[None, :, None, None]
            for frame, day in zip(output, sources, strict=True):
                index, counts = self.sparse(view, day, arm)
                band = index // size
                standard = (np.log1p(counts.astype(np.float64)) - mean[band]) / scale[band]
                if np.any(np.abs(standard) > np.finfo(np.float16).max):
                    raise ValueError(f"Unsupported FP16 range for {arm}/{view}/{day}")
                frame.ravel()[index] = standard
            views[view] = output
        return views


def native_mining(dates, config, geo):
    """Build native-resolution mining planes only for the requested origin dates."""
    lookup = {day: i for i, day in enumerate(dates)}
    summaries, _, _ = build_mining_history(dates, np.flatnonzero(dates <= config["splits"]["train_end"]))
    positions = {r["source_day"]: r for r in read_rows(POSITIONS)}
    x = (geo.x_edges[:-1] + geo.x_edges[1:]) / 2
    y = (geo.y_edges[:-1] + geo.y_edges[1:]) / 2
    nz, ny, nx = geo.shape

    def project(targets):
        count = len(targets)
        xy = np.empty((count, 15, ny, nx), dtype=np.float16)
        xz = np.empty((count, 15, 1, nx), dtype=np.float16)
        yz = np.empty((count, 15, 1, ny), dtype=np.float16)
        for i, day in enumerate(targets):
            current = lookup[day]
            plane = np.zeros((15, ny, nx), dtype=np.float32)
            plane[5:] = summaries[current, :, None, None]
            position = positions.get(dates[current - 2], {}) if current >= 2 else {}
            if (position.get("chainage_status") == "reported_valid"
                    and position.get("interpolated", "0") not in ("1", "true")):
                dx = (x - float(position["face_u_m"])) / 80
                mid = (float(position["v_min_m"]) + float(position["v_max_m"])) / 2
                dy = (y - mid) / 80
                plane[0], plane[1], plane[2], plane[3], plane[4] = dx, np.abs(dx), dy[:, None], np.abs(dy[:, None]), 1.
            xy[i] = plane
            xz[i, :, 0] = plane.mean(axis=1)
            yz[i, :, 0] = plane.mean(axis=2)
        return dict(xy=xy, xz=np.broadcast_to(xz, (count, 15, nz, nx)),
                    yz=np.broadcast_to(yz, (count, 15, nz, ny)))

    return project


def site_6306(grid_m):
    data = load_replay()
    days = {split: tuple(data.dates[index]) for split, index in data.days.items()}
    config, x, y, z = domain_edges()
    lookup = {day: i for i, day in enumerate(data.dates)}
    issued = tuple(d for d in data.dates if d >= config["splits"]["evaluation_start"])
    eligibility = []
    for day in issued:
        history = prior(day, 9, 1)
        mining = prior(day, 8, 2)
        eligibility.append(dict(date=day, issued=1, history_first=history[0], history_last=history[-1],
                                mining_first=mining[0], mining_last=mining[-1],
                                history_with_catalog_records=sum(bool(data.events[lookup[d]]) for d in history),
                                missing_history="", missing_mining=""))
    if grid_m == 5:
        geo = GridGeometry(x, y, z)
        geological = borehole170_proxy(geo.z_edges, np.array([0., 1.]))[:, :, 0]
        condition = native_mining(data.dates, config, geo)
    else:
        geo, geological = data.geometry, data.geology
        planes = data.mining

        def condition(targets):
            indices = [lookup[day] for day in targets]
            return {view: arr[indices] for view, arr in planes.items()}

    event_data = {}
    xyz_edges = (geo.x_edges, geo.y_edges, geo.z_edges)
    for day, rows in zip(data.dates, data.events, strict=True):
        bands = np.array([r.band for r in rows], dtype=np.intp)
        if grid_m == 5:
            xyz = np.asarray([r.xyz for r in rows], dtype=np.float64).reshape(-1, 3)
            indices = [np.minimum(np.searchsorted(edges, xyz[:, i], side="right") - 1, len(edges) - 2)
                       for i, edges in enumerate(xyz_edges)]
            cells = np.column_stack(indices[::-1])
        else:
            cells = np.asarray([r.cell for r in rows], dtype=np.intp).reshape(-1, 3)
        event_data[day] = cells, bands

    audit = replay_protocol(data)
    audit.update(grid_edges_m={axis: getattr(geo, f"{axis}_edges").tolist() for axis in "xyz"},
                 grid_shape_zyx=list(geo.shape), grid_stride_over_native=1 if grid_m == 5 else 3,
                 domain_volume_m3=float(geo.volume.sum(dtype=np.float64)),
                 forecast_calendar_days=len(eligibility), forecasts_eligible_by_pre_origin_only=len(issued),
                 coverage_proxy="Number of days in D-9 through D-1 with any catalog event; no independent coverage telemetry")

    def targets(day):
        cells, bands = event_data[day]
        return cells[bands >= 2]

    study = SimpleNamespace(site="6306", geo=geo, dates=days, issue_dates=issued, eligibility=eligibility,
                            geology=geological, mining=condition, targets=targets, audit=audit,
                            batch_size=1 if grid_m == 5 else 8, mining_channels=15)
    return study, event_data


def load_energy_study(site, grid_m=15):
    """Load identical event queues for both arms, with ABCD-preserving projections."""
    if grid_m not in (5, 15) or site not in ("1208", "6306") or (site == "1208" and grid_m != 15):
        raise ValueError("Study grids are 1208/15 m, 6306/15 m, or 6306/5 m")
    if site == "1208":
        study = replay_1208()
        data, _, _ = load_external()
        event_data = {d: (e.zyx // 3, e.bands.astype(np.intp)) for d, e in data.catalog_days.items()}
    else:
        study, event_data = site_6306(grid_m)
    history_days = sorted({source for day in study.dates["train"] for source in prior(day, 9, 1)})
    projections = EnergyProjections(event_data, study.geo.shape, history_days)
    study.projection = projections.projection
    study.raw_counts = projections.raw
    study.abcd_events = event_data.__getitem__
    study.events = lambda day: (event_data[day][0], (event_data[day][1] >= 2).astype(np.intp))
    study.grid_m = grid_m
    study.normalization = projections.normalization_audit()
    study.audit.update(grid_m=grid_m, energy_normalization=study.normalization,
                       event_history="D-9 through D-1; integer ABCD counts projected, grouped before log1p and separately standardized")
    return study
