"""Inputs and issue-date eligibility for the two locked 15 m historical replays."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import torch

from external_1208_data import (SOURCE_1208, VIEW_AXES, coarse_geology, input_audit,
                                load_external, projection_frames)
from replay_data import ROOT, VIEWS, load_replay, read_rows, replay_protocol
from spatial_pilot_data import reported_advance
from triview_joint_field import normalized_coordinates


VERSION = ROOT / "results/paired_v3_temporal_volume"


def prior(target, first, last):
    return tuple((date.fromisoformat(target) - timedelta(days=i)).isoformat() for i in range(first, last - 1, -1))


def calendar(start, stop):
    return tuple(np.arange(np.datetime64(start), np.datetime64(stop) + 1).astype(str))


def mine_1208(advances, q95):
    daily = np.array(advances)
    moved = np.flatnonzero(daily > 0)
    stopped = len(daily) - 1 - moved[-1] if moved.size else len(daily)
    totals = np.array([daily[-1], daily[-3:].sum(), daily.sum()])
    scaled = np.log1p(totals) / np.log1p(q95 * np.array([1, 3, 7]))
    return np.array([*scaled, stopped / 7, daily[-2] == 0 and daily[-1] > 0, 1, 1, 1, 1, 1], dtype=np.float32)


def replay_1208():
    data, geo, days = load_external()
    ledger = {r["date"]: r for r in read_rows(SOURCE_1208 / "data/source/daily_catalog.csv")}
    known = {d for d, r in ledger.items() if r["n_cd"] != "" and
             r["catalog_status"] in {"catalog_has_records", "report_confirmed_zero"}}
    advances = {d: values for d, r in ledger.items() if (values := reported_advance(r)) is not None}
    eligibility = []
    issued = []
    for d in calendar(*data.config["splits"]["evaluation"]):
        history, mining = prior(d, 9, 1), prior(d, 8, 2)
        missing_history = [s for s in history if s not in known]
        missing_mining = [s for s in mining if s not in advances]
        eligible = not (missing_history or missing_mining)
        if eligible:
            issued.append(d)
        eligibility.append(dict(date=d, issued=int(eligible), history_first=history[0], history_last=history[-1],
                                mining_first=mining[0], mining_last=mining[-1],
                                history_with_catalog_records=sum(s in ledger and ledger[s]["catalog_status"] == "catalog_has_records" for s in history),
                                missing_history="|".join(missing_history), missing_mining="|".join(missing_mining)))
    if not set(days["evaluation"]).issubset(issued):
        raise ValueError("1208 canonical targets must be included within pre-origin issue eligibility")

    def mining(dates):
        values = np.stack([mine_1208([advances[d][0] for d in prior(day, 8, 2)], data.mining_q95_m) for day in dates])
        for row, day in zip(values, dates, strict=True):
            if day in data.days:
                np.testing.assert_array_equal(row, data.mining(day))
        return values

    def events(source):
        rows = data.catalog_days[source]
        return rows.zyx // 3, (rows.bands >= 2).astype(np.intp)

    audit = input_audit(data, geo, days)
    audit.update(forecast_calendar_days=len(eligibility), forecasts_eligible_by_pre_origin_only=len(issued))
    return SimpleNamespace(site="1208", geo=geo, dates=days, issue_dates=tuple(issued), eligibility=eligibility,
                           geology=coarse_geology(data, geo), projection=lambda sources: projection_frames(data, geo, sources),
                           mining=mining, events=events, targets=lambda d: data.days[d].cd_zyx // 3,
                           audit=audit, batch_size=2, mining_channels=10)


def replay_6306():
    data = load_replay()
    lookup = {d: i for i, d in enumerate(data.dates)}
    days = {split: tuple(data.dates[ids]) for split, ids in data.days.items()}
    issued = tuple(d for d in data.dates if d >= "2023-01-01")
    eligibility = []
    for d in issued:
        history, mining = prior(d, 9, 1), prior(d, 8, 2)
        eligibility.append(dict(date=d, issued=1, history_first=history[0], history_last=history[-1],
                                mining_first=mining[0], mining_last=mining[-1],
                                history_with_catalog_records=sum(bool(data.events[lookup[s]]) for s in history),
                                missing_history="", missing_mining=""))

    def events(source):
        rows = data.events[lookup[source]]
        return (np.asarray([r.cell for r in rows], dtype=np.intp).reshape(-1, 3),
                np.asarray([r.band >= 2 for r in rows], dtype=np.intp))

    audit = replay_protocol(data)
    audit.update(forecast_calendar_days=len(eligibility), forecasts_eligible_by_pre_origin_only=len(issued),
                 coverage_proxy="Number of days in D-9 through D-1 with any catalog event; no independent coverage telemetry")
    return SimpleNamespace(site="6306", geo=data.geometry, dates=days, issue_dates=issued, eligibility=eligibility,
                           geology=data.geology, projection=lambda sources: {v: a[[lookup[d] for d in sources]]
                                                                              for v, a in data.histories.items()},
                           mining=lambda targets: {v: a[[lookup[d] for d in targets]] for v, a in data.mining.items()},
                           events=events, targets=lambda d: [e.cell for e in data.events[lookup[d]] if e.band >= 2],
                           audit=audit, batch_size=8, mining_channels=15)


def load_site(site):
    return replay_1208() if site == "1208" else replay_6306()


class InputBatches:
    def __init__(self, study, dates, device, labels):
        self.device = device
        self.geometry = study.geo
        self.shapes = {v: tuple(study.geo.shape[i] for i in axes) for v, axes in VIEW_AXES.items()}
        windows = {d: prior(d, 9, 1) for d in dates}
        sources = sorted({s for window in windows.values() for s in window})
        offsets = {d: i for i, d in enumerate(sources)}
        self.index = {d: i for i, d in enumerate(dates)}
        self.windows = torch.as_tensor([[offsets[s] for s in windows[d]] for d in dates], device=device)
        self.frames = {v: torch.from_numpy(a).to(device) for v, a in study.projection(sources).items()}
        mining = study.mining(dates)
        if study.site == "1208":
            mining = torch.as_tensor(mining, dtype=torch.float16, device=device)[:, :, None, None]
            self.mining = {v: mining.expand(-1, -1, *self.shapes[v]) for v in VIEWS}
        else:
            self.mining = {v: torch.as_tensor(a, device=device) for v, a in mining.items()}
        self.static = tuple(torch.as_tensor(a, device=device) for a in (
            study.geology, normalized_coordinates(study.geo), np.log(study.geo.volume),
        ))
        self.targets = {d: study.targets(d) for d in dates} if labels else {}
        self.volume_index = {}
        self.volume_values = {}
        self.voxel_count = int(np.prod(self.geometry.shape))
        sparse = {}
        for source in sources:
            coords, bands = study.events(source)
            flat = np.ravel_multi_index((bands, *coords.T), (2, *self.geometry.shape))
            index, counts = np.unique(flat, return_counts=True)
            sparse[source] = (index, np.log1p(counts.astype(np.float32)).astype(np.float16))
        for day in dates:
            self.volume_index[day] = np.concatenate([sparse[s][0] + time * 2 * self.voxel_count
                                                     for time, s in enumerate(windows[day])])
            self.volume_values[day] = np.concatenate([sparse[s][1] for s in windows[day]])

    def get(self, dates, volumetric):
        ix = [self.index[d] for d in dates]
        mining = {v: self.mining[v][ix] for v in VIEWS}
        if volumetric:
            flat = torch.zeros(len(dates) * 18 * self.voxel_count, device=self.device, dtype=torch.float16)
            active = np.concatenate([self.volume_index[d] + i * 18 * self.voxel_count for i, d in enumerate(dates)])
            values = np.concatenate([self.volume_values[d] for d in dates])
            flat[torch.as_tensor(active, device=self.device)] = torch.as_tensor(values, device=self.device)
            histories = flat.view(len(dates), 18, *self.geometry.shape)
        else:
            histories = {v: self.frames[v][self.windows[ix]] for v in VIEWS}
        targets = [(i, *cell, 1) for i, d in enumerate(dates) for cell in self.targets.get(d, ())]
        return (histories, mining, self.static), torch.as_tensor(targets, dtype=torch.float32, device=self.device).reshape(-1, 5)
