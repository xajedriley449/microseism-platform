"""Full-calendar, next-day XYZ targets. No target-day eligibility filtering."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd
from .utils import require, sha, read_json, dump, table
from ._source.source_data import load_source, prepare_stage, HISTORY, inner_split
from ._source.features import load_reports, build_aux, attach

BANDS = ('band1', 'band2', 'band3')
LOWER = np.array([1e3, 1e4, 1e5], dtype=np.float64)
UPPER = np.array([1e4, 1e5, np.inf], dtype=np.float64)
EVAL_END = '2024-01-17'


def band_index(energy):
    return np.searchsorted(LOWER, np.asarray(energy), side='right') - 1


@dataclass
class Stage:
    name: str
    dates: np.ndarray
    views: dict
    events: pd.DataFrame
    train: np.ndarray
    evaluation: np.ndarray
    legacy: np.ndarray
    volume: np.ndarray
    area: np.ndarray
    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    audit: dict

    def targets(self, ids):
        ids = np.asarray(ids, int)
        require(len(np.unique(ids)) == len(ids), 'Duplicate target IDs')
        e = self.events[self.events.day_index.isin(ids) & (self.events.band >= 0)]
        index = {int(d): i for i, d in enumerate(ids)}
        shape = (len(ids), 3, *self.volume.shape)
        counts = np.zeros(shape, np.float32); energy = np.zeros(shape, np.float64)
        if len(e):
            coords = (e.day_index.map(index).to_numpy(int), e.band.to_numpy(int),
                      e.z_index.to_numpy(int), e.y_index.to_numpy(int), e.x_index.to_numpy(int))
            np.add.at(counts, coords, 1)
            np.add.at(energy, coords, e.energy_J.to_numpy(float))
        return counts, energy

    def inputs(self, ids):
        ids = np.asarray(ids, int)
        require(len(ids) > 0 and ids.min() >= HISTORY, 'Insufficient causal history')
        return {k: np.stack([a[i-HISTORY:i] for i in ids]).astype(np.float32) for k, a in self.views.items()}

    def train_stats(self):
        e = self.events[self.events.day_index.isin(self.train)]
        count = np.array([(e.band == j).sum() for j in range(3)], float)
        energy = np.array([e.loc[e.band == j, 'energy_J'].sum() for j in range(3)], float)
        require((count > 0).all(), 'Each training energy band needs at least one event')
        return dict(mean_daily_count=(count / len(self.train)).tolist(),
                    mean_daily_energy_J=(energy / len(self.train)).tolist(),
                    mark_mean_J=(energy / count).tolist(), training_events=count.astype(int).tolist())


def select_dates(dates, name):
    dates = np.asarray(dates).astype(str); eligible = np.arange(len(dates)) >= HISTORY
    cut = '2023-01-01' if name in ('A', 'DEV') else '2023-07-01'
    train = np.flatnonzero(eligible & (dates < cut))
    if name == 'DEV':
        return inner_split(train)
    end = '2023-06-30' if name == 'A' else EVAL_END
    evaluation = np.flatnonzero(eligible & (dates >= cut) & (dates <= end))
    require(len(train) and len(evaluation) and train.max() < evaluation.min(), 'Invalid time split')
    return train, evaluation


def locate_source(project, explicit=None):
    if explicit:
        return Path(explicit).resolve()
    protocol = Path(project) / 'output_6306_engineering_joint_v1/session_main/protocol.json'
    if protocol.exists():
        record = read_json(protocol)
        names = [p.replace('\\', '/') for p in record.get('source_fingerprints', {})
                 if p.replace('\\', '/').endswith('/prepared_dataset.npz')]
        if len(names) == 1:
            parts = PurePosixPath(names[0]).parts
            if 'output_6306_rotated_v1' in parts:
                return Path(project).joinpath(*parts[parts.index('output_6306_rotated_v1'):-1])
    roots = [p for p in (Path(project) / 'output_6306_rotated_v1').glob('session_*')
             if (p / 'prepared_completed.json').exists() and (p / 'prepared_dataset.npz').exists()]
    require(len(roots) == 1, 'Cannot uniquely resolve rotated inputs. Pass --source-run PATH; no sessions are guessed.')
    return roots[0]


def prepare(project, profile, audit_dir, source_run=None, reports=None, period_names=None):
    project = Path(project).resolve(); audit_dir = Path(audit_dir)
    source = locate_source(project, source_run)
    print('Verifying rotated source:', source, flush=True)
    raw = load_source(project, source)
    dates = raw['arr']['dates'].astype(str)
    require(dates[0] < '2022-01-01' and dates[-1] >= EVAL_END, 'Unexpected catalogue calendar')
    report_path = Path(reports or project / 'risk_6306_mining/source/reports_raw.csv')
    clean_reports, report_audit, hashes, provenance = load_reports(report_path)
    aux, lineage = build_aux(clean_reports, raw['arr'])
    fingerprints = dict(raw['fingerprints'], **hashes)
    monitoring_path = project / 'input_6306_daily_xy/daily_manifest.csv'
    monitoring = pd.read_csv(monitoring_path)
    fingerprints[str(monitoring_path.resolve())] = sha(monitoring_path)
    require(not monitoring.date.duplicated().any(), 'Duplicate monitoring dates')
    status = monitoring.set_index('date').reindex(dates).monitoring_status
    require(status.notna().all(), 'Missing monitoring metadata')
    require(not status.eq('missing').any(), 'Explicit missing-monitoring dates require a revised frozen protocol; no silent zero imputation')
    names = list(period_names) if period_names is not None else (['DEV'] if profile == 'pilot' else ['A', 'B'])
    stages = []; summary = []; manifests = []
    for name in names:
        train, ev = select_dates(dates, name)
        print('Preparing full-calendar spatial histories:', name, flush=True)
        base = attach(prepare_stage(raw, train, bins=4, z_bins=16), aux, train)
        # The legacy helper builds six auxiliary label arrays; no time labels enter the new model/loss.
        ze = np.asarray(base['audit']['z_edges'])
        e = raw['events'].copy(); e['band'] = band_index(e.energy_J)
        if name == 'DEV':
            e = e[e.day_index <= int(ev[-1])].copy()
        outside = (e.z < ze[0]) | (e.z > ze[-1])
        if name == 'DEV':
            outside &= e.day_index.isin(np.r_[train, ev])
        table(audit_dir, name + '_z_outside', e[outside])
        require(not outside.any(), 'Events outside train-fitted Z domain. Inspect audit; no silent clipping of new 3D targets.')
        e['z_index'] = np.clip(np.searchsorted(ze, e.z, side='right')-1, 0, len(ze)-2)
        volume = np.diff(ze)[:, None, None] * base['area'][None]
        stage = Stage(name, dates, base['views'], e, train, ev,
                      raw['samples'].loc[raw['samples'].usable, 'target_index'].to_numpy(int),
                      volume, base['area'], raw['arr']['x_edges'], raw['arr']['y_edges'], ze, base['audit'])
        stages.append(stage)
        dump(audit_dir / (name + '_preprocessing.json'), dict(**base['audit'],
             target='daily XYZ; no intraday labels or loss', date_policy='full_calendar', monitoring='unknown retained as catalogue observations',
             training_statistics=stage.train_stats()))
        table(audit_dir, name + '_event_targets', e)
        for partition, ids in [('training', train), ('evaluation', ev)]:
            ee = e[e.day_index.isin(ids)]
            for j, band in enumerate(BANDS):
                sub = ee[ee.band == j]
                summary.append(dict(period=name, partition=partition, band=band, days=len(ids),
                     events=len(sub), event_days=sub.day_index.nunique(), energy_J=sub.energy_J.sum()))
            for i in ids:
                manifests.append(dict(period=name, partition=partition, index=int(i), date=dates[i],
                    history_start=dates[i-HISTORY], history_end=dates[i-1],
                    latest_allowed_report=(pd.Timestamp(str(dates[i]))-pd.Timedelta(days=2)).strftime('%Y-%m-%d'),
                    original_usable=bool(raw['samples'].iloc[i].usable), monitoring_status=status.iloc[i]))
    table(audit_dir, 'counts_and_energy', summary)
    table(audit_dir, 'sample_manifest', manifests)
    table(audit_dir, 'report_frame_lineage', lineage)
    table(audit_dir, 'reports_clean', clean_reports)
    dump(audit_dir / 'report_audit.json', report_audit)
    dump(audit_dir / 'report_source.json', provenance)
    dump(audit_dir / 'source_fingerprints.json', fingerprints)
    return stages, fingerprints
