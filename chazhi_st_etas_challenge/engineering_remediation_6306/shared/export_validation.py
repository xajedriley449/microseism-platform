"""Replay the two archived spatial fields over the strict selection period."""

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
V5 = PROJECT.parent / 'chazhi_st_event_process/results/v5_end_to_end'
sys.path.insert(0, str(PROJECT / 'regional_replay_6306'))
sys.path.insert(0, str(V5))
from replay_regions import archive, MODEL_DIR, replay
from fit_rates import load_fit


def main():
    start = perf_counter()
    lock = json.loads((MODEL_DIR / 'validation_lock.json').read_text(encoding='utf-8'))
    checkpoint = MODEL_DIR / f"decoder_e{lock['epoch']}.pt"
    assert replay.sha(checkpoint) == lock['checkpoint_sha256']
    trainer = replay.Trainer()
    trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    trainer.model.eval()
    site = trainer.site
    days = np.flatnonzero((site.split == 'validation') & site.strict)
    dates = np.array([site.dates[day].isoformat() for day in days])
    ev = pd.read_csv(MODEL_DIR / 'validation_events.csv', dtype={'event_id': str})
    event_keys = ['date', 'source_row', 'event_id', 'ix', 'iy', 'iz']
    raw = ev.loc[ev.date.isin(dates) & ev.epoch.eq(0) & ev.strength.eq(0), event_keys + ['mass_nll']]
    corrected = ev.loc[ev.date.isin(dates) & ev.epoch.eq(lock['epoch']) & ev.strength.eq(lock['strength']),
                       event_keys + ['mass_nll']]
    events = raw.merge(corrected, on=event_keys, suffixes=('_reference', '_corrected'), validate='one_to_one')
    assert len(days) == 119 and len(raw) == len(corrected) == len(events) == 33
    grouped = dict(tuple(events.groupby('date')))
    rates, _, _ = load_fit(site)
    mu = rates['selected']
    archived_counts, _ = archive()
    np.testing.assert_allclose(mu[[trainer.index[date] for date in archived_counts.index]],
                               archived_counts.mu, atol=1e-10, rtol=1e-10)
    assert np.isfinite(trainer.r3.face[days]).all()
    pack = {key: [] for key in ('reference_xy', 'corrected_xy', 'reference_z', 'corrected_z')}
    parity = 0.
    for index, (day, date) in enumerate(zip(days, dates, strict=True), 1):
        p = trainer.r3.day(day, ('raw_dynamic',))['raw_dynamic'].density_field().astype(np.float64)
        p /= p.sum()
        q = p * np.exp(lock['strength'] * trainer.exact_delta(day))
        q /= q.sum()
        trainer.cache.pop(day, None)
        sample = grouped.get(date)
        for field, key in ((p, 'reference'), (q, 'corrected')):
            pack[key + '_xy'].append(field.sum(axis=2))
            pack[key + '_z'].append(field.sum(axis=(0, 1)))
            if sample is not None:
                cells = tuple(sample[['ix', 'iy', 'iz']].to_numpy(dtype=int).T)
                parity = max(parity, np.max(np.abs(-np.log(field[cells]) - sample['mass_nll_' + key])))
        if index % 25 == 0:
            print(f'{index}/{len(days)}, elapsed {perf_counter() - start:.1f}s', flush=True)
    assert parity < 1e-5
    x, y, z = site.edges
    for key, fields in pack.items():
        pack[key] = np.stack(fields)
        np.testing.assert_allclose(pack[key].reshape(len(dates), -1).sum(axis=1), 1., atol=1e-10, rtol=0)
    partial = HERE / 'validation_marginals.partial.npz'
    np.savez(partial, dates=dates, mu=mu[days], face_x=trainer.r3.face[days],
             x_edges=x, y_edges=y, z_edges=z, **pack)
    partial.replace(HERE / 'validation_marginals.npz')
    events.to_csv(HERE / 'validation_events.csv', index=False)
    metadata = {'days': len(days), 'events': len(events), 'start': dates[0], 'end': dates[-1],
                'lock': lock['checkpoint_sha256'], 'max_event_nll_parity_difference': parity,
                'eval_count_archive_parity_checked': len(archived_counts), 'seconds': perf_counter() - start}
    (HERE / 'validation_audit.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metadata), flush=True)


if __name__ == '__main__':
    main()
