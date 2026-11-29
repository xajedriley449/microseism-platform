"""Reusable class masses for learning one voxel field at multiple resolutions."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REMEDIATION = HERE.parents[1]
sys.path.insert(0, str(REMEDIATION / 'strata'))
from coal_relative import Bands, CHECKPOINT_DIR, LABELS, roof_proxy
from joint_guard import ZONES, Regions, make_joint_projection, replay


def dated_geometry(site, position, days):
    dates = np.array([day.isoformat() for day in site.dates])
    event_days = site.times.astype(int)
    high = site.energy_j >= 1e4
    recent = []
    for day in days:
        lag = day - event_days
        known = (lag >= 2) & (lag <= 30)
        recent.append([np.log1p(np.sum(known & high)), np.log1p(np.sum(known & ~high)),
                       position[day], position[day] - position[day - 7]])
    return dates[days], np.nan_to_num(np.array(recent), nan=0.)


def main(split):
    strata = REMEDIATION / 'strata'
    support = np.load(strata / f'coal_{split}_probabilities.npz')
    site = replay.frozen_replay.load_site('6306')
    frozen = replay.frozen_replay.load_frozen(site)
    keep = np.isfinite(frozen.face[support['days']])
    if split != 'train':
        assert keep.all()
    days = support['days'][keep]
    rows = np.flatnonzero(keep[support['event_day']])
    local_day = np.searchsorted(days, support['days'][support['event_day'][rows]])
    points = support['event_index'][rows]
    dates, features = dated_geometry(site, frozen.face, days)
    x, y, z = site.edges
    regions = Regions(x, y)
    masks = [regions.labels(frozen.face[day]) for day in days]
    event_voxels = site.voxels[points]
    event_zones = np.array([masks[day][ix, iy] for day, (ix, iy, _) in zip(local_day, event_voxels, strict=True)])
    bands = support['event_label_0.0'][rows]
    actual = np.zeros((len(days), len(ZONES), len(LABELS)), dtype=int)
    np.add.at(actual, (local_day, event_zones, bands), 1)
    forecast = {}
    if split == 'evaluation':
        ledger = pd.read_csv(strata / 'joint_guard_zone_band_daily.csv')
        for key, model in [('reference', 'route3'), ('corrected', 'e20')]:
            table = ledger.loc[ledger.model.eq(model)]
            ordered = pd.MultiIndex.from_product([dates, ZONES, LABELS], names=['date', 'zone', 'band'])
            indexed = table.set_index(['date', 'zone', 'band'], verify_integrity=True).loc[ordered]
            forecast[key] = indexed.share.to_numpy().reshape(actual.shape)
            np.testing.assert_array_equal(indexed.observed.to_numpy().reshape(actual.shape), actual)
    else:
        xmid, ymid = [(axis[1:] + axis[:-1]) * .5 for axis in (x, y)]
        grid_roof, _, _ = roof_proxy(np.stack(np.meshgrid(xmid, ymid, indexing='ij'), axis=-1))
        event_roof, _, _ = roof_proxy(site.xyz[:, :2])
        projection = Bands.build(site, 0., grid_roof, event_roof).projection
        methods = ('reference',) if split == 'train' else ('reference', 'corrected')
        forecast = {key: [] for key in methods}
        prefixes = {}
        if split != 'train':
            trainer = replay.Trainer()
            lock = json.loads((CHECKPOINT_DIR / 'validation_lock.json').read_text(encoding='utf-8'))
            checkpoint = CHECKPOINT_DIR / f"decoder_e{lock['epoch']}.pt"
            assert replay.sha(checkpoint) == lock['checkpoint_sha256']
            trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        for i, day in enumerate(days):
            prior = frozen
            if split == 'train':
                prefix = 112 + (day - 112) // 56 * 56
                if prefix not in prefixes:
                    prefixes[prefix] = replay.prior_for_prefix(site, frozen, prefix)
                prior = prefixes[prefix]
            p = prior.day(day, ('raw_dynamic',))['raw_dynamic'].density_field().astype(np.float64)
            p /= p.sum()
            forecast['reference'].append(make_joint_projection(projection, masks[i], len(z) - 1, p))
            if split == 'validation':
                q = p * np.exp(lock['strength'] * trainer.exact_delta(day))
                q /= q.sum()
                trainer.cache.pop(day, None)
                forecast['corrected'].append(make_joint_projection(projection, masks[i], len(z) - 1, q))
            if (i + 1) % 40 == 0:
                print(split, i + 1, len(days), flush=True)
        forecast = {key: np.stack(values) for key, values in forecast.items()}
    for key, values in forecast.items():
        np.testing.assert_allclose(values.sum(axis=1), support[f'{key}_0.0'][keep], atol=1e-9, rtol=0)
        assert (values[actual > 0] > 0).all()
    old = REMEDIATION.parents[0] / 'engineering_ppt_6306/probability_marginals.npz'
    archive = np.load(REMEDIATION / 'shared/validation_marginals.npz' if split == 'validation' else old)
    mu = archive['mu'] if split != 'train' else np.ones(len(days))
    if split != 'train':
        np.testing.assert_array_equal(archive['dates'], dates)
    np.savez(HERE / f'input_{split}.npz', dates=dates, feature=features, mu=mu,
             events=actual, event_day=local_day, event_zone=event_zones, event_band=bands,
             event_id=support['event_id'][rows], fraction=support['within_voxel_0.0'][rows],
             **{f'voxel_{key}': support[f'raw_nll_{key}'][rows] for key in forecast}, **forecast)
    print(split, len(days), len(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('train', 'validation', 'evaluation'))
    main(parser.parse_args().split)
