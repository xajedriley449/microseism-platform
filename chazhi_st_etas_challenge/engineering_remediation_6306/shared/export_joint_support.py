"""Replay exact region × reference-layer mass and the event probability support."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT / 'regional_replay_6306'))
sys.path.insert(0, str(PROJECT / 'engineering_ppt_6306/strata'))
from replay_regions import archive, CATALOGUE, MODEL_DIR, Regions, ZONES, replay
from strata_replay import geometry, load_layers, raw_labels


def main():
    validation = np.load(HERE / 'validation_marginals.npz')
    validation_events = pd.read_csv(HERE / 'validation_events.csv', dtype={'event_id': str})
    xyz = pd.read_csv(CATALOGUE, usecols=['event_id', 'z_m'])
    counts, eval_events = archive()
    eval = np.load(PROJECT / 'engineering_ppt_6306/probability_marginals.npz')
    np.testing.assert_array_equal(counts.index, eval['dates'])
    cohorts = [('validation', validation, validation_events), ('evaluation', eval, eval_events)]
    lock = json.loads((MODEL_DIR / 'validation_lock.json').read_text(encoding='utf-8'))
    checkpoint = MODEL_DIR / f"decoder_e{lock['epoch']}.pt"
    assert replay.sha(checkpoint) == lock['checkpoint_sha256']
    trainer = replay.Trainer()
    trainer.model.decoder.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    trainer.model.eval()
    x, y, z = trainer.site.edges
    regions = Regions(x, y)
    profile = load_layers()
    top, bottom, overlap = geometry(profile, z, 0.)
    layer_names = np.array([*profile.layer, 'unknown'])
    for split, data, events in cohorts:
        print(f'Exporting {split}...', flush=True)
        dates = data['dates']
        events = events.merge(xyz, on='event_id', validate='one_to_one')
        groups = dict(tuple(events.groupby('date')))
        steps = {name: np.empty((len(dates), len(ZONES), len(layer_names))) for name in ('reference', 'corrected')}
        frozen_xy = {name: data[f'{name}_xy'] for name in steps}
        frozen_z = {name: data[f'{name}_z'] for name in steps}
        assignments = []
        for i, (day, face) in enumerate(zip(dates, data['face_x'], strict=True)):
            idx = trainer.index[day]
            raw = trainer.r3.day(idx, ('raw_dynamic',))['raw_dynamic'].density_field().astype(np.float64)
            raw /= raw.sum()
            corrected = raw * np.exp(lock['strength'] * trainer.exact_delta(idx))
            corrected /= corrected.sum()
            trainer.cache.pop(idx, None)
            labels = regions.labels(face)
            group = groups.get(day)
            for name, field in [('reference', raw), ('corrected', corrected)]:
                by_zone_depth = np.stack([field[labels == zone].sum(axis=0) for zone in range(len(ZONES))])
                joint = by_zone_depth @ overlap
                np.testing.assert_allclose(joint.sum(axis=0), frozen_z[name][i] @ overlap, atol=1e-10, rtol=0)
                zfrac = np.bincount(labels.ravel(), weights=frozen_xy[name][i].ravel(), minlength=len(ZONES))
                np.testing.assert_allclose(joint.sum(axis=1), zfrac, atol=1e-10, rtol=0)
                steps[name][i] = joint
                if group is not None:
                    cells = tuple(group[['ix', 'iy', 'iz']].to_numpy(dtype=int).T)
                    np.testing.assert_allclose(-np.log(field[cells]), group[f'mass_nll_{name}'], atol=1e-5, rtol=0)
            if group is not None:
                group = group.copy()
                group['zone'] = labels[group.ix, group.iy]
                group['layer'] = raw_labels(group.z_m.to_numpy(), top, bottom)
                group['date_index'] = i
                assignments.append(group)
            if (i + 1) % 50 == 0:
                print(f'{split}: {i + 1}/{len(dates)}', flush=True)
        pd.concat(assignments).to_csv(HERE / f'{split}_joint_events.csv', index=False)
        np.savez(HERE / f'{split}_joint_support.npz', dates=dates, mu=data['mu'],
                 zones=ZONES, layers=layer_names, overlap=overlap, **steps)


if __name__ == '__main__':
    main()
