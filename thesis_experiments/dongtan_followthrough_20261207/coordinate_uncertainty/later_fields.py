"""Expose the archived, frozen 6306 later-date fields without saving large arrays."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
REPLICATION = ROOT / 'dongtan_reinforcement_20261207/replication'
sys.path.insert(0, str(REPLICATION))
import replay


def iter_later_fields():
    """Yield observed rows, physical voxel edges, indexes and the existing two frozen fields."""
    prior = replay.prior
    later, kept, reports, engineering = prior.sources()
    targets = later.loc[later['in_study_domain'] & later['energy_j'].ge(10_000)].copy()
    asof = targets['day'] - pd.Timedelta(days=2)
    assert not asof.isin(reports['date']).any()
    assert not asof.isin(engineering.loc[engineering['chainage_valid'].eq(1), 'source_day']).any()
    assert len(targets) == 60 and targets['day'].nunique() == 44
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device('cuda:0')
    context, setup = prior.ablation.encoder.make_context()
    prior.ablation.cases_with_extension(context)
    axes = prior.extend_context(context, later.loc[later['energy_j'].ge(100)], setup)
    dz, dy, dx = map(np.diff, axes)
    volume = dz[:,None,None] * dy[None,:,None] * dx[None,None,:]
    kept = replay.exact_grid_history(kept, axes)
    strength = prior._read_json(prior.CORRECTION_WEIGHTS)['xz_yz_given_xy']
    assert strength == 0.5
    params = prior.STRICT.static(context, device)
    protocol_hash = prior.STRICT.sha(prior.CHECKPOINTS / 'protocol.json')
    models = prior.ablation.load_models(prior.CHECKPOINTS, 'no_mining', device, protocol_hash)
    date_index = {str(dd): di for di,dd in enumerate(context['xy'].days)}
    with torch.inference_mode():
        for day, observed in targets.groupby('day'):
            date = str(day.date())
            cutoff = day - pd.Timedelta(days=2)
            assert str(context['xy'].days[prior.STRICT.input_days(date_index[date])[1]]) == str(cutoff.date())
            raw = prior.ablation.encoder.predict_mass(models, context, date_index[date], params, device).cpu().numpy()
            baseline = np.maximum(raw.astype(np.float64), prior.FLOOR)
            baseline /= baseline.sum()
            kde, size = prior.memory(kept, day, axes, volume, {}, (10_000, np.inf))
            _, xz, yz = prior.marginal_residual(baseline, kde)
            update = prior.mass_change(baseline, (xz+yz)/2, strength if size else 0., 'xz_yz_given_xy')
            np.testing.assert_allclose(baseline.sum(axis=0), update.sum(axis=0), atol=2e-15, rtol=0)
            coords = tuple(observed[['iz','iy','ix']].to_numpy(int).T)
            yield observed, volume, coords, axes, baseline, update
