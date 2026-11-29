"""Causal three-dimensional static, uniform and recent-10-day references."""
import numpy as np
from scipy.ndimage import gaussian_filter
from .utils import save_npz, dump, sha, read_json, require


def smooth(field, active):
    result = np.zeros_like(field, dtype=float)
    for j in range(3):
        mass = field[j].sum()
        if mass > 0:
            a = gaussian_filter(field[j].astype(float), sigma=1., mode='constant') * active
            result[j] = a * mass / a.sum()
    return result


def build(stage, destination):
    destination.mkdir(parents=True, exist_ok=True)
    shape = (3, *stage.volume.shape); csum = np.zeros(shape); esum = np.zeros(shape)
    for start in range(0, len(stage.train), 32):
        c, e = stage.targets(stage.train[start:start+32]); csum += c.sum(0); esum += e.sum(0)
    static_c = smooth(csum/len(stage.train), stage.volume>0)
    static_e = smooth(esum/len(stage.train), stage.volume>0)
    prior = stage.volume/stage.volume.sum(); stats = stage.train_stats(); ids = stage.evaluation
    outputs = {
        'static': (np.repeat(static_c[None], len(ids), 0), np.repeat(static_e[None], len(ids), 0)),
        'uniform': (np.repeat((np.asarray(stats['mean_daily_count'])[:,None,None,None]*prior)[None], len(ids), 0),
                    np.repeat((np.asarray(stats['mean_daily_energy_J'])[:,None,None,None]*prior)[None], len(ids), 0))}
    recent_c = []; recent_e = []
    for i in ids:
        c, e = stage.targets(np.arange(i-10, i))
        recent_c.append(.95*smooth(c.mean(0),stage.volume>0)+.05*static_c)
        recent_e.append(.95*smooth(e.mean(0),stage.volume>0)+.05*static_e)
    outputs['recent10'] = (np.stack(recent_c), np.stack(recent_e))
    for name, (c,e) in outputs.items():
        path = destination / f'{stage.name}_{name}.npz'
        save_npz(path, ids=ids, dates=stage.dates[ids], count=c.astype(np.float32), energy=e.astype(np.float32))
        dump(path.with_suffix('.json'), dict(sha256=sha(path), training_only_static=True,
             recent_definition='0.95 * previous 10 natural days + 0.05 * training static; same positive spatial kernel for count and energy'))
    return list(outputs)
