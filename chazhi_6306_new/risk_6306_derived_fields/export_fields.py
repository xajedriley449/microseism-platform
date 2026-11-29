"""Export deterministic spatial fields from cached predictions, without retraining."""
import argparse
from pathlib import Path
import numpy as np
import torch
from .loss import SCOPES, log_probabilities
from ._base.loss import aggregate
from .utils import require, read_json, sha, dump, save_npz, setup, digest


def derive(count, energy, volume, scope='voxel'):
    scale = SCOPES[scope]
    c = aggregate(torch.as_tensor(count, dtype=torch.float64), scale)
    q = aggregate(torch.as_tensor(energy, dtype=torch.float64), scale)
    v = aggregate(torch.as_tensor(volume, dtype=torch.float64)[None, None], scale)[0, 0].numpy()
    total_c, total_q = c.sum(1).numpy(), q.sum(1).numpy()
    p = log_probabilities(c).exp().numpy(); p[:, :, v <= 0] = np.nan
    density = np.divide(total_q, v, out=np.full_like(total_q, np.nan), where=v > 0)
    mean = np.divide(total_q, total_c, out=np.full_like(total_q, np.nan), where=(total_c > 1e-8) & (v > 0))
    return dict(lambda_bands=c.numpy(), Q_bands_J=q.numpy(), lambda_total=total_c, Q_total_J=total_q,
                energy_density_J_per_m3=density, p_high=p[:, 3], P_max_grade=p, mean_event_energy_J=mean,
                volume_m3=v, active=v > 0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True); p.add_argument('--period', choices=('A','B'), required=True)
    p.add_argument('--arm', default='base'); p.add_argument('--seed', type=int, default=42)
    p.add_argument('--scope', choices=tuple(SCOPES), default='voxel')
    p.add_argument('--dates', nargs='+'); p.add_argument('--output', type=Path)
    args = p.parse_args(argv); out = args.run
    protocol = read_json(out/'protocol.json'); selection = read_json(out/'selection'/'selection.json')
    require(args.arm in selection['formal_arms'] and args.seed in protocol['seeds'], 'Arm/seed was not planned')
    path = out/'predictions'/f'{args.period}_{args.arm}_seed{args.seed}.npz'
    meta = read_json(path.with_suffix('.json'))
    require(sha(path) == meta['sha256'] and meta['identity']['protocol_id'] == digest(protocol), 'Prediction identity changed')
    gp = out/'audit'/f'{args.period}_geometry.npz'
    manifest = out/'ARCHIVE_MANIFEST.json'
    if manifest.exists(): require(sha(gp) == read_json(manifest)[f'audit/{args.period}_geometry.npz'], 'Geometry changed')
    with np.load(gp, allow_pickle=False) as f: geometry = {k: f[k] for k in f.files}
    destination = args.output or out/'exports'/f'{args.period}_{args.arm}_seed{args.seed}_{args.scope}'
    with np.load(path, allow_pickle=False) as f:
        dates = f['dates'].astype(str); requested = sorted(set(args.dates or dates.tolist()))
        require(set(requested).issubset(set(dates)), 'Requested date outside evaluation')
        setup(destination, dict(source_sha256=sha(path), geometry_sha256=sha(gp), period=args.period,
            arm=args.arm, seed=args.seed, scope=args.scope, dates=requested,
            description='Derived from frozen count/energy; outside-domain probabilities and ratios are NaN; grade axis 0..3'))
        count, energy = f['count'], f['energy']
        for date in requested:
            i = int(np.flatnonzero(dates == date)[0]); result = derive(count[i:i+1], energy[i:i+1], geometry['volume'], args.scope)
            scale = SCOPES[args.scope]
            edges = {}
            for k in ('x_edges','y_edges','z_edges'):
                a = geometry[k]; b = a[[0,-1]] if scale == 'day' else a[::scale]
                if b[-1] != a[-1]: b = np.r_[b, a[-1]]
                edges[k] = b
            target = destination/(date+'.npz')
            save_npz(target, date=np.array(date), **edges, **result)
    print('EXPORTED:', destination)


if __name__ == '__main__': main()
