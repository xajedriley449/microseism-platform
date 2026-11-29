"""Physical-coordinate case maps plus attribution and calibration summaries."""
from pathlib import Path
import numpy as np
import pandas as pd
from .utils import read_json, dump, table, require, sha


LABELS = dict(base='Baseline', total_count='+ total count', total_energy='+ total energy',
              high_occupancy='+ high occupancy', max_grade='+ max grade', joint='+ joint')


def cases(stages, out, arms, seed):
    from .case_renderer import save_case
    out = Path(out); protocol = read_json(out/'protocol.json')
    sources = [p for p in protocol['inputs'] if p.replace('\\', '/').endswith('/prepared_dataset.npz')]
    geometry = None
    if sources:
        require(len(sources) == 1, 'Ambiguous frozen geometry')
        require(sha(sources[0]) == protocol['inputs'][sources[0]], 'Frozen geometry changed')
        with np.load(sources[0], allow_pickle=False) as f:
            geometry = {k: f[k] for k in ('x_edges', 'y_edges', 'domain_polygon', 'cell_area_m2')}
    rows = []; scales = []
    for stage in stages:
        g = geometry
        if g is None:
            require(protocol['profile'] == 'synthetic', 'No frozen polygon; cannot draw real domain')
            x, y = stage.x_edges, stage.y_edges
            g = dict(x_edges=x, y_edges=y, cell_area_m2=stage.area,
                     domain_polygon=np.array([[10., 0.], [40., 0.], [40., 30.], [0., 30.], [0., 20.], [7., 20.], [7., 10.], [10., 10.]]))
        np.testing.assert_allclose(g['cell_area_m2'], stage.area)
        ids = stage.evaluation
        events = stage.events[stage.events.day_index.isin(ids) & (stage.events.band >= 0)]
        # Retrospective cases: all high-event dates, plus first/middle/last calendar days.
        high_ids = sorted(set(events.loc[events.band == 2, 'day_index'].astype(int)))
        selected = sorted(set(high_ids + [int(ids[0]), int(ids[len(ids)//2]), int(ids[-1])]))
        index = {int(d): i for i, d in enumerate(ids)}
        c, e = stage.targets(selected)
        with np.load(out/'predictions'/f'{stage.name}_base_seed{seed}.npz', allow_pickle=False) as f:
            base = {k: f[k][[index[d] for d in selected]].astype(float) for k in ('count', 'energy')}
        for arm in arms:
            if arm == 'base': continue
            folder = out/'figures'/'cases'/arm; folder.mkdir(parents=True, exist_ok=True)
            with np.load(out/'predictions'/f'{stage.name}_{arm}_seed{seed}.npz', allow_pickle=False) as f:
                pred = {k: f[k][[index[d] for d in selected]].astype(float) for k in ('count', 'energy')}
            for pos, d in enumerate(selected):
                band = 3 if d in high_ids else 0
                ev = events[(events.day_index == d) & ((events.band == 2) if band == 3 else True)]
                for field, truth in [('count', c), ('energy', e)]:
                    take = lambda a: a[pos, 2] if band == 3 else a[pos].sum(0)
                    maps = [('Baseline', take(base[field])), (LABELS[arm], take(pred[field])), ('Observed', take(truth))]
                    files, norms = save_case(folder, g, stage.z_edges, ev, maps, field, band,
                                             stage.name, str(stage.dates[d]), seed, 130, ['png'])
                    scales.append(dict(arm=arm, period=stage.name, date=str(stage.dates[d]), field=field, band=band, files=files, scales=norms))
                    for name, a in maps:
                        sums = [a.sum(0).sum(), a.sum(1).sum(), a.sum(2).sum()]
                        np.testing.assert_allclose(sums, a.sum(), rtol=1e-12, atol=1e-7)
                        rows.append(dict(arm=arm, period=stage.name, date=str(stage.dates[d]), field=field, band=band,
                            model=name, total=float(a.sum()), xy_sum=sums[0], xz_sum=sums[1], yz_sum=sums[2]))
    table(out, 'projection_totals_check', rows); dump(out/'plot_scales.json', scales)


def summaries(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out = Path(out); folder = out/'figures'; folder.mkdir(exist_ok=True)
    matrix = pd.read_csv(out/'contribution_matrix.csv')
    f = matrix[(matrix.period == 'AB') & (matrix.domain == 'field')]
    if f.empty: f = matrix[(matrix.period == matrix.period.iloc[0]) & (matrix.domain == 'field')]
    f = f[f.scope == read_json(out/'protocol.json')['aux_scope']]
    f = f[f.metric.isin(['total_count', 'total_energy', 'high_occupancy', 'max_grade'])]
    grid = f.pivot(index='arm', columns='metric', values='relative_improvement_percent')
    if not grid.empty:
        fig, ax = plt.subplots(figsize=(8, max(3.5, len(grid)*.6)))
        limit = max(5., min(100., float(np.nanmax(np.abs(grid.to_numpy())))))
        im = ax.imshow(grid, cmap='RdYlGn', vmin=-limit, vmax=limit)
        ax.set_xticks(range(len(grid.columns)), [x.replace('_', '\n') for x in grid.columns])
        ax.set_yticks(range(len(grid)), [LABELS.get(x, x) for x in grid.index])
        for y in range(len(grid)):
            for x in range(len(grid.columns)):
                ax.text(x, y, f'{grid.iloc[y, x]:+.1f}%', ha='center', va='center')
        ax.set_title('Relative score improvement vs baseline (positive = better)\nExploratory; see CSV for paired uncertainty and scales')
        fig.colorbar(im, ax=ax, label='Relative improvement (%)'); fig.tight_layout()
        fig.savefig(folder/'contributions.png', dpi=160); plt.close(fig)
    calibration = pd.read_csv(out/'field_probability_calibration.csv')
    q = calibration[(calibration.target == 'high_occupancy') & (calibration.scheme == 'rare')]
    arms = read_json(out/'selection'/'selection.json')['formal_arms']
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    for ax, scope in zip(axs, ['voxel', 'day']):
        for arm in arms:
            sub = q[(q.arm == arm) & (q.scope == scope)].copy()
            sub['predicted_sum'] = sub.predicted_probability.fillna(0)*sub.samples
            agg = sub.groupby('bin')[['samples', 'positives', 'predicted_sum']].sum()
            agg = agg[agg.samples > 0]
            ax.plot(agg.predicted_sum/agg.samples, agg.positives/agg.samples, 'o-', label=LABELS.get(arm, arm), markersize=3)
        ax.plot([1e-6, 1], [1e-6, 1], '--', color='#aaa'); ax.set_xscale('symlog', linthresh=1e-6); ax.set_yscale('symlog', linthresh=1e-6)
        ax.set(title=scope, xlabel='Predicted probability', ylabel='Observed frequency')
    axs[1].legend(fontsize=7); fig.suptitle('High-energy occupancy calibration; descriptive pooled seeds')
    fig.tight_layout(); fig.savefig(folder/'high_occupancy_calibration.png', dpi=160); plt.close(fig)
