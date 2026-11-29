"""Fixed-area expected coverage, probability metrics and raw-probability maps."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix
from .core import write_json, class_probs


def weights(score, fraction):
    v = np.asarray(score, float).ravel()
    if not np.isfinite(v).all() or not 0 <= fraction <= 1:
        raise ValueError('Invalid score or budget')
    k = int(np.floor(len(v)*fraction))
    w = np.zeros_like(v)
    if k:
        cutoff = np.partition(v, -k)[-k]
        above, ties = v > cutoff, v == cutoff
        w[above] = 1
        w[ties] = (k-above.sum())/ties.sum()
    return w.reshape(score.shape)


def metrics(p, y, n, probability):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if not len(y):
        raise ValueError('Empty evaluation')
    r = dict(events=int(n.sum()), positive_cells=int(y.sum()), days=len(y),
             positive_days=int(y.reshape(len(y), -1).any(1).sum()), prevalence=float(y.mean()),
             ap=float(average_precision_score(y.ravel(), p.ravel())) if y.sum() else None)
    if probability:
        if (p < 0).any() or (p > 1).any():
            raise ValueError('Invalid probability')
        q = np.clip(p, 1e-7, 1-1e-7)
        r.update(brier=float(np.mean((p-y)**2)), log_loss=float(np.mean(-y*np.log(q)-(1-y)*np.log1p(-q))))
    return r


def baselines(a, ti, ei, length):
    y, x = a['target'], a['inputs']
    climate = (y[ti].sum(0)+.5)/(len(ti)+1.)
    historical = np.stack([(y[i-length:i].sum(0)+climate)/(length+1) for i in ei])
    count = np.stack([x[i-length:i, 0].mean(0) for i in ei])
    energy = np.stack([x[i-length:i, 1:3].sum(1).mean(0) for i in ei])
    return {'training_climatology': (np.broadcast_to(climate, historical.shape), True),
            'history_occupancy': (historical, True),
            'history_count': (np.repeat(count[:, None], y.shape[1], axis=1), False),
            'history_energy': (np.repeat(energy[:, None], y.shape[1], axis=1), False)}


def figures(out, a, ids, q, thresholds, full, indices=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    count = len(q)
    indices = sorted(set([0, count-1])) if indices is None else indices
    xc, yc = (a['x_edges'][:-1]+a['x_edges'][1:])/2, (a['y_edges'][:-1]+a['y_edges'][1:])/2
    for j in indices:
        i = ids[j]
        fig, axes = plt.subplots(1, 2 if full else 1, figsize=(11 if full else 6, 5), squeeze=False)
        ax = axes[0, 0]
        im = ax.pcolormesh(a['x_edges'], a['y_edges'], q[j, -1], cmap='magma', vmin=0, vmax=1)
        if 'target' in a:
            iy, ix = np.nonzero(a['target'][i, -1])
            ax.scatter(xc[ix], yc[iy], color='cyan', marker='x', label='Observed positive cell')
        ax.set_title(f'{a["dates"][i]} P(Emax >= {thresholds[-1]:g} J)')
        fig.colorbar(im, ax=ax, label='Uncalibrated probability; fixed 0-1 scale')
        if full:
            pred = class_probs(q[j:j+1])[0].argmax(0)
            cmap = ListedColormap(['#eeeeee', '#f6dc70', '#f29849', '#ba3535'][:len(thresholds)+1])
            norm = BoundaryNorm(np.arange(len(thresholds)+2)-.5, cmap.N)
            im = axes[0, 1].pcolormesh(a['x_edges'], a['y_edges'], pred, cmap=cmap, norm=norm)
            axes[0, 1].set_title('Predicted maximum-energy class (argmax)')
            fig.colorbar(im, ax=axes[0, 1], ticks=np.arange(len(thresholds)+1), label='L0 is background, NOT safe')
        for ax in axes.ravel():
            ax.set(xlabel='X (m)', ylabel='Y (m)', aspect='equal')
        fig.tight_layout()
        fig.savefig(out/f'map_{a["dates"][i]}.png', dpi=160)
        plt.close(fig)


def report(out, a, c, ti, ei, q=None, task='ordinal', plot=False):
    out.mkdir(parents=True, exist_ok=True)
    maps = baselines(a, ti, ei, c['seq_len'])
    selected = list(range(len(c['thresholds_J']))) if task == 'ordinal' else [len(c['thresholds_J'])-1]
    maps = {k: (v[:, selected], prob) for k, (v, prob) in maps.items()}
    if q is not None:
        maps['convlstm'] = (q, True)
    summary, rows, curves, reliability = {}, [], [], []
    for method, (p, probability) in maps.items():
        summary[method] = {}
        for j, level in enumerate(selected):
            name = f'ge{c["thresholds_J"][level]:g}'
            y, n = a['target'][ei, level], a['event_counts'][ei, level]
            summary[method][name] = metrics(p[:, j], y, n, probability)
            for fraction in np.arange(1, 101)/100:
                w = np.stack([weights(s, fraction) for s in p[:, j]])
                hit = float((w*n).sum())
                curves.append(dict(method=method, level=name, budget=float(fraction),
                                   actual_area=float(w.mean()), expected_hit_events=hit,
                                   event_recall=hit/n.sum() if n.sum() else None))
                if int(round(fraction*100)) in [5, 10, 20]:
                    summary[method][name][f'top{int(round(fraction*100))}'] = curves[-1]
                    for k, i in enumerate(ei):
                        rows.append(dict(method=method, level=name, date=str(a['dates'][i]), budget=float(fraction),
                                         events=int(n[k].sum()), expected_hit_events=float((w[k]*n[k]).sum()),
                                         actual_area=float(w[k].mean())))
            if probability:
                for lo in np.arange(10)/10:
                    hi = lo+.1
                    m = (p[:, j] >= lo) & ((p[:, j] < hi) if hi < 1 else (p[:, j] <= 1))
                    reliability.append(dict(method=method, level=name, lo=float(lo), hi=float(hi), count=int(m.sum()),
                                            mean_probability=float(p[:, j][m].mean()) if m.any() else None,
                                            observed_frequency=float(y[m].mean()) if m.any() else None))
    write_json(out/'summary.json', summary)
    pd.DataFrame(rows).to_csv(out/'daily_metrics.csv', index=False)
    pd.DataFrame(curves).to_csv(out/'area_coverage_curve.csv', index=False)
    pd.DataFrame(reliability).to_csv(out/'reliability.csv', index=False)
    if q is not None:
        saved = dict(scores=q, targets=a['target'][ei][:, selected], event_counts=a['event_counts'][ei][:, selected],
                     dates=a['dates'][ei], thresholds_J=np.array(c['thresholds_J'])[selected],
                     x_edges=a['x_edges'], y_edges=a['y_edges'])
        if task == 'ordinal':
            cp = class_probs(q)
            truth, pred = a['classes'][ei], cp.argmax(1)
            labels = np.arange(cp.shape[1])
            cm = confusion_matrix(truth.ravel(), pred.ravel(), labels=labels)
            pd.DataFrame(cm, index=[f'true_L{k}' for k in labels], columns=[f'pred_L{k}' for k in labels]).to_csv(out/'confusion.csv')
            per_class = []
            for k in labels:
                tp, support, predicted = int(cm[k,k]), int(cm[k].sum()), int(cm[:,k].sum())
                per_class.append(dict(level=f'L{k}', support=support, precision=tp/predicted if predicted else None,
                                      recall=tp/support if support else None,
                                      f1=2*tp/(support+predicted) if support+predicted else None))
            write_json(out/'class_metrics.json', per_class)
            saved.update(class_probabilities=cp, predicted_class=pred, true_class=truth)
        np.savez_compressed(out/'predictions.npz', **saved)
        if plot:
            # Fixed chronological examples, not the best-scoring cases.
            indices = sorted(set([0, len(ei)-1]+np.flatnonzero(a['target'][ei, -1].sum((1,2)))[:6].tolist()))
            figures(out, a, ei, q, c['thresholds_J'], task == 'ordinal', indices)
    return summary
