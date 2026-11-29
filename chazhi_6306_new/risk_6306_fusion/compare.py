"""Compare saved predictions only after verifying equal dates, grids and targets."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from .core import fresh, write_json, sha
from .evaluate import metrics, weights


def compare(inputs, output):
    records, reference = [], None
    identities = []
    for path in map(Path, inputs):
        with np.load(path, allow_pickle=False) as z:
            a = {k: z[k] for k in z.files}
        keys = ['dates', 'x_edges', 'y_edges']
        high = int(np.argmax(a['thresholds_J']))
        current = {k: a[k] for k in keys}
        current.update(threshold=a['thresholds_J'][high], targets=a['targets'][:, high],
                       counts=a['event_counts'][:, high])
        if reference is None:
            reference = current
        elif any(not np.array_equal(reference[k], current[k]) for k in current):
            raise ValueError('Cannot compare: dates/grid/highest threshold/targets/counts differ')
        p, y, n = a['scores'][:, high], current['targets'], current['counts']
        row = {'file': str(path), **metrics(p, y, n, True)}
        for fraction in [.05, .1, .2]:
            w = np.stack([weights(v, fraction) for v in p])
            row[f'recall_top{int(fraction*100)}'] = float((w*n).sum()/n.sum()) if n.sum() else None
        records.append(row)
        identities.append({'path': str(path), 'sha256': sha(path)})
    out = fresh(output)
    pd.DataFrame(records).to_csv(out/'highest_level_comparison.csv', index=False, encoding='utf-8-sig')
    write_json(out/'sources.json', identities)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('predictions', nargs='+', type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    compare(a.predictions, a.output)


if __name__ == '__main__':
    main()
