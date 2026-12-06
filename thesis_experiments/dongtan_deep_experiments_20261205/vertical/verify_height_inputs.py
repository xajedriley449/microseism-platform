"""Verify that changed D-1 and later observations cannot change height inputs."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np

from height_history import HeightHistory, ordinal
import run_height as vertical


def verify():
    catalogue = vertical.read_csv(vertical.CATALOG)
    extension = vertical.read_csv(vertical.EXTENSION)
    report = vertical.read_csv(vertical.PRODUCTION)
    offset = vertical.read_json(vertical.TRAINING_PROTOCOL)['training_setup']['offset_m']
    with np.load(vertical.ARCHIVE / 'axes.npz', allow_pickle=False) as axes:
        edges = tuple(axes[f'{axis}_edges'] for axis in 'xyz')
    original = HeightHistory(catalogue + extension, report, edges, offset)
    assert sum(original.days <= ordinal('2024-01-18')) == 13225
    verified = []
    for target in ('2022-01-20', '2022-06-15', '2023-06-21', '2024-01-18', '2024-04-20'):
        cutoff = (date.fromisoformat(target) - timedelta(days=2)).isoformat()
        kept_events = [row for row in catalogue + extension if row['timestamp'][:10] <= cutoff]
        kept_reports = [row for row in report if row['source_day'] <= cutoff]
        truncated = HeightHistory(kept_events, kept_reports, edges, offset)
        for band in (0, 2, 3):
            for half_life in (21, 42, 84):
                before = original.reference(target, band, half_life)
                after = truncated.reference(target, band, half_life)
                for complete, clipped in zip(before, after, strict=True):
                    np.testing.assert_array_equal(complete, clipped)
        verified.append({'date': target, 'latest_allowed_input': cutoff,
                         'catalogue_future_rows_removed': len(catalogue) + len(extension) - len(kept_events),
                         'future_report_rows_removed': len(report) - len(kept_reports)})
    vertical.write_json(vertical.OUT / 'input_cutoff_audit.json', {'cutoff_checks': verified, 'checks_per_day': 9,
                        'strict_main_catalogue_rows': 13225, 'script_sha256': vertical.sha(Path(__file__))})


if __name__ == '__main__':
    verify()
