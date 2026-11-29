"""Inventory later 6306 leads without converting local magnitude into catalogue energy."""

from datetime import datetime
import hashlib
import json
from pathlib import Path
import struct

import pandas as pd

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
SOURCE = WORKSPACE / 'chazhi_6306_new6/data/source/events_local.csv'
PRODUCTION = WORKSPACE / 'chazhi_6306_new6/data/reference/production_daily.csv'
RAW = WORKSPACE / 'all_data/东滩'

# Zhan et al. 2026, Table 1. The comparison uses printed local times only to find leads.
PUBLISHED = {
    'A': '2023-10-07 15:35:13', 'B': '2023-10-08 16:41:51', 'C': '2023-10-10 13:39:27',
    'D': '2023-10-18 05:43:33', 'E': '2023-10-22 15:27:55', 'F': '2023-10-31 11:00:38',
    'G': '2023-11-25 03:59:10', 'H': '2023-12-13 14:18:52', 'I': '2023-12-16 04:10:17',
    'J': '2023-12-17 14:53:37', 'K': '2023-12-19 04:47:26', 'L': '2023-12-27 00:44:17',
    'M': '2024-01-10 02:59:54', 'N': '2024-02-26 00:45:33', 'O': '2024-03-22 13:37:22',
    'P': '2024-03-27 14:45:34', 'Q': '2024-03-28 21:36:33',
}


def main():
    records = pd.read_csv(SOURCE, usecols=['event_id', 'timestamp', 'energy_j'])
    records['local_time'] = pd.to_datetime(records.timestamp.str[:19])
    production = pd.read_csv(PRODUCTION).set_index('source_day', verify_integrity=True)
    file_candidates = sorted(RAW.rglob('2023年至今矿震波形'))
    assert len(file_candidates) == 1
    wave = []
    for path in sorted(file_candidates[0].glob('*.W')):
        raw = path.read_bytes()
        year, month, day, hour, minute, second, ms = struct.unpack_from('<7H', raw, 1)
        recorded = datetime(year, month, day, hour, minute, second, ms * 1000)
        from_filename = datetime.strptime(path.stem, '%Y-%m-%d %H.%M.%S %f')
        assert recorded == from_filename
        wave.append({'path': path.relative_to(WORKSPACE).as_posix(), 'file_header_time': recorded.isoformat(),
                     'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
    time_max = records.local_time.max()
    comparison = []
    for label, timestamp in PUBLISHED.items():
        time = pd.Timestamp(timestamp)
        daily = records.loc[records.local_time.dt.normalize().eq(time.normalize())]
        dt = (daily.local_time - time).dt.total_seconds().abs()
        nearest = daily.loc[dt.idxmin()] if len(daily) else None
        wav = [datetime.fromisoformat(item['file_header_time']) for item in wave if item['file_header_time'][:10] == timestamp[:10]]
        comparison.append({'published_id': label, 'local_time_as_printed': timestamp,
                           'after_local_catalogue': bool(time > time_max),
                           'nearest_local_event_id_if_same_day': None if nearest is None else nearest.event_id,
                           'nearest_local_time_difference_seconds': None if dt.empty else float(dt.min()),
                           'nearest_local_energy_j': None if nearest is None else float(nearest.energy_j),
                           'local_wave_header_time_same_day': None if not wav else wav[0].isoformat(),
                           'wave_header_time_difference_seconds': None if not wav else abs((wav[0] - time).total_seconds()),
                           'production_opinion': production.production_opinion.get(timestamp[:10]),
                           'eligibility': 'lead only, no independently established event match'})
    pd.DataFrame(comparison).to_csv(HERE / 'later_waveform_link_audit.csv', index=False)
    ledger = {'last_local_catalogue_time': time_max.isoformat(), 'wave_file_header_metadata': wave,
              'paper_table_1_url': 'https://doi.org/10.1007/s40948-026-01113-x',
              'paper_table_has_no_joules_or_xyz': True,
              'published_rows_after_local_end': sum(r['after_local_catalogue'] for r in comparison),
              'additional_same_label_events_for_evaluation': 0}
    (HERE / 'later_waveform_audit.json').write_text(json.dumps(ledger, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
