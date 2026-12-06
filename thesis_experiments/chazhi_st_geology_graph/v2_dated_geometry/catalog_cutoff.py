"""Recheck coverage dates in the 6306 event sources, without reading prediction scores."""

import csv
import hashlib
import json
from datetime import datetime
from io import BytesIO
from pathlib import Path

from openpyxl import load_workbook


VERSION = Path(__file__).resolve().parent
SIBLINGS = VERSION.parent.parent
RAW = SIBLINGS / 'all_data/东滩'
NEW6 = SIBLINGS / 'chazhi_6306_new6'
UTC8_FORMAT = '%Y-%m-%d %H:%M:%S+08:00'


def summary(path, timestamps):
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    stamps = sorted(timestamps)
    return dict(path=str(path), sha256=digest, n_records=len(stamps), first=stamps[0].strftime(UTC8_FORMAT),
                last=stamps[-1].strftime(UTC8_FORMAT),
                on_or_after_2024_04_01=sum(dt >= datetime(2024, 4, 1) for dt in stamps))


def workbook_timestamps(path):
    # The supplied .xls suffix wraps ZIP/OOXML workbooks.
    work = load_workbook(BytesIO(path.read_bytes()), read_only=True, data_only=True)
    try:
        for row in work['Sheet1'].iter_rows(min_row=2, max_col=2, values_only=True):
            if row[0] is not None:
                yield datetime.combine(row[0].date(), row[1])
    finally:
        work.close()


def main():
    combined = RAW / '6306_all.csv'
    with combined.open(encoding='utf-8-sig', newline='') as source:
        raw = [datetime.fromisoformat(row['Data'] + ' ' + row['CZAS']) for row in csv.DictReader(source)]
    catalog = NEW6 / 'data/source/events_local.csv'
    with catalog.open(encoding='utf-8-sig', newline='') as source:
        local = [datetime.strptime(row['timestamp'], UTC8_FORMAT) for row in csv.DictReader(source)]
    workbooks = sorted(RAW.glob('6306工作面*.xls'))
    if len(workbooks) != 2:
        raise ValueError('Unexpected number of original export workbooks')
    results = [summary(path, workbook_timestamps(path)) for path in workbooks]
    results.extend((summary(combined, raw), summary(catalog, local)))
    out = VERSION / '事件目录时段.json'
    out.write_text(json.dumps(dict(timezone='Asia/Shanghai', scope='available event exports, not monitoring uptime',
                                   sources=results), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    for item in results:
        print(Path(item['path']).name, item['n_records'], item['last'], item['on_or_after_2024_04_01'])


if __name__ == '__main__':
    main()
