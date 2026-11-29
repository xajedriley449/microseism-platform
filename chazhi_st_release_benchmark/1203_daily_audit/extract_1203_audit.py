from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import BadZipFile, ZipFile


OUT = Path(__file__).resolve().parent
CODE = OUT.parents[1]
ROOT = CODE / 'all_data' / '石拉乌素'
LATEST = ROOT / '日报' / '最新综合日报表'
SOURCE1208 = CODE / 'chazhi_1208_new6/data/raw/monitoring/sos_observation_calendar.csv'
THRESHOLD_J = 10_000
WORD = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
DCTERMS = '{http://purl.org/dc/terms/}'
FULL_DAY = re.compile(r'(20\d{2})年(\d{1,2})月(\d{1,2})日00[:：]00[-–—至~～]+24[:：]00')
FACE = re.compile(r'^(?:221上)?(?:12)?(03|08)综(?:放|采)工作面日分析报告')


def word_text(element):
    return ''.join(node.text or '' for node in element.iter(WORD + 't'))


def read_report(path):
    with ZipFile(path) as package:
        body = ET.fromstring(package.read('word/document.xml')).find(WORD + 'body')
        core = ET.fromstring(package.read('docProps/core.xml')) if 'docProps/core.xml' in package.namelist() else None
    date = None
    heading = None
    for index, item in enumerate(body):
        if item.tag != WORD + 'tbl':
            paragraph = re.sub(r'\s+', '', word_text(item))
            match = FULL_DAY.search(paragraph) if date is None else None
            if match:
                date = dt.date(*map(int, match.groups()))
            face = FACE.search(paragraph)
            if face:
                heading = face.group(1)
            elif paragraph.endswith('日分析报告') and re.search(r'\d', paragraph):
                heading = None
            continue
        if heading != '03' or date is None:
            continue
        rows = [[word_text(cell).strip() for cell in row.findall(WORD + 'tc')]
                for row in item.findall(WORD + 'tr')]
        if len(rows) < 2 or not all(term in ' '.join(rows[0]) for term in ('频次', '能量')):
            continue
        observed = rows[1]
        if len(observed) < 6 or observed[0].strip('日').replace('月', '.') != f'{date.month}.{date.day}':
            continue
        return date, {
            'source': path.relative_to(ROOT).as_posix(),
            'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'body_table_index_0based': index,
            'table_row_index_0based': 1,
            'core_created': core.findtext(DCTERMS + 'created', '') if core is not None else '',
            'core_modified': core.findtext(DCTERMS + 'modified', '') if core is not None else '',
            'raw_row': observed[:6],
        }
    return None


def agree(records):
    signatures = {tuple(record['raw_row'][1:5]) for record in records}
    if len(signatures) != 1:
        return 'conflicting_source_numeric_values', None, None, None
    total, _, cd, maximum = next(iter(signatures))
    if not all(re.fullmatch(r'\d+', x) for x in (total, cd)):
        return 'non_integer_or_annotated_counts', None, None, None
    try:
        maximum = float(maximum.upper().replace('J', '').replace(',', '').strip())
    except ValueError:
        return 'unparsed_maximum', None, None, None
    total, cd = int(total), int(cd)
    if cd > total or (cd > 0) != (maximum >= THRESHOLD_J):
        return 'maximum_or_count_inconsistent', None, None, None
    return 'accepted', total, cd, maximum


def has_nine(values, day, lag=2):
    return all(day - dt.timedelta(days=k) in values for k in range(lag, lag + 9))


def support(values, start, end):
    start, end = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    counts = {d: marks for d, marks in values.items() if start <= d <= end and has_nine(values, d)}
    return {'days': len(counts), 'positive_days': sum(n[1] > 0 for n in counts.values()),
            'cd': sum(n[1] for n in counts.values()), 'all_zero_days': sum(n[0] == 0 for n in counts.values())}


def source_support():
    labels = {'cd_and_total_match': {}, 'only_cd_must_match': {}}
    with SOURCE1208.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            if row['matches_cd_count'] != 'True' or not all(row[k].isdigit() for k in ('report_count', 'report_cd_count')):
                continue
            total, cd = map(int, (row['report_count'], row['report_cd_count']))
            if cd > total:
                continue
            day = dt.date.fromisoformat(row['date'])
            labels['only_cd_must_match'][day] = (total, cd)
            if row['matches_total_count'] == 'True':
                labels['cd_and_total_match'][day] = (total, cd)
    return {key: {'train_2022_through_oct31': support(values, '2022-01-01', '2022-10-31'),
                  'validation_2022_nov_dec': support(values, '2022-11-01', '2022-12-31')}
            for key, values in labels.items()}


def main():
    reports = defaultdict(list)
    errors = []
    for year in ('2022', '2023'):
        for path in sorted((LATEST / year).rglob('*.docx')):
            if path.name.startswith('~$'):
                continue
            try:
                report = read_report(path)
            except (KeyError, OSError, BadZipFile, ET.ParseError, TypeError) as error:
                errors.append({'path': path.relative_to(ROOT).as_posix(), 'error': type(error).__name__})
                continue
            if report:
                date, record = report
                reports[date].append(record)

    verified = {}
    audit = []
    for date, records in sorted(reports.items()):
        status, total, cd, maximum = agree(records)
        if status == 'accepted':
            verified[date] = (total, cd)
        first = records[0]
        row = {'date': date.isoformat(), 'status': status, 'n_sos': total, 'n_cd_report': cd,
               'max_j_report': maximum, 'max_position_raw': first['raw_row'][5], 'source_count': len(records),
               **{k: v for k, v in first.items() if k != 'raw_row'}, 'raw_cd_cell': first['raw_row'][3],
               'sources_json': json.dumps(records, ensure_ascii=False)}
        audit.append(row)
    for row in audit:
        day = dt.date.fromisoformat(row['date'])
        row['eligible_d_minus_2_nine'] = row['status'] == 'accepted' and has_nine(verified, day)
        row['eligible_d_minus_1_nine'] = row['status'] == 'accepted' and has_nine(verified, day, lag=1)

    summary = {'face': '1203', 'report_days': len(audit), 'report_sources': sum(row['source_count'] for row in audit),
               'status': dict(Counter(row['status'] for row in audit)), 'first_report_date': audit[0]['date'],
               'last_report_date': audit[-1]['date'], 'valid_cd_count': sum(cd for _, cd in verified.values()),
               'valid_positive_days': sum(cd > 0 for _, cd in verified.values()),
               'valid_reported_all_zero_days': sum(total == 0 for total, _ in verified.values()),
               'target_1203_frozen_period': support(verified, '2023-01-01', '2023-12-31'),
               'source_1208_frozen_period': source_support(), 'read_errors': errors,
               'times': 'Full-day monitoring period appears in the document. Original receipt times are unavailable.',
               'labels': 'SOS report column headed >1e4 J; no native event coordinates or blast-resolved catalogue.'}

    with (OUT / '1203_sos_daily_audit.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(audit[0]))
        writer.writeheader()
        writer.writerows(audit)
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
