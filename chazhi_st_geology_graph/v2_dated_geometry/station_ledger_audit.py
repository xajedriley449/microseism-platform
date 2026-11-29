"""Audit historical roadway marker positions in the retained station ledger."""

from datetime import date
from pathlib import Path
from zipfile import ZipFile
import csv
import hashlib
import json
import re
from xml.etree import ElementTree

import numpy as np
import openpyxl
from openpyxl.utils.datetime import from_excel


VERSION = Path(__file__).resolve().parent
WORKSPACE = VERSION.parents[1]
SOURCE = (WORKSPACE / 'all_data' / '东滩' / '4.23东滩' / '5.微震监测系统' / '各类微震数据、底图'
          / '微震测站移动记录2024.3.19.xlsx')
REFERENCE = WORKSPACE / 'chazhi_6306_new6' / 'data' / 'source' / 'project.json'
CUTOFFS = (date(2021, 12, 31), date(2022, 12, 31))
CHAINAGE = re.compile(r'6306(?P<route>运顺|轨顺)(?P<chainage>\d{3,4})(?:米|m|M|处|$)')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ledger_history(workbook, transform):
    angle = np.deg2rad(transform['clockwise_degrees'])
    origin = np.asarray(transform['origin_world_xy_m'])
    rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    station = None
    records = []
    for row_index, row in enumerate(workbook['Sheet1'].iter_rows(values_only=True), 1):
        if row[1] is not None:
            station = str(row[1])
        if not isinstance(row[6], str) or not isinstance(row[2], (float, int)):
            continue
        label = CHAINAGE.match(row[6])
        if label is None:
            continue
        movement = from_excel(row[2], workbook.epoch).date()
        if movement > CUTOFFS[-1]:
            continue
        world = np.array(row[3:6], dtype=float)
        local = rotation @ (world[:2] - origin)
        records.append({'sheet': 'Sheet1', 'row': row_index, 'station_id_context': station,
                        'movement_date_bjt': movement.isoformat(), 'raw_excel_date': row[2],
                        'route': label['route'], 'nominal_chainage_m': int(label['chainage']),
                        'label': row[6], 'world_x_m': world[0], 'world_y_m': world[1], 'world_z_catalogue_m': world[2],
                        'local_x_m': local[0], 'local_y_m': local[1],
                        'local_x_minus_nominal_chainage_m': local[0] - int(label['chainage']),
                        'by_2021_12_31': movement <= CUTOFFS[0], 'by_2022_12_31': movement <= CUTOFFS[1]})
    return records


def summarize(records, cutoff):
    rows = [r for r in records if r['movement_date_bjt'] <= cutoff.isoformat()]
    routes = {}
    for label in ('轨顺', '运顺'):
        subset = [row for row in rows if row['route'] == label]
        unique = {(r['world_x_m'], r['world_y_m'], r['world_z_catalogue_m']): r for r in subset}
        xy = np.asarray([[r['local_x_m'], r['local_y_m']] for r in unique.values()])
        slope, intercept = np.polyfit(xy[:, 0], xy[:, 1], 1)
        residual = xy[:, 1] - (slope * xy[:, 0] + intercept)
        delta = [r['local_x_minus_nominal_chainage_m'] for r in unique.values()]
        routes[label] = {'n_rows': len(subset), 'n_distinct_xyz': len(unique),
                         'listed_chainages_m': sorted({r['nominal_chainage_m'] for r in subset}),
                         'local_x_range_m': [float(xy[:, 0].min()), float(xy[:, 0].max())],
                         'local_y_range_m': [float(xy[:, 1].min()), float(xy[:, 1].max())],
                         'local_x_minus_nominal_chainage_range_m': [min(delta), max(delta)],
                         'lateral_fit_absolute_residual_max_m': float(abs(residual).max()),
                         'lateral_fit_slope_m_per_m': float(slope)}
    return {'n_rows': len(rows), 'n_distinct_xyz': sum(r['n_distinct_xyz'] for r in routes.values()),
            'observed_movement_date_min': min(r['movement_date_bjt'] for r in rows),
            'observed_movement_date_max': max(r['movement_date_bjt'] for r in rows), 'routes': routes}


def main():
    project = json.loads(REFERENCE.read_text(encoding='utf-8'))
    transform = project['transform']
    with ZipFile(SOURCE) as archive:
        core = ElementTree.fromstring(archive.read('docProps/core.xml'))
        timestamps = {child.tag.rsplit('}', 1)[-1]: child.text for child in core
                      if child.tag.rsplit('}', 1)[-1] in ('created', 'modified')}
    workbook = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
    records = ledger_history(workbook, transform)
    workbook.close()
    report = {'workbook': str(SOURCE.relative_to(WORKSPACE)), 'workbook_sha256': digest(SOURCE),
              'file_core_metadata': timestamps, 'native_sheet': 'Sheet1',
              'note': 'Movement dates are reported historical dates in a later workbook revision. '
                      'They are distinct from publication and do not identify exact points on the route DWGs. '
                      'Lateral summaries use observed marker positions and do not extend route endpoints.',
              'coordinate_reference': str(REFERENCE.relative_to(WORKSPACE)),
              'coordinate_reference_sha256': digest(REFERENCE),
              'cutoff_summary': {cutoff.isoformat(): summarize(records, cutoff) for cutoff in CUTOFFS}}
    (VERSION / 'station_ledger_audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    with (VERSION / 'station_ledger_history.csv').open('w', encoding='utf-8-sig', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f'Audited {len(records)} roadway-marker movements in {SOURCE.name}')


if __name__ == '__main__':
    main()
