"""Read historical catalogues and the dated CAD front inventory without modifying them."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import os
from struct import unpack_from

import numpy as np
import pandas as pd
import shapely


WORKSPACE = Path(__file__).resolve().parents[2]
PROJECT = WORKSPACE / 'chazhi_6306_new6'
CATALOGUE_DIR = Path(os.environ.get('DONGTAN_CATALOGUE_DIR', 'D:/workspace/python/data/dongtan'))
CATALOGUES = tuple(CATALOGUE_DIR / f for f in ('6303-1.xls', '6305.xls'))
CAD = WORKSPACE / 'chazhi_6306_new2/6306_stage02_registration_v3/results'
CAD_ITEMS = CAD / 'registered_geometry.jsonl'
CAD_LABELS = CAD / 'registered_labels.csv'
WINDOWS = {
    '6303': ('2018-12-01', '2020-02-11'),
    '6304': ('2015-12-01', '2016-12-11'),
    '6305': ('2017-08-01', '2018-08-31'),
}
# Each Roman month label lies between the previous boundary and the listed
# end boundary. The last boundary is identified by the dated stop label.
CAD_FRONTS = {
    '6303': ('2018-11', '1EDA6 1EDA3 1EDA1 1ED9F 1ED9D 1ED9B 1ED99 1ED97 1ED95 1ED93 1ED91 1ED8F 1ED8D 1ED87 1ED86 1ED82',
             '1EDA7 1EDA5 1EDA2 1EDA0 1ED9E 1ED9C 1ED9A 1ED98 1ED96 1ED94 1ED92 1ED90 1ED8E 1ED8C 1ED8B 1ED85'),
    '6304': ('2015-12', '16C05 16C67 16CB4 16CE5 16D42 16DA4 16F23 16FD3 16FEA 17068 1713A 1720A 17259',
             '16C04 16C68 16CB3 16CE4 16D43 16DA5 16F24 16FD2 16FE9 17067 1713B 1720B 1725B'),
    '6305': ('2017-08', '18203 18206 18208 1820A 18210 1820D 18270 1836B 18369 183D9 1849A 184BF 18EF9',
             '18204 18205 18207 18209 1820B 1820C 18271 182F1 1836A 183DA 1849B 184BE 18EBF'),
}
ROMAN = tuple('ⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩⅪⅫ')
SOURCE_FIELDS = ('日期', '时间', 'X[m]', 'Y[m]', 'Z[m]', '能量[J]', '位置', '巷道', '煤层', '备注')
KEY_FIELDS = ['timestamp', 'world_x_m', 'world_y_m', 'z_m', 'energy_j']


def biff_catalogue(path):
    """Read the two supplied standalone BIFF2 streams, including source row numbers."""
    content = path.read_bytes()
    cells = defaultdict(dict)
    offset = 0
    while offset < len(content):
        if len(content) - offset < 4:
            raise ValueError(f'Truncated BIFF record header in {path} at byte {offset}')
        opcode, length = unpack_from('<HH', content, offset)
        body = offset + 4
        end = body + length
        if end > len(content):
            raise ValueError(f'Truncated BIFF record in {path} at byte {offset}')
        if opcode == 0x0204:
            if length < 8:
                raise ValueError(f'Invalid BIFF label length in {path} at byte {offset}')
            row, col, _, size = unpack_from('<HHHH', content, body)
            if body + 8 + size > end:
                raise ValueError(f'BIFF label crosses its record boundary in {path} at byte {offset}')
            cells[row][col] = content[body + 8:body + 8 + size].decode('gb18030')
        elif opcode == 0x0203:
            if length < 14:
                raise ValueError(f'Invalid BIFF number length in {path} at byte {offset}')
            row, col, _, value = unpack_from('<HHHd', content, body)
            cells[row][col] = value
        offset = end
    if cells.pop(0, {}) != dict(enumerate(SOURCE_FIELDS)):
        raise ValueError(f'Unexpected sheet header in {path}')
    rows = [[row + 1, path.name, *(cells[row].get(col) for col in range(len(SOURCE_FIELDS)))]
            for row in sorted(cells)]
    return pd.DataFrame(rows, columns=['source_row', 'source_file', 'day_text', 'time_text',
                                      'world_x_m', 'world_y_m', 'z_m', 'energy_j',
                                      'place', 'road', 'seam', 'remark'])


def historical_frames(geometry, polygons, registration):
    raw = pd.concat([biff_catalogue(path) for path in CATALOGUES], ignore_index=True)
    raw['timestamp'] = pd.to_datetime(raw['day_text'] + ' ' + raw['time_text'], errors='coerce')
    raw['day'] = raw['timestamp'].dt.normalize()
    frame = registration['world_to_face_local']
    theta = np.deg2rad(frame['clockwise_degrees'])
    matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    raw[['u_m', 'v_m']] = (raw[['world_x_m', 'world_y_m']].to_numpy() - frame['origin_world_xy_m']) @ matrix
    tagging = raw['place'].str.cat(raw['remark'], na_rep='', sep=' ')
    output = {}
    for face, window in WINDOWS.items():
        valid = (raw['day'].between(*window) & raw['energy_j'].gt(0)
                 & raw[KEY_FIELDS].notna().all(axis=1))
        valid &= tagging.str.contains(f'{face}|63上{face[-2:]}', regex=True)
        subset = raw.loc[valid].copy()
        subset['source_ref'] = subset['source_file'] + ':' + subset['source_row'].astype(str)
        subset['source_refs'] = subset.groupby(KEY_FIELDS, sort=False)['source_ref'].transform('|'.join)
        subset = subset.drop_duplicates(subset=KEY_FIELDS).reset_index(drop=True)
        subset['face'] = face
        subset['event_id'] = face + ':' + subset['source_ref']
        u, v = geometry[face]['edges']
        subset['in_map'] = subset['u_m'].between(u[0], u[-1]) & subset['v_m'].between(v[0], v[-1])
        points = shapely.points(subset[['u_m', 'v_m']].to_numpy())
        for other, polygon in polygons.items():
            subset[f'xy_in_{other}'] = shapely.covers(polygon, points)
        output[face] = subset
    catalogue = pd.concat(output.values(), ignore_index=True)
    assert not catalogue.duplicated(KEY_FIELDS).any(), 'Same physical record assigned to two faces'
    return output, catalogue


def monthly_fronts(polygons):
    """Return auditable CAD month limits, not inferred daily actual footage."""
    handles = {key for _, row, _ in CAD_FRONTS.values() for key in row.split()}
    geometry = {}
    with CAD_ITEMS.open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['top_handle'] in handles:
                assert row['top_handle'] not in geometry
                geometry[row['top_handle']] = np.array(row['face_local_uv_m'])
    assert set(geometry) == handles
    labels = pd.read_csv(CAD_LABELS, dtype={'source_handle': str}).set_index('source_handle')
    assert labels.index.is_unique
    rows = []
    for face, (first, lines, texts) in CAD_FRONTS.items():
        left_u, low_v, _, high_v = polygons[face].bounds
        mid_v = (low_v + high_v) / 2
        for i, (handle, text_handle) in enumerate(zip(lines.split(), texts.split(), strict=True)):
            month = pd.Period(first, freq='M') + i
            vertices = geometry[handle]
            order = np.argsort(vertices[:, 1])
            # The center of the transverse segment at the face's centerline;
            # both endpoints are retained for an independent visual check.
            right_u = float(np.interp(mid_v, vertices[order, 1], vertices[order, 0]))
            label = labels.loc[text_handle]
            if face == '6305' and month == pd.Period('2018-08'):
                assert '2018.08.31' in label['text']
                assert abs(right_u - label['local_u_m']) < 30
            else:
                assert label['text'] == ROMAN[month.month - 1], (face, month, label['text'])
                assert left_u - 30 < label['local_u_m'] < right_u + 30, (face, month, label['local_u_m'])
            assert right_u > left_u
            assert np.ptp(vertices[:, 1]) >= .70 * (high_v - low_v)
            rows.append({'face': face, 'month': str(month), 'front_low_u_m': left_u,
                         'front_high_u_m': right_u, 'lane_low_v_m': float(vertices[:, 1].min()),
                         'lane_high_v_m': float(vertices[:, 1].max()), 'line_handle': handle,
                         'label_handle': text_handle, 'label_u_m': float(label['local_u_m']),
                         'label': label['text'], 'line_vertices_uv_m': json.dumps(vertices.tolist())})
            left_u = right_u
    return pd.DataFrame(rows)
