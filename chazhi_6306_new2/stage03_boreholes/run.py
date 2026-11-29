"""四孔 DXF 的可追溯读取；不修改原图，不生成三维地质或训练输入。"""
from pathlib import Path
from collections import Counter
import argparse
import csv
import hashlib
import json
import math
import re

import ezdxf
import numpy as np

ROOT = Path(__file__).resolve().parent
BANKS = {
    'drilling': {'name': '钻探成果', 'bottom': (58.5, 61.2), 'thickness': (54.5, 57.5),
                 'lithology': (61.5, 66.5), 'marker': (66.5, 69.5), 'sequence': (70.5, 71.6)},
    'logging': {'name': '测井成果', 'bottom': (83, 86.5), 'thickness': (87, 90.5),
                'marker': (79, 83)},
    'composite': {'name': '综合成果', 'bottom': (100, 103.2), 'thickness': (103.8, 107),
                  'marker': (95.8, 100), 'sequence': (95.2, 95.8)},
}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_json(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(p, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for row in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                        for k, v in row.items()})


def number(text, parentheses=False):
    s = re.sub(r'\s+', '', text)
    if parentheses and s.startswith('(') and s.endswith(')'):
        s = s[1:-1]
    return float(s) if re.fullmatch(r'[+-]?\d+(?:\.\d+)?', s) else None


def extract_texts(doc):
    rows = []
    # These four verified files contain native TEXT, no INSERT/MTEXT.
    # Fail explicitly on a changed template instead of silently skipping block text.
    if any(e.dxftype() in {'INSERT', 'MTEXT'} for e in doc.modelspace()):
        raise ValueError('出现未验证的块或多行文字，请先核查模板')
    for e in doc.modelspace().query('TEXT'):
        _, pos, _ = e.get_placement()
        pos = e.ocs().to_wcs(pos)
        rows.append({'handle': e.dxf.handle, 'layer': e.dxf.layer,
                     'text': e.plain_text(), 'raw_text': e.dxf.text,
                     'x': pos.x, 'y': pos.y, 'z': pos.z,
                     'height': e.dxf.height, 'rotation': e.dxf.rotation})
    return rows


def in_col(r, col):
    return col[0] <= r['x'] < col[1]


def same_row(texts, anchor, col):
    return [r for r in texts if in_col(r, col) and abs(r['y'] - anchor['y']) < .005]


def reference(r):
    return {'handle': r['handle'], 'text': r['text'], 'x': r['x'], 'y': r['y']}


def local_xy(world_xy, registration):
    cfg = registration['world_to_face_local']
    a = math.radians(cfg['clockwise_degrees'])
    rot = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
    return (np.asarray(world_xy) - cfg['origin_world_xy_m']) @ rot.T


def fit_circle(points):
    p = np.asarray(points)
    origin = p.mean(axis=0)
    q = p - origin
    c = np.linalg.lstsq(np.column_stack((2 * q, np.ones(len(q)))), (q * q).sum(axis=1), rcond=None)[0]
    center = origin + c[:2]
    radius = math.sqrt(c[2] + sum(c[:2] ** 2))
    return center, radius, float(np.max(np.abs(np.linalg.norm(p - center, axis=1) - radius)))


def parse_hole(hole, spec, inp, registration, symbol):
    path = inp / 'dxf' / spec['filename']
    if sha256(path) != spec['sha256']:
        raise ValueError(f'{hole}: 输入哈希改变，须重新验证列位置和例外条目')
    doc = ezdxf.readfile(path)
    texts = extract_texts(doc)
    by_handle = {r['handle']: r for r in texts}
    header = {name: by_handle[h] for name, h in {
        'source_X': '1BB', 'source_Y': '1BC', 'collar_z': '1BD',
        'terminal_depth': '1BE', 'terminal_formation': '1BF'}.items()}
    collar = {'borehole_id': hole, 'source_file': spec['filename'], 'source_sha256': spec['sha256'],
              'source_X_m': number(header['source_X']['text']),
              'source_Y_m': number(header['source_Y']['text']),
              'collar_elevation_m': number(header['collar_z']['text']),
              'terminal_depth_m': number(header['terminal_depth']['text']),
              'terminal_formation': header['terminal_formation']['text'],
              'header_refs': {k: reference(v) for k, v in header.items()},
              'vertical_datum_verified': False, 'borehole_deviation_verified': False,
              'seismic_z_same_datum_verified': False, 'epsg_verified': False}
    # Numeric relation verified against registered plan symbols, not an EPSG conversion.
    world = np.array([collar['source_Y_m'] + 19000000, collar['source_X_m']])
    uv = local_xy(world, registration)
    collar.update(world_x_m=float(world[0]), world_y_m=float(world[1]),
                  local_u_m=float(uv[0]), local_v_m=float(uv[1]))
    cad = np.array(symbol['cad_wcs_xyz'])[:, :2]
    matrix = np.array(registration['cad_to_world_column_vector_matrix'])
    plan_world = cad @ matrix.T + registration['cad_to_world_translation_m']
    center, radius, fit_error = fit_circle(local_xy(plan_world, registration))
    collar.update(plan_symbol_handle=symbol['top_handle'], plan_symbol_layer=symbol['layer'],
                  plan_circle_local_u_m=float(center[0]), plan_circle_local_v_m=float(center[1]),
                  plan_symbol_radius_m=radius, plan_circle_fit_max_residual_m=fit_error,
                  collar_plan_xy_discrepancy_m=float(np.linalg.norm(uv - center)))
    # Deliberately do not use CAD entity Z as collar elevation.
    boundary = doc.entitydb[spec['body_bottom_line_handle']]
    points = list(boundary.get_points('xy'))
    bottom_y = min(y for x, y in points)
    if max(y for x, y in points) - bottom_y > 1e-6 or max(x for x, y in points) - min(x for x, y in points) < 100:
        raise ValueError(f'{hole}: 表体底线不符合已验证模板')
    body = [r for r in texts if bottom_y < r['y'] < -8.5]
    intervals, issues = [], []
    for bank, cols in BANKS.items():
        candidates = sorted((r for r in body if in_col(r, cols['bottom']) and number(r['text']) is not None),
                            key=lambda r: -r['y'])
        previous = 0.0
        for order, b in enumerate(candidates, 1):
            bottom = number(b['text'])
            ts = same_row(body, b, cols['thickness'])
            nums = [r for r in ts if number(r['text']) is not None]
            split = spec['split_thickness_handles'].get(b['handle']) if bank == 'logging' else None
            if split:
                components = [by_handle[h] for h in split]
                thick = round(sum(number(r['text'], parentheses=True) for r in components), 6)
                method = 'sum_of_split_printed_components'
                printed = None
            elif len(nums) == 1:
                components = nums
                thick = number(nums[0]['text'])
                printed = thick
                method = 'single_printed_value'
            else:
                raise ValueError(f'{hole}/{bank}/{b["handle"]}: 厚度匹配不唯一；不能跳过')
            if bottom <= previous or thick <= 0:
                raise ValueError(f'{hole}/{bank}/{b["handle"]}: 非正厚度或深度不递增')
            names = same_row(body, b, cols['lithology']) if 'lithology' in cols else []
            markers = same_row(body, b, cols['marker'])
            seq = same_row(body, b, cols['sequence']) if 'sequence' in cols else []
            lith = '|'.join(r['text'] for r in names)
            marker = '|'.join(r['text'] for r in markers)
            coal = lith if '煤' in lith else (marker if '煤' in marker else '')
            top = round(bottom - thick, 6)
            gap = round(top - previous, 6)
            status = 'consistent' if abs(gap) <= .011 else 'thickness_depth_conflict'
            row = {'interval_id': f'{hole}:{bank}:{b["handle"]}', 'borehole_id': hole,
                   'source_file': spec['filename'], 'source_sha256': spec['sha256'],
                   'bank': bank, 'bank_cn': cols['name'], 'row_order': order,
                   'source_sequence': '|'.join(r['text'] for r in seq),
                   'lithology_text': lith, 'marker_text': marker, 'coal_name': coal,
                   'lithology_state': 'no_core' if lith == '无芯' else ('direct_text' if lith else ('coal_marker_only' if coal else 'unknown')),
                   'bottom_depth_m': bottom, 'printed_thickness_m': printed,
                   'interpreted_gross_thickness_m': thick, 'thickness_method': method,
                   'top_from_bottom_minus_thickness_m': top, 'top_from_previous_bottom_m': previous,
                   'depth_increment_m': round(bottom - previous, 6), 'continuity_gap_m': gap,
                   'quality_status': status, 'approved_for_voxelization': False,
                   'bottom_ref': reference(b), 'thickness_refs': [reference(r) for r in components],
                   'lithology_refs': [reference(r) for r in names], 'marker_refs': [reference(r) for r in markers]}
            intervals.append(row)
            if status != 'consistent':
                issues.append({'code': 'THICKNESS_DEPTH_CONFLICT', 'borehole_id': hole,
                               'interval_id': row['interval_id'], 'bank': bank,
                               'details': f'前层底 {previous:.2f}，本层底 {bottom:.2f}，所印层厚 {thick:.2f}；两种顶界相差 {gap:+.2f} m；保留原值，禁止自动修正。'})
            if split:
                issues.append({'code': 'SPLIT_THICKNESS_ANNOTATION', 'borehole_id': hole,
                               'interval_id': row['interval_id'], 'bank': bank,
                               'details': f'分行厚度 {" + ".join(r["text"] for r in components)}；含括号项总和 {thick:.2f} m 与深度差核对。括号项属性及子层顶底暂不判定。'})
            previous = bottom
        names = Counter(r['coal_name'] for r in intervals if r['bank'] == bank and r['coal_name'])
        for name, count in names.items():
            if count > 1:
                issues.append({'code': 'REPEATED_COAL_NAME', 'borehole_id': hole, 'bank': bank,
                               'details': f'{name} 在本栏出现 {count} 次，保留各深度；不自动去重或改层名。'})
    return collar, intervals, texts, issues


def compare_coal3(collars, intervals):
    rows = []
    for c in collars:
        for r in intervals:
            if r['borehole_id'] != c['borehole_id'] or r['coal_name'] != '3上煤':
                continue
            top = r['top_from_bottom_minus_thickness_m']
            rows.append({'borehole_id': c['borehole_id'], 'bank': r['bank'], 'bank_cn': r['bank_cn'],
                         'top_depth_m': top, 'bottom_depth_m': r['bottom_depth_m'],
                         'thickness_m': r['interpreted_gross_thickness_m'],
                         'collar_elevation_m': c['collar_elevation_m'],
                         'top_z_vertical_assumption_m': round(c['collar_elevation_m'] - top, 4),
                         'bottom_z_vertical_assumption_m': round(c['collar_elevation_m'] - r['bottom_depth_m'], 4),
                         'z_status': '仅孔口标高减孔深的竖直孔假设值；未核孔斜及与微震的高程基准',
                         'preferred_for_coal3_review': r['bank'] == ('logging' if c['borehole_id'] == '东30' else 'composite'),
                         'approved_for_voxelization': False, 'interval_id': r['interval_id'],
                         'bottom_handle': r['bottom_ref']['handle'],
                         'thickness_handles': '|'.join(x['handle'] for x in r['thickness_refs'])})
    return rows


def report_checks(intervals, evidence):
    """Explicit source contrasts; report text never overwrites DXF values."""
    by_id = {r['interval_id']: r for r in intervals}
    issues = []
    for rid, report_name, table in [('补37:drilling:562', '中细砂岩', '2-6'), ('补30:drilling:3A1', '中砂岩', '2-6')]:
        r = by_id[rid]
        issues.append({'code': 'REPORT_DXF_LITHOLOGY_DIFFERENCE', 'borehole_id': r['borehole_id'],
                       'interval_id': rid, 'report_table': table,
                       'details': f'厚 {r["interpreted_gross_thickness_m"]:.2f} m：DXF为“{r["lithology_text"]}”，报告为“{report_name}”；不择一覆盖。'})
    seam = by_id['170:drilling:3A2']; rock = by_id['170:drilling:392']
    distance = round(seam['top_from_bottom_minus_thickness_m'] - rock['bottom_depth_m'], 2)
    issues.append({'code': 'REPORT_DXF_DISTANCE_DIFFERENCE', 'borehole_id': '170', 'interval_id': rock['interval_id'],
                   'report_table': '2-7', 'dxf_seam_top_to_rock_bottom_m': distance,
                   'report_distance_m': 87.71,
                   'details': f'13.38 m细粒砂岩：由同栏深度算得3上煤顶界至其底界距离 {distance:.2f} m；报告写87.71 m，尚需核对距离定义、层位及资料版本。'})
    # These are separate cross-document links, not original DXF lithology.
    links = []
    for handle, lith in [('FFD', '粉砂岩'), ('FFF', '泥岩'), ('1003', '泥岩'), ('1005', '中砂岩')]:
        r = by_id['东30:logging:' + handle]
        links.append({'interval_id': r['interval_id'], 'borehole_id': '东30', 'dxf_lithology_text': r['lithology_text'],
                      'proposed_report_lithology': lith, 'bottom_depth_m': r['bottom_depth_m'],
                      'top_depth_m': r['top_from_bottom_minus_thickness_m'],
                      'thickness_m': r['interpreted_gross_thickness_m'],
                      'source_file': evidence['source_filename'], 'source_sha256': evidence['source_sha256'],
                      'table': '2-6', 'match_basis': '孔号、3上煤顶底板相对顺序及层厚一致；跨文档关联，保留独立来源',
                      'approved_for_voxelization': False})
    return issues, links


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=ROOT / 'outputs')
    ap.add_argument('--no-plots', action='store_true')
    args = ap.parse_args()
    out = args.output.resolve()
    # Input folder and all of its children are immutable.
    inp = (ROOT / 'inputs').resolve()
    if out == inp or inp in out.parents:
        raise ValueError('输出不得写入原始输入目录')
    out.mkdir(parents=True, exist_ok=True)
    config = json.loads((inp / 'template_config.json').read_text(encoding='utf-8'))
    reg = json.loads((inp / 'registration.json').read_text(encoding='utf-8'))
    symbols = {r['borehole_id']: r for r in json.loads((inp / 'plan_collar_symbols.json').read_text(encoding='utf-8'))}
    collars, intervals, issues = [], [], []
    for hole, spec in config['holes'].items():
        c, rs, ts, problems = parse_hole(hole, spec, inp, reg, symbols[hole])
        collars.append(c); intervals.extend(rs); issues.extend(problems)
        write_json(out / (hole + '_raw_texts.json'), ts)
        write_csv(out / (hole + '_raw_texts.csv'), ts)
    seams = compare_coal3(collars, intervals)
    for hole in ['补30', '补37']:
        a = next(r for r in seams if r['borehole_id'] == hole and r['bank'] == 'drilling')
        b = next(r for r in seams if r['borehole_id'] == hole and r['bank'] == 'composite')
        issues.append({'code': 'COAL3_BANK_DISCREPANCY', 'borehole_id': hole,
                       'top_drilling_minus_composite_m': round(a['top_depth_m'] - b['top_depth_m'], 4),
                       'thickness_drilling_minus_composite_m': round(a['thickness_m'] - b['thickness_m'], 4),
                       'details': '钻探与综合成果不同。优先综合栏仅作为煤层复核候选，不平移整套钻探岩层。'})
    report_issues, links = report_checks(intervals, json.loads((inp / 'report_evidence.json').read_text(encoding='utf-8')))
    issues += report_issues
    for name, rows in [('borehole_collars', collars), ('intervals_by_source_bank', intervals),
                       ('coal3_comparison', seams), ('issues', issues), ('report_lithology_links', links)]:
        write_json(out / (name + '.json'), rows)
        write_csv(out / (name + '.csv'), rows)
    summary = {'status': 'EXTRACTED_WITH_EXPLICIT_CONFLICTS_NOT_APPROVED_FOR_VOXELIZATION',
               'borehole_count': len(collars), 'interval_record_count': len(intervals),
               'counts_by_hole_bank': dict(Counter(r['borehole_id'] + '/' + r['bank'] for r in intervals)),
               'issue_counts': dict(Counter(r['code'] for r in issues)),
               'max_collar_plan_xy_discrepancy_m': max(c['collar_plan_xy_discrepancy_m'] for c in collars),
               'notes': ['287条为三个成果栏合计记录，不等于287个独立物理岩层。',
                         '所有地质体素准入标记为False；缺孔斜、基准一致性及层序冲突复核。',
                         '柱状图绘图平面坐标不是矿区坐标；定位只读取孔口表头坐标。',
                         '原图单位标记不用于把厚度缩小1000倍。厚度、孔深、孔口坐标均按表内米值读取。',
                         'CAD符号残差仅反映图内一致性，不能代表测量精度。']}
    write_json(out / 'summary.json', summary)
    manifest = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(inp.rglob('*')) if p.is_file()}
    write_json(out / 'input_manifest.json', manifest)
    if not args.no_plots:
        from plots import create_plots
        create_plots(inp, out, collars, intervals, seams)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
