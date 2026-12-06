"""Recheck Dongtan 6306 geology observation dates and dateable map coverage."""

from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
from math import cos, radians, sin
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from shapely.geometry import Polygon, box


OUTPUT = Path(__file__).resolve().parent
ROOT = OUTPUT.parent
WORKSPACE = ROOT.parent
DATA = WORKSPACE / 'all_data' / '东滩' / '4.23东滩'
RESEARCH = '2.矿井开展的研究报告'
REPORT_SUBDIR = Path(RESEARCH) / '6.地震勘探及精细解释报告'
REPORTS = DATA / RESEARCH / REPORT_SUBDIR
PRIOR = WORKSPACE / 'chazhi_6306_new2' / 'data' / 'raw' / 'materials'
MAIN = WORKSPACE / 'chazhi_6306_new6'
REPORT_2019 = '东滩煤矿精细解释报告6、7采区.docx'
REPORT_2021 = '五采区三维物探精细解释成果报告（20210406）.docx'
REPORT_2022 = '东滩煤矿滋阳断层高密度三维地震勘探成果报告-2022.2.16.docx'
BJT = timezone(timedelta(hours=8))
CUTOFFS = ('2021-12-31', '2022-12-31')

sys.path.insert(0, str(ROOT))
from strata_audit import verify_anchors


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def report_xml(path):
    with ZipFile(path) as archive:
        core = ET.fromstring(archive.read('docProps/core.xml'))
        body = ET.fromstring(archive.read('word/document.xml'))
        relationships = ET.fromstring(archive.read('word/_rels/document.xml.rels'))
        members = archive.namelist()
        relation_targets = {item.get('Id'): item.get('Target') for item in relationships}
    times = {item.tag.rsplit('}', 1)[-1]: datetime.fromisoformat(item.text.replace('Z', '+00:00'))
             .astimezone(BJT).isoformat() for item in core if item.tag.endswith(('}created', '}modified'))}
    paragraphs = []
    figure_relationships = []
    for paragraph in body.iter():
        if not paragraph.tag.endswith('}p'):
            continue
        text = ''.join(item.text or '' for item in paragraph.iter() if item.tag.endswith('}t')).strip()
        assets = [relation_targets[value] for item in paragraph.iter() for key, value in item.attrib.items()
                  if key.endswith('}embed') and value in relation_targets]
        if assets:
            figure_relationships.append(dict(text_paragraph_index=len(paragraphs), members=assets))
        if text:
            paragraphs.append(text)
    external = [item.get('Target') for item in relationships if item.get('TargetMode') == 'External']
    report = dict(source=path.relative_to(WORKSPACE).as_posix(), sha256=digest(path),
                  ooxml_version_times_bjt=times, media=Counter(Path(name).suffix.lower() for name in members
                  if name.startswith('word/media/') and not name.endswith('/')),
                  embedded_files=[name for name in members if name.startswith('word/embeddings/')],
                  cad_links=external, figure_relationships=figure_relationships)
    return paragraphs, report


def coordinates_between(paragraphs, left, right):
    start = next(i for i, item in enumerate(paragraphs) if item == left)
    end = next(i for i in range(start + 1, len(paragraphs)) if paragraphs[i].startswith(right))
    numbers = [float(value) for value in paragraphs[start:end] if re.fullmatch(r'\d{7,8}\.\d{2,4}', value)]
    return list(zip(numbers[::2], numbers[1::2], strict=True))


def study_overlap(points, domain, transform, report_column_order):
    origin_x, origin_y = transform['origin_world_xy_m']
    angle = radians(transform['clockwise_degrees'])
    xy = points if report_column_order == 'northing_easting' else [(y, x) for x, y in points]
    dxdy = [(easting + 19_000_000.0 - origin_x, northing - origin_y) for northing, easting in xy]
    local = [(cos(angle) * dx + sin(angle) * dy, -sin(angle) * dx + cos(angle) * dy) for dx, dy in dxdy]
    polygon = Polygon(local)
    if not polygon.is_valid:
        raise ValueError('Report survey footprint self-intersects')
    overlap = polygon.intersection(domain).area
    return dict(report_column_order=report_column_order, table_points_m=points,
                local_xy_points_m=local, footprint_m2=polygon.area, overlap_m2=overlap,
                overlap_share_of_6306_xy=overlap / domain.area)


def select_report_evidence():
    domain_config = json.loads((MAIN / 'config' / 'domain.json').read_text(encoding='utf-8'))
    domain = box(*(domain_config[key] for key in ('x_min_m', 'y_min_m', 'x_max_m', 'y_max_m')))
    transform = json.loads((MAIN / 'data' / 'source' / 'project.json').read_text(encoding='utf-8'))['transform']
    paragraphs, first = report_xml(REPORTS / REPORT_2019)
    prior_hash = digest(PRIOR / RESEARCH / REPORT_SUBDIR / REPORT_2019)
    if prior_hash != first['sha256']:
        raise ValueError('2019 interpretation copies differ')
    six_area = coordinates_between(paragraphs, '表1-2  六采区勘探范围拐点坐标一览表', '1.3 三维地震勘探区地质任务')
    if len(six_area) != 12:
        raise ValueError('Expected 4 and 8 area vertices in table 1-2')
    first.update(conditional_scope_transform=transform, north_footprint=study_overlap(six_area[:4], domain, transform,
                 'northing_easting'), south_footprint=study_overlap(six_area[4:], domain, transform,
                 'northing_easting'), domain_xy_area_m2=domain.area, reported_compilation_month='2019-05',
                 file_matches_new2_copy=True,
                 salient_paragraphs=[text for text in paragraphs if len(text) < 200 and any(marker in text for marker in
                    ('共组合断层37条', '六采区共组合断层37条', 'O2-D7孔北侧', '东30钻孔的东侧', '生成d7XF'))])
    selected_assets = {'media/image2.png', 'media/image48.png', 'media/image70.png',
                       'media/image71.png', 'media/image74.png', 'media/image75.png'}
    first['figure_relationships'] = [row for row in first['figure_relationships']
                                 if selected_assets.intersection(row['members'])]
    first['body_entity_mentions'] = {name: sum(name in text for text in paragraphs)
                                    for name in ('6306', '63上06', 'LF22', 'LF48', 'LF41', 'LFQ4')}

    alternative_specs = (
        (REPORT_2021, '表1-1   解释边界拐点坐标', '1.3地质概况', 'northing_easting'),
        (REPORT_2022, '表1-1  三维地震勘探范围拐点坐标', '图1-1  东滩井田四邻关系示意图', 'easting_northing'),
    )
    alternative_reports = []
    for name, left, right, column_order in alternative_specs:
        text, evidence = report_xml(REPORTS / name)
        evidence.pop('figure_relationships')
        points = coordinates_between(text, left, right)
        evidence['conditional_scope'] = study_overlap(points, domain, transform, column_order)
        alternative_reports.append(evidence)
    return first, alternative_reports


def list_research_archive():
    source = DATA / (RESEARCH + '.rar')
    listing = subprocess.check_output(['tar', '-tf', str(source)], cwd=ROOT)
    try:
        names = listing.decode('utf-8').splitlines()
    except UnicodeDecodeError:
        names = listing.decode('gb18030').splitlines()
    seismic = [name for name in names if name.startswith(f'{REPORT_SUBDIR.as_posix()}/')]
    structure = [name for name in names if name.endswith('/4.矿井地质构造分布图.dwg')]
    if {Path(name).name for name in seismic} != {REPORT_2019, REPORT_2021, REPORT_2022} or len(structure) != 1:
        raise ValueError('Archive membership differs from the source inventory')
    return dict(source=source.relative_to(WORKSPACE).as_posix(), selected_members=seismic + structure,
                member_count=len(names))


def borehole_observations():
    anchors, columns = verify_anchors()
    by_hole = {row['borehole_id']: row for row in anchors}
    for row in columns:
        anchor = by_hole.get(row['borehole_id'])
        row['observation_before_or_by_cutoff'] = {day: row['completion_date_bjt'] <= day for day in CUTOFFS}
        row['as_of_documented_by_cutoff'] = {day: False for day in CUTOFFS}
        row['conditional_roof_elevation_m'] = anchor['roof_z_proxy_m'] if anchor else None
        row['common_seismic_z_datum_verified'] = False
    return dict(verified_dxf_title_blocks=columns, verified_coal_anchor_count=len(anchors),
                latest_anchor_completion_date_bjt=max(row['completion_date_bjt'] for row in anchors),
                eligible_3d_z_anchors_by_cutoff={day: 0 for day in CUTOFFS})


def main():
    primary, alternatives = select_report_evidence()
    native_geology = json.loads((OUTPUT / 'cad_native_geology.json').read_text(encoding='utf-8'))
    native_geology['model_layers'] = sorted({row['layer'] for row in native_geology.pop('models_and_block_counts')
                                             if row['layout_or_block'] == 'Model'})
    native_geology['map_title_block_date'] = next(row['value'] for row in native_geology['relevant_text']
                                                 if row['handle'] == '12A' and row['layer'] == '图签')
    payload = dict(timezone='Asia/Shanghai', cutoffs=CUTOFFS, interpretation_2019=primary,
                   surrounding_seismic_reports=alternatives, research_archive=list_research_archive(),
                   native_geology_drawing=native_geology, boreholes=borehole_observations(),
                   scope='conditional report-table coverage only, no linework digitization or predictive scoring')
    result = OUTPUT / 'geo_chronology_evidence.json'
    result.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(result)


if __name__ == '__main__':
    main()
