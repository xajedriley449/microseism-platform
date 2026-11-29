"""Read native candidate DWGs via the local Autodesk core console, without saving them."""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import ezdxf


VERSION = Path(__file__).resolve().parent
RAW = VERSION.parent.parent / 'all_data' / '东滩' / '4.23东滩'
AUTOCAD = Path('E:/Program Files/Autodesk/AutoCAD 2026/accoreconsole.exe')
CANDIDATES = {
    'geology': '4.矿井地质构造分布图.dwg',
    'monitoring': '全矿井定位底图.fdwg.dwg',
    'engineering_202404': '东滩煤矿2024年4月采掘工程平面图.dwg',
}
DATE_TEXT = re.compile(r'(?:19|20)\d{2}(?:[年./\-]\d{1,2}(?:[月./\-]\d{1,2}日?)?)|制图|修编|审核|采掘工程平面图')
FACE_TEXT = re.compile(r'63(?:上)?0[3-7]|切眼|进风|回风|轨顺|运顺|构造分布图|断层分布图')
COORDINATE_TEXT = re.compile(r'坐标|控制点|格网|经纬|[xyXY]\s*[=:：]|(?:^|\s)\d{6,}(?:\.\d+)?(?:$|\s)')
HEADER_NAMES = ('TDCREATE', 'TDUCREATE', 'TDUPDATE', 'TDUUPDATE')


def native_read(path, scratch, archive_dxf):
    input_copy = scratch / 'native.dwg'
    output = scratch / 'native.dxf'
    portable = output.as_posix()
    shutil.copyfile(path, input_copy)
    script = scratch / 'extract.scr'
    lisp = ('(progn ' + ' '.join(
        f'(princ (strcat "\\nNATIVE_{key}=" (rtos (getvar "{key}") 2 10)))'
        for key in HEADER_NAMES
    ) + ' (princ))')
    script.write_text(f'{lisp}\n(setvar "FILEDIA" 0)\n_.DXFOUT\n"{portable}"\n\n_.QUIT\n_N\n',
                      encoding='ascii')
    transient = scratch / 'temp'
    transient.mkdir()
    profile = scratch / 'profile'
    profile.mkdir()
    completed = subprocess.run(
        [str(AUTOCAD), '/i', str(input_copy), '/s', str(script), '/l', 'en-US',
         '/isolate', '6306audit', str(profile), '/readonly'],
        cwd=scratch, input=b'', stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env=dict(os.environ, TEMP=str(transient), TMP=str(transient)), timeout=95, check=False,
    )
    log = completed.stdout.decode('utf-16-le', errors='replace')
    dates = {key: float(value) for key, value in re.findall(r'^NATIVE_(\w+)=(\d+\.\d+)', log, re.M)}
    if not output.is_file() or len(dates) != len(HEADER_NAMES):
        raise ValueError(f'DWG inspection failed for {path}: {log[-5000:]}')
    if archive_dxf is not None:
        shutil.copyfile(output, archive_dxf)
    return dates, export_evidence(ezdxf.readfile(output)), log


def export_evidence(document):
    counts = Counter()
    text = []
    for layout in [*document.layouts, *[block for block in document.blocks if not block.name.startswith('*')]]:
        for entity in layout:
            layer = entity.dxf.get('layer', '0')
            counts[(layout.name, layer, entity.dxftype())] += 1
            if entity.dxftype() not in ('TEXT', 'MTEXT', 'ATTRIB', 'ATTDEF'):
                continue
            value = entity.plain_text() if entity.dxftype() == 'MTEXT' else entity.dxf.text
            if DATE_TEXT.search(value) or FACE_TEXT.search(value) or COORDINATE_TEXT.search(value):
                position = entity.dxf.insert
                text.append({'layout_or_block': layout.name, 'layer': layer, 'handle': entity.dxf.handle,
                             'x': position.x, 'y': position.y, 'value': value})
    return {'header_units': document.header.get('$INSUNITS'),
            'header_measurement': document.header.get('$MEASUREMENT'),
            'native_extmin': list(document.header.get('$EXTMIN')),
            'native_extmax': list(document.header.get('$EXTMAX')),
            'named_ucs': [entry.dxf.name for entry in document.ucs],
            'geodata_count': len(document.objects.query('GEODATA')),
            'document_version': document.dxfversion,
            'models_and_block_counts': [dict(layout_or_block=k[0], layer=k[1], type=k[2], count=v)
                                        for k, v in sorted(counts.items())],
            'relevant_text': text}


def julian_dates(dates):
    epoch = dt.datetime(1970, 1, 1)
    return {key: (epoch + dt.timedelta(days=value - 2440587.5)).isoformat(timespec='seconds')
            for key, value in dates.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels', nargs='+', help='Known candidate key or filename stem in route_figures')
    parser.add_argument('--keep-dxf', action='store_true')
    args = parser.parse_args()
    for label in args.labels:
        if label in CANDIDATES:
            (original,) = RAW.rglob(CANDIDATES[label])
        else:
            if not re.fullmatch(r'[A-Za-z0-9_-]+', label):
                raise ValueError(f'Unsafe candidate stem {label}')
            original = VERSION / 'route_figures' / f'{label}.dwg'
        archive_dxf = VERSION / f'cad_native_{label}.dxf' if args.keep_dxf else None
        with tempfile.TemporaryDirectory(dir=VERSION, prefix='.cad_work_') as temporary:
            dates, evidence, log = native_read(original, Path(temporary), archive_dxf)
        record = {'file': str(original), 'sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
                  'filesystem_mtime_local': dt.datetime.fromtimestamp(original.stat().st_mtime).isoformat(),
                  'native_header_dates': julian_dates(dates), 'native_header_raw': dates, **evidence}
        (VERSION / f'cad_native_{label}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n',
                                                         encoding='utf-8')
        (VERSION / f'cad_native_{label}.log').write_text(log, encoding='utf-8')
        print(label, record['native_header_dates'], len(record['relevant_text']), flush=True)


if __name__ == '__main__':
    main()
