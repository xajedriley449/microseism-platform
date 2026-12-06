"""Extract selected 6306 route drawings from preserved engineering documents."""

from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import json
import re
import struct
from xml.etree import ElementTree

from PIL import Image
import pythoncom


VERSION = Path(__file__).resolve().parent
WORKSPACE = VERSION.parents[1]
SOURCE = WORKSPACE / 'all_data' / '东滩' / '4.23东滩'
FIGURES = VERSION / 'route_figures'
BJT = timezone(timedelta(hours=8))
UTC_EPOCH = datetime(1601, 1, 1, tzinfo=timezone.utc)
NS_W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
NS_R = '{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
DWG_HEADER = re.compile(rb'^AC10[123][0-9]')
TERMS = re.compile(r'坐标|标定|校验|定向|切眼|贯通|联巷|巷中|避灾线路|避灾路线|巷道相接|工作面布置|图1-1|底图|停采|实际揭露|年.{0,5}月')

OOXML = {
    'restart': ('6306工作面复产前防冲', 'oleObject31.bin'),
    'fc007': ('2021-FC-007', 'oleObject23.bin'),
    'fc020': ('2021-FC-020', None),
    'fc034': ('2021-FC-034', 'oleObject21.bin'),
    'fc003': ('2021-FC-003', None),
    'fc012': ('2022-FC-012', 'oleObject56.bin'),
}

LEGACY = {
    'fc027': ('2022-FC-027', {'_1234567915', '_1234567916'}),
    'fc013': ('2022-FC-013', {'_1234567890'}),
    'maintenance': ('63上06工作面轨顺巷道维护', set()),
    'design': ('东滩煤矿63上06工作面冲击危险', None),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def pick(prefix):
    candidates = sorted(path for path in SOURCE.rglob('*.doc*') if path.name.startswith(prefix))
    hashes = {digest(path.read_bytes()) for path in candidates}
    if len(hashes) != 1:
        raise ValueError(f'{prefix}: expected one unique preserved version, found {len(hashes)}')
    return candidates


def export_native(data, name):
    if not DWG_HEADER.match(data):
        raise ValueError(f'Missing native DWG header in {name}')
    path = FIGURES / f'{name}.dwg'
    path.write_bytes(data)
    return {'artifact': str(path.relative_to(VERSION)), 'format': data[:6].decode('ascii'),
            'bytes': len(data), 'sha256': digest(data)}


def stream(storage, name):
    size = {item[0]: item[2] for item in storage.EnumElements()}[name]
    return storage.OpenStream(name, None, 0x10).Read(size)


def doc_summary(storage):
    data = stream(storage, '\x05SummaryInformation')
    if data[:2] != b'\xfe\xff':
        raise ValueError('Unsupported property-set byte order')
    section = struct.unpack_from('<I', data, 44)[0]
    count = struct.unpack_from('<I', data, section + 4)[0]
    names = {11: 'last_print_bjt', 12: 'created_bjt', 13: 'last_saved_bjt'}
    values = {}
    for n in range(count):
        prop, offset = struct.unpack_from('<II', data, section + 8 + n * 8)
        if prop in names and struct.unpack_from('<I', data, section + offset)[0] == 64:
            ticks = struct.unpack_from('<Q', data, section + offset + 4)[0]
            if ticks:
                values[names[prop]] = (UTC_EPOCH + timedelta(microseconds=ticks // 10)).astimezone(BJT).isoformat()
    return values


def doc_text(storage):
    document = stream(storage, 'WordDocument')
    flags = struct.unpack_from('<H', document, 10)[0]
    if flags & 0x0100:
        raise ValueError('Encrypted WordDocument stream')
    table = stream(storage, '1Table' if flags & 0x0200 else '0Table')
    start = 32
    for item_size in (2, 4):
        count = struct.unpack_from('<H', document, start)[0]
        start += 2 + count * item_size
    fc_clx, size_clx = struct.unpack_from('<II', document, start + 2 + 33 * 8)
    clx = table[fc_clx:fc_clx + size_clx]
    offset = 0
    while clx[offset] == 1:
        offset += 3 + struct.unpack_from('<H', clx, offset + 1)[0]
    if clx[offset] != 2:
        raise ValueError('Unexpected legacy Word piece table')
    length = struct.unpack_from('<I', clx, offset + 1)[0]
    plc = clx[offset + 5:offset + 5 + length]
    count, remainder = divmod(length - 4, 12)
    if remainder:
        raise ValueError('Invalid legacy Word piece-table length')
    cp = struct.unpack_from(f'<{count + 1}I', plc)
    pieces = []
    for index in range(count):
        flag_offset = struct.unpack_from('<I', plc, (count + 1) * 4 + index * 8 + 2)[0]
        width = cp[index + 1] - cp[index]
        address = flag_offset & 0x3FFFFFFF
        if flag_offset & 0x40000000:
            pos = address // 2
            pieces.append(document[pos:pos + width].decode('cp1252', errors='replace'))
        else:
            pieces.append(document[address:address + width * 2].decode('utf-16le', errors='replace'))
    result = ''.join(pieces)
    return re.split(r'[\r\n\x07\x0b\x0c]', result)


def inspect_legacy(key, source, chosen_objects):
    storage = pythoncom.StgOpenStorage(str(source), None, 0x20)
    result = {'file_times': doc_summary(storage), 'embedded_dwg': []}
    result['route_paragraphs'] = [(i, text) for i, text in enumerate(doc_text(storage), 1) if TERMS.search(text)]
    available_streams = {v[0] for v in storage.EnumElements()}
    if 'ObjectPool' not in available_streams or chosen_objects == set():
        return result
    objects = storage.OpenStorage('ObjectPool', None, 0x10)
    for name, *_ in objects.EnumElements():
        if chosen_objects is not None and name not in chosen_objects:
            continue
        obj = objects.OpenStorage(name, None, 0x10)
        if 'Contents' not in {v[0] for v in obj.EnumElements()}:
            continue
        data = stream(obj, 'Contents')
        if DWG_HEADER.match(data):
            exported = export_native(data, f'{key}_{name.lstrip("_")}')
            result['embedded_dwg'].append({'stream': f'ObjectPool/{name}/Contents', **exported})
    return result


def inspect_ooxml(key, source, chosen_member):
    with ZipFile(source) as archive:
        core = ElementTree.fromstring(archive.read('docProps/core.xml'))
        dates = {}
        for child in core:
            prop = child.tag.rsplit('}', 1)[-1]
            if prop in {'created', 'modified'} and child.text:
                dates[f'{prop}_bjt'] = datetime.fromisoformat(child.text.replace('Z', '+00:00')).astimezone(BJT).isoformat()
        relationships = ElementTree.fromstring(archive.read('word/_rels/document.xml.rels'))
        targets = {element.attrib['Id']: element.attrib['Target'] for element in relationships}
        body = ElementTree.fromstring(archive.read('word/document.xml'))
        paragraphs = []
        for number, para in enumerate(body.iter(NS_W + 'p'), 1):
            text = ''.join(node.text or '' for node in para.iter(NS_W + 't'))
            links = {targets[value] for node in para.iter() for attr, value in node.attrib.items()
                     if attr.startswith(NS_R) and value in targets}
            if TERMS.search(text) or links:
                paragraphs.append({'paragraph': number, 'text': text, 'figures': sorted(links)})
        output = {'file_times': dates, 'route_paragraphs': paragraphs, 'embedded_dwg': []}
        if chosen_member is not None:
            member = f'word/embeddings/{chosen_member}'
            blob = archive.read(member)
            with TemporaryDirectory(dir=FIGURES, prefix='tmp_extract_') as temp:
                probe = Path(temp) / chosen_member
                probe.write_bytes(blob)
                storage = pythoncom.StgOpenStorage(str(probe), None, 0x20)
                native = stream(storage, 'Contents')
                del storage
            output['embedded_dwg'].append({'member': member, 'member_sha256': digest(blob),
                                           'stream': 'Contents', **export_native(native, key)})
        if key == 'restart':
            member = 'word/media/image11.wmf'
            blob = archive.read(member)
            preview = FIGURES / 'restart_image11.wmf.png'
            with Image.open(BytesIO(blob)) as figure:
                dpi = round(72 * 2400 / max(figure.size))
                figure.load(dpi=dpi)
                figure.save(preview)
            output['rendered_route_figure'] = {'member': member, 'sha256': digest(blob),
                                                'artifact': str(preview.relative_to(VERSION))}
        return output


def main():
    FIGURES.mkdir(exist_ok=True)
    results = {}
    for groups, inspect in ((OOXML, inspect_ooxml), (LEGACY, inspect_legacy)):
        for key, (prefix, member) in groups.items():
            paths = pick(prefix)
            results[key] = {'source': str(paths[0].relative_to(WORKSPACE)),
                            'copies': [str(path.relative_to(WORKSPACE)) for path in paths[1:]],
                            'source_sha256': digest(paths[0].read_bytes()),
                            **inspect(key, paths[0], member)}
    report = VERSION / 'route_document_inventory.json'
    report.write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'{len(results)} unique engineering documents audited. {report}')


if __name__ == '__main__':
    main()
