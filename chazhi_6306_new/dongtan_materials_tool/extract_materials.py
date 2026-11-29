#!/usr/bin/env python3
"""Read-only source inventory and traceable text extraction. Python 3.9+.

No training, network calls, installs, source edits, or recursive archive extraction.
Text extraction is NOT a scientific interpretation or visual verification.
"""
import argparse
import collections
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
import posixpath
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
import zipfile

VERSION = '1.0.0'
NS = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'a':'http://schemas.openxmlformats.org/drawingml/2006/main',
      's':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
      'pr':'http://schemas.openxmlformats.org/package/2006/relationships'}
KEYWORDS = ['6306','63上06','六采区','断层','顶板','底板','厚度','埋深','倾角',
            '微震','矿震','能量','定位','测站','停机','校验','爆破','推进','高能',
            '冲击地压','震级','坐标','监测','缺失']
CAD = {'.dwg','.dxf','.bak','.dwl','.dwl2','.lfm'}
IMAGES = {'.png','.jpg','.jpeg','.tif','.tiff','.bmp','.emf','.wmf'}
TEXT = {'.txt','.csv','.tsv','.log','.xml','.json','.md'}

def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def priority(path):
    # Filename triage only. It does not establish applicability of file contents.
    if re.search(r'6306|63上0?6',path): return 1
    if any(x in path for x in ['六采区','6、7采区','6D2','微震','测站','矿井生产地质','3上煤']): return 2
    return 3

def is_link(p):
    return p.is_symlink() or bool(getattr(p.lstat(),'st_file_attributes',0)&0x400)

def walk_files(root, errors):
    def error(e): errors.append({'path':str(e.filename),'error':str(e)})
    for base,dirs,names in os.walk(root,followlinks=False,onerror=error):
        kept=[]
        for name in sorted(dirs):
            p=Path(base)/name
            try:
                if is_link(p): errors.append({'path':str(p),'error':'skipped_link_or_junction'})
                else: kept.append(name)
            except OSError as e: error(e)
        dirs[:]=kept
        for name in sorted(names):
            p=Path(base)/name
            try:
                if is_link(p): errors.append({'path':str(p),'error':'skipped_link'})
                else: yield p
            except OSError as e: error(e)

def add(segments, locator, text):
    text=str(text or '').replace('\x00','').strip()
    if text: segments.append({'locator':locator,'text':text})

def result(segments=None, warnings=None, status='text_extracted', **kwargs):
    return dict(status=status,segments=segments or [],warnings=warnings or [],**kwargs)

def xml(z,name):
    info=z.getinfo(name)
    if info.file_size>100*1024*1024: raise ValueError('XML member exceeds 100 MiB: '+name)
    return ET.fromstring(z.read(name))

def wtext(node):
    out=[]
    for e in node.iter():
        tag=e.tag.split('}')[-1]
        if tag=='p' and e is not node and out: out.append('\n')
        elif tag=='t': out.append(e.text or '')
        elif tag=='tab': out.append('\t')
        elif tag in ('br','cr'): out.append('\n')
    return ''.join(out)

def docx_extract(path):
    seg=[]; warnings=['段落及表格定位不是排版页码；图片、公式、修订、文本框和版面仍需原件核验。']
    with zipfile.ZipFile(path) as z:
        root=xml(z,'word/document.xml'); body=root.find('w:body',NS)
        if body is None: raise ValueError('No Word body')
        counts=collections.Counter()
        for child in body:
            tag=child.tag.split('}')[-1]; counts[tag]+=1
            if tag=='p': add(seg,f'body/paragraph{counts[tag]:05}',wtext(child))
            elif tag=='tbl':
                for ri,row in enumerate(child.findall('w:tr',NS),1):
                    cells=[wtext(c) for c in row.findall('w:tc',NS)]
                    add(seg,f'body/table{counts[tag]:04}/row{ri:04}', ' | '.join(cells))
            else: add(seg,f'body/{tag}{counts[tag]:04}',wtext(child))
        for n in sorted(z.namelist()):
            if re.match(r'word/(header\d+|footer\d+|footnotes|endnotes|comments)\.xml$',n):
                for i,p in enumerate(xml(z,n).findall('.//w:p',NS),1): add(seg,f'{n}/paragraph{i}',wtext(p))
        media=[n for n in z.namelist() if n.startswith('word/media/')]
        changes=len(root.findall('.//w:ins',NS))+len(root.findall('.//w:del',NS))
        if changes: warnings.append(f'存在{changes}处修订标记，提取文本不能代替确认最终版。')
        return result(seg,warnings,embedded_media=media)

def relationships(z, member):
    return {e.attrib['Id']: e.attrib for e in xml(z,member)}

def member_target(base,target):
    return posixpath.normpath(posixpath.join(base,target)) if not target.startswith('/') else target.lstrip('/')

def pptx_extract(path):
    seg=[]
    with zipfile.ZipFile(path) as z:
        prs=xml(z,'ppt/presentation.xml'); rel=relationships(z,'ppt/_rels/presentation.xml.rels')
        ids=prs.findall('.//{http://schemas.openxmlformats.org/presentationml/2006/main}sldId')
        for order,el in enumerate(ids,1):
            m=rel[el.attrib['{'+NS['r']+'}id']]
            if m.get('TargetMode')=='External': continue
            name=member_target('ppt',m['Target']); tree=xml(z,name)
            for pi,p in enumerate(tree.findall('.//a:p',NS),1):
                add(seg,f'slide{order:04}/paragraph{pi:04}', ''.join(e.text or '' for e in p.findall('.//a:t',NS)))
            rp=posixpath.join(posixpath.dirname(name),'_rels',posixpath.basename(name)+'.rels')
            if rp in z.namelist():
                for item in relationships(z,rp).values():
                    if item['Type'].endswith('/notesSlide') and item.get('TargetMode')!='External':
                        nn=member_target(posixpath.dirname(name),item['Target'])
                        for pi,p in enumerate(xml(z,nn).findall('.//a:p',NS),1):
                            add(seg,f'slide{order:04}/notes{pi:04}', ''.join(e.text or '' for e in p.findall('.//a:t',NS)))
        return result(seg,['已提取幻灯片与备注文字；图像、图表、空间排布仍需查看原幻灯片。'],
                      embedded_media=[n for n in z.namelist() if n.startswith('ppt/media/')],slides=len(ids))

def xlsx_extract(path,max_rows):
    seg=[]; sheets=[]; partial=False
    with zipfile.ZipFile(path) as z:
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            for si in xml(z,'xl/sharedStrings.xml').findall('s:si',NS):
                strings.append(''.join(e.text or '' for e in si.findall('.//s:t',NS)))
        wb=xml(z,'xl/workbook.xml'); rel=relationships(z,'xl/_rels/workbook.xml.rels')
        for sh in wb.findall('s:sheets/s:sheet',NS):
            name=sh.attrib['name']; r=rel[sh.attrib['{'+NS['r']+'}id']]
            if r.get('TargetMode')=='External': continue
            sn=member_target('xl',r['Target']); sheet=xml(z,sn)
            rows=sheet.findall('s:sheetData/s:row',NS); truncated=len(rows)>max_rows; partial|=truncated
            sheets.append(dict(name=name,state=sh.get('state','visible'),stored_rows=len(rows),extracted_rows=min(len(rows),max_rows),truncated=truncated))
            add(seg,f'sheet:{name}/metadata',json.dumps(sheets[-1],ensure_ascii=False))
            for row in rows[:max_rows]:
                cells=[]
                for c in row.findall('s:c',NS):
                    typ=c.get('t','n'); raw=c.findtext('s:v','',NS); formula=c.findtext('s:f',None,NS)
                    if typ=='s': val=strings[int(raw)] if raw else ''
                    elif typ=='inlineStr': val=''.join(e.text or '' for e in c.findall('.//s:t',NS))
                    else: val=raw
                    if formula is not None: val=f'FORMULA={formula}; CACHED={val}'
                    if val: cells.append(f"{c.get('r','?')}[type={typ},style={c.get('s','0')}]={val}")
                add(seg,f'sheet:{name}/row:{row.get("r","?")}', ' | '.join(cells))
            merges=[e.get('ref') for e in sheet.findall('s:mergeCells/s:mergeCell',NS)]
            if merges: add(seg,f'sheet:{name}/merged_cells',', '.join(merges))
        return result(seg,['数值以OOXML保存值输出；日期序列号与样式编号尚未解释。公式未重新计算；图表/格式需原件核验。'],
                      status='partial_text' if partial else 'text_extracted',sheets=sheets)

def pdf_extract(path):
    seg=[]; blank=[]
    if importlib.util.find_spec('pypdf'):
        from pypdf import PdfReader
        reader=PdfReader(str(path))
        if reader.is_encrypted and not reader.decrypt(''): return result(status='encrypted')
        for i,page in enumerate(reader.pages,1):
            text=page.extract_text() or ''
            if len(text.strip())<30: blank.append(i)
            add(seg,f'pdf/page{i:04}',text)
        pages=len(reader.pages)
    elif importlib.util.find_spec('fitz'):
        import fitz
        with fitz.open(path) as doc:
            if doc.needs_pass: return result(status='encrypted')
            pages=len(doc)
            for i,page in enumerate(doc,1):
                text=page.get_text()
                if len(text.strip())<30: blank.append(i)
                add(seg,f'pdf/page{i:04}',text)
    elif shutil.which('pdftotext'):
        cmd=subprocess.run(['pdftotext','-layout','-enc','UTF-8',str(path),'-'],capture_output=True,timeout=90)
        if cmd.returncode: raise ValueError(cmd.stderr.decode('utf-8','replace'))
        pieces=cmd.stdout.decode('utf-8','replace').split('\f')
        if pieces and not pieces[-1].strip(): pieces.pop()
        pages=len(pieces)
        for i,text in enumerate(pieces,1):
            if len(text.strip())<30: blank.append(i)
            add(seg,f'pdf/page{i:04}',text)
    else:
        return result(status='needs_pdf_reader',warnings=['未找到pypdf、PyMuPDF或pdftotext。没有自动安装依赖。'])
    return result(seg,['仅提取文字层；扫描页、图表、上下标与数字需视觉复核。'],
                  status='needs_ocr_or_visual_review' if blank else 'text_extracted',pages=pages,low_text_pages=blank)

def text_extract(path,max_rows):
    raw=path.read_bytes()
    if b'\0' in raw[:10000] and not raw.startswith((b'\xff\xfe',b'\xfe\xff')):
        return result(status='binary_unparsed')
    text=None; enc=None
    for encoding in ('utf-8-sig','utf-16' if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else 'gb18030'):
        try: text=raw.decode(encoding); enc=encoding; break
        except UnicodeError: pass
    if text is None: return result(status='unknown_encoding')
    lines=text.splitlines(); seg=[]
    for i,line in enumerate(lines[:max_rows],1): add(seg,f'text/line{i:06}',line)
    return result(seg,status='partial_text' if len(lines)>max_rows else 'text_extracted',
                  encoding=enc,total_lines=len(lines),extracted_lines=min(len(lines),max_rows))

def office_extract(path,outdir,max_rows,timeout):
    if os.name!='nt': return result(status='needs_windows_office',warnings=['旧DOC需要Windows Word；旧XLS可用xlrd。'])
    ps=shutil.which('powershell.exe') or shutil.which('pwsh')
    if not ps: return result(status='needs_windows_powershell')
    outdir.mkdir(parents=True,exist_ok=True)
    response=outdir/'office_result.json'; job=outdir/'office_job.json'
    dump(job,dict(source=str(path),output=str(response),max_rows=max_rows))
    try:
        proc=subprocess.run([ps,'-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass','-File',
                             str(Path(__file__).with_name('office_extract.ps1')),'-JobPath',str(job)],
                            stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    except subprocess.TimeoutExpired:
        return result(status='office_timeout',warnings=['Office转换超时；不会终止用户已有Office进程。此文件待单独处理。'])
    if response.exists(): return json.loads(response.read_text(encoding='utf-8-sig'))
    return result(status='office_failed',warnings=[proc.stderr.decode('utf-8','replace')[:2000]])

def xls_extract(path,outdir,args,max_rows):
    with path.open('rb') as f: magic=f.read(8)
    if magic.startswith(b'PK'):
        return xlsx_extract(path,max_rows)
    if magic!=bytes.fromhex('D0CF11E0A1B11AE1'):
        return text_extract(path,max_rows)
    if importlib.util.find_spec('xlrd'):
        import xlrd
        book=xlrd.open_workbook(str(path),on_demand=True); seg=[]; partial=False; sheets=[]
        try:
            for sheet in book.sheets():
                partial|=sheet.nrows>max_rows
                sheets.append(dict(name=sheet.name,rows=sheet.nrows,columns=sheet.ncols))
                for ri in range(min(sheet.nrows,max_rows)):
                    cells=[]
                    for ci,c in enumerate(sheet.row(ri),1):
                        if c.ctype in (0,6): continue
                        value=c.value
                        if c.ctype==xlrd.XL_CELL_DATE:
                            try: value=xlrd.xldate.xldate_as_datetime(value,book.datemode).isoformat()
                            except ValueError: pass
                        cells.append(f'C{ci}={value}')
                    add(seg,f'sheet:{sheet.name}/row:{ri+1}', ' | '.join(cells))
        finally: book.release_resources()
        return result(seg,['旧XLS读取保存值，公式未重新计算；图表需原件核验。'],
                      status='partial_text' if partial else 'text_extracted',sheets=sheets)
    return result(status='needs_xlrd_or_office') if args.no_office else office_extract(path,outdir,max_rows,args.office_timeout)

def extract(path,outdir,args):
    ext=path.suffix.lower(); name=path.name
    waveform='波形' in str(path) or bool(re.match(r'\d{4}-\d\d-\d\d \d\d[.]',name))
    limit=args.waveform_rows if waveform else args.max_rows
    if name.startswith('~$'): return result(status='office_lock_file')
    if ext=='.docx': return docx_extract(path)
    if ext=='.pptx': return pptx_extract(path)
    if ext=='.xlsx': return xlsx_extract(path,limit)
    if ext=='.pdf': return pdf_extract(path)
    if ext=='.xls': return xls_extract(path,outdir,args,limit)
    if ext in ('.doc','.ppt'):
        return result(status='needs_windows_office') if args.no_office else office_extract(path,outdir,limit,args.office_timeout)
    if ext in TEXT: return text_extract(path,limit)
    if ext in CAD: return result(status='cad_inventory_only',warnings=['没有解析CAD几何、图层或坐标；DWG可后续按重点导出PDF/DXF。'])
    if ext in IMAGES: return result(status='image_inventory_only',warnings=['尚未OCR或视觉阅读。'])
    if ext=='.w': return result(status='waveform_inventory_only',warnings=['未解析波形；文件名日期不是已经核实的事件信息。'])
    if ext in ('.zip','.rar','.7z'):
        members=[]
        if ext=='.zip':
            with zipfile.ZipFile(path) as z: members=[dict(name=i.filename,size=i.file_size) for i in z.infolist()]
        elif ext=='.rar' and importlib.util.find_spec('rarfile'):
            import rarfile
            with rarfile.RarFile(path) as z: members=[dict(name=i.filename,size=i.file_size) for i in z.infolist()]
        return result(status='archive_inventory_only',members=members,
                      warnings=['压缩包仅登记，不递归解压；内容不能视为已阅读。'] )
    return result(status='unsupported_format')

def csv_write(path,rows,fields):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader()
        for row in rows:
            # Prevent spreadsheet formula interpretation of untrusted filenames.
            w.writerow({k:("'"+v if isinstance(v,str) and v.startswith(('=','+','-','@')) else v) for k,v in row.items() if k in fields})

def chunks_for(record,res,directory):
    directory.mkdir(parents=True,exist_ok=True)
    header=f"source_id: {record['id']}\nsource: {record['path']}\nsha256: {record['sha256']}\nstatus: {res['status']}\n"
    files=[]; current=header; part=1; hits=[]
    def flush(text,number):
        file=directory/f'part_{number:04}.txt'; file.write_text(text,encoding='utf-8');return file
    for seg in res['segments']:
        raw=seg['text']
        # Split long rows/pages without silently dropping their tail.
        for start in range(0,len(raw),6000):
            block=f"\n[{seg['locator']}; chars {start}:{min(start+6000,len(raw))}]\n{raw[start:start+6000]}\n"
            if len((current+block).encode('utf-8'))>48000 and current!=header:
                files.append(flush(current,part));part+=1;current=header
            current+=block
        found=[k for k in KEYWORDS if k in raw]
        if found:
            position=min(raw.find(k) for k in found)
            hits.append(dict(id=record['id'],path=record['path'],locator=seg['locator'],
                             keywords=';'.join(found),excerpt=raw[max(0,position-100):position+400]))
    if current!=header: files.append(flush(current,part))
    return files,hits

def run(args):
    root=Path(args.root).resolve()
    if not root.is_dir(): raise ValueError('Source directory does not exist: '+str(root))
    base=Path(args.out).resolve()
    if base==root or root in base.parents: raise ValueError('Output must be outside source directory')
    session=base/dt.datetime.now().strftime('session_%Y%m%d_%H%M%S_%f')
    session.mkdir(parents=True,exist_ok=False)
    errors=[]; inventory=[]; hashes={}; texts=[]; keyword_hits=[]
    paths=sorted(walk_files(root,errors),key=lambda p:(priority(str(p.relative_to(root))),str(p)))
    for i,path in enumerate(paths,1):
        rel=path.relative_to(root).as_posix(); record=dict(id=hashlib.sha256(rel.encode()).hexdigest()[:16],path=rel,
              extension=path.suffix.lower(),priority=priority(rel),status='pending',text_chunks='',duplicate_of='')
        try:
            before=path.stat(); record.update(size_bytes=before.st_size,mtime_ns=before.st_mtime_ns,sha256=sha(path))
            print(f'[{i}/{len(paths)}] {rel}',flush=True)
            if record['sha256'] in hashes:
                canonical=hashes[record['sha256']];record.update(status='exact_duplicate',duplicate_of=canonical['id'],text_chunks=canonical['text_chunks'])
            else:
                docdir=session/'documents'/record['id']
                res=extract(path,docdir,args)
                after=path.stat()
                if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:
                    res['warnings'].append('源文件处理期间变化；内容需重新提取。');res['status']='source_changed'
                chunk_files,hits=chunks_for(record,res,docdir)
                record.update(status=res['status'],text_chunks=';'.join(p.relative_to(session).as_posix() for p in chunk_files))
                texts.extend(chunk_files);keyword_hits.extend(hits)
                meta={k:v for k,v in res.items() if k!='segments'}
                dump(docdir/'metadata.json',dict(source=record,segment_count=len(res['segments']),**meta))
                # Segment JSON files are small enough for the connector too.
                for n in range(0,len(res['segments']),50):
                    batch=res['segments'][n:n+50]
                    # Text chunks are canonical for long segments; metadata does not duplicate huge pages.
                    dump(docdir/f'locators_{n//50:04}.json',[{'locator':s['locator'],'chars':len(s['text'])} for s in batch])
                hashes[record['sha256']]=record
        except Exception as e:
            record.update(status='failed',error=f'{type(e).__name__}: {e}')
            errors.append(dict(path=rel,error=record['error']))
        inventory.append(record)
        # Durable bounded progress; interrupted runs still show what completed.
        with (session/'progress.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(record,ensure_ascii=False)+'\n')
    fields=['id','path','extension','size_bytes','mtime_ns','sha256','priority','status','duplicate_of','text_chunks','error']
    csv_write(session/'inventory.csv',inventory,fields)
    # Split index because connector limits whole-file size even when reading a line range.
    for start in range(0,len(inventory),50):
        dump(session/'index'/f'files_{start//50:04}.json',inventory[start:start+50])
    for start in range(0,len(keyword_hits),100):
        csv_write(session/'index'/f'keyword_hits_{start//100:04}.csv',keyword_hits[start:start+100],['id','path','locator','keywords','excerpt'])
    counts=dict(collections.Counter(r['status'] for r in inventory))
    report=dict(version=VERSION,source_root=str(root),output=str(session),file_count=len(inventory),
                total_bytes=sum(r.get('size_bytes',0) for r in inventory),status_counts=counts,
                extension_counts=dict(collections.Counter(r['extension'] for r in inventory)),
                unique_sha256=len({r['sha256'] for r in inventory if 'sha256' in r}),keyword_hit_count=len(keyword_hits),errors=errors,
                coverage='Automated text extraction only. No scientific interpretation, CAD parsing, waveform analysis, OCR, or visual verification.',
                parameters=vars(args))
    dump(session/'SUMMARY.json',report)
    (session/'START_HERE.txt').write_text(
        '东滩资料提取结果\n\n先读 SUMMARY.json，再按 index/files_*.json 中 priority=1/2 查阅 documents/<id>/part_*.txt。\n'
        '每个片段保留来源ID、路径、SHA256及段落/表格/工作表/幻灯片/PDF页定位。\n'
        'text_extracted只表示机器提取到文字，不表示事实已核实或整份资料已读懂。\n'
        'exact_duplicate指内容哈希相同，duplicate_of指向实际提取件；没有删除原件。\n'
        'CAD/波形/图片/压缩包仅登记。needs_*、failed、partial_text必须列入覆盖缺口。\n'
        'Excel日期序列号和公式缓存、扫描PDF、图表、旧Word表格需重点核验。\n'
        '本程序没有训练模型，也没有更改原始目录。\n',encoding='utf-8')
    bundle=session/'materials_text_index.zip'
    with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as z:
        for p in session.rglob('*'):
            if p.is_file() and p!=bundle and p.name not in ('office_job.json','office_result.json'):
                z.write(p,p.relative_to(session).as_posix())
    dump(base/'LATEST.json',dict(session=str(session),summary=str(session/'SUMMARY.json'),bundle=str(bundle)))
    print('\nDONE: '+str(session),flush=True)
    print('STATUS: '+json.dumps(counts,ensure_ascii=False),flush=True)
    return session

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',default='data/4.23东滩')
    parser.add_argument('--out',default='output_6306_materials_v1')
    parser.add_argument('--max-rows',type=int,default=100000)
    parser.add_argument('--waveform-rows',type=int,default=100)
    parser.add_argument('--office-timeout',type=int,default=120)
    parser.add_argument('--no-office',action='store_true')
    args=parser.parse_args()
    if min(args.max_rows,args.waveform_rows,args.office_timeout)<1: parser.error('limits must be positive')
    run(args)

if __name__=='__main__': main()
