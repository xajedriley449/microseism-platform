import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

import extract_materials as m

W=m.NS['w']; S=m.NS['s']; R=m.NS['r']; A=m.NS['a']; PR=m.NS['pr']

def archive(path, files):
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name,value in files.items(): z.writestr(name,value)

class ExtractionTests(unittest.TestCase):
    def test_word_body_table_and_source_order(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'6306.docx'
            archive(p,{'word/document.xml':f'<w:document xmlns:w="{W}"><w:body><w:p><w:r><w:t>前言</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>断层</w:t></w:r></w:p><w:p><w:r><w:t>单位m</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>25</w:t></w:r></w:p></w:tc></w:tr></w:tbl><w:p><w:r><w:t>结束</w:t></w:r></w:p></w:body></w:document>'})
            result=m.docx_extract(p)
            self.assertEqual([x['text'] for x in result['segments']],['前言','断层\n单位m | 25','结束'])
            self.assertIn('table0001/row0001',result['segments'][1]['locator'])

    def test_spreadsheet_formula_cache_hidden_and_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'a.xlsx'
            archive(p,{
                'xl/workbook.xml':f'<workbook xmlns="{S}" xmlns:r="{R}"><sheets><sheet name="日报" state="hidden" r:id="r1"/></sheets></workbook>',
                'xl/_rels/workbook.xml.rels':f'<Relationships xmlns="{PR}"><Relationship Id="r1" Target="worksheets/sheet1.xml" Type="worksheet"/></Relationships>',
                'xl/worksheets/sheet1.xml':f'<worksheet xmlns="{S}"><sheetData><row r="3"><c r="A3" t="inlineStr"><is><t>6306</t></is></c><c r="B3"><f>1+2</f><v>3</v></c></row><row r="4"><c r="B4"><v>4</v></c></row></sheetData></worksheet>'})
            r=m.xlsx_extract(p,1)
            self.assertEqual(r['status'],'partial_text')
            self.assertEqual(r['sheets'][0]['state'],'hidden')
            self.assertIn('FORMULA=1+2; CACHED=3',r['segments'][1]['text'])
            self.assertIn('row:3',r['segments'][1]['locator'])

    def test_presentation_uses_relationship_order(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/'deck.pptx'; P='http://schemas.openxmlformats.org/presentationml/2006/main'
            archive(p,{
                'ppt/presentation.xml':f'<p:presentation xmlns:p="{P}" xmlns:r="{R}"><p:sldIdLst><p:sldId r:id="r2"/><p:sldId r:id="r1"/></p:sldIdLst></p:presentation>',
                'ppt/_rels/presentation.xml.rels':f'<Relationships xmlns="{PR}"><Relationship Id="r1" Target="slides/slide1.xml"/><Relationship Id="r2" Target="slides/slide2.xml"/></Relationships>',
                'ppt/slides/slide1.xml':f'<a:p xmlns:a="{A}"><a:p><a:r><a:t>second</a:t></a:r></a:p></a:p>',
                'ppt/slides/slide2.xml':f'<a:p xmlns:a="{A}"><a:p><a:r><a:t>first</a:t></a:r></a:p></a:p>'})
            r=m.pptx_extract(p)
            self.assertEqual(r['segments'][0]['text'],'first')
            self.assertEqual(r['segments'][0]['locator'],'slide0001/paragraph0001')

    def test_chunked_long_source_retains_tail(self):
        with tempfile.TemporaryDirectory() as temp:
            record={'id':'abc','path':'大文件.docx','sha256':'123'}
            body='断层'*35000+'最后一句'
            chunks,hits=m.chunks_for(record,m.result([{'locator':'pdf/page0002','text':body}]),Path(temp))
            self.assertGreater(len(chunks),1)
            self.assertTrue(all(p.stat().st_size<=48000 for p in chunks))
            self.assertIn('最后一句',chunks[-1].read_text())
            self.assertEqual(hits[0]['locator'],'pdf/page0002')

    def test_full_run_dedup_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as temp:
            base=Path(temp);root=base/'sources';root.mkdir()
            a=root/'6306.txt';a.write_text('微震 能量单位J\n资料正文',encoding='utf-8')
            (root/'copy.txt').write_bytes(a.read_bytes())
            (root/'图.dwg').write_bytes(b'AC1032\0test')
            (root/'bad.docx').write_bytes(b'broken')
            before={p.name:m.sha(p) for p in root.iterdir()}
            args=argparse.Namespace(root=str(root),out=str(base/'out'),max_rows=100,waveform_rows=100,office_timeout=1,no_office=True)
            with contextlib.redirect_stdout(io.StringIO()): session=m.run(args)
            summary=json.loads((session/'SUMMARY.json').read_text())
            self.assertEqual(summary['file_count'],4)
            self.assertEqual(summary['status_counts']['exact_duplicate'],1)
            self.assertEqual(summary['status_counts']['failed'],1)
            self.assertEqual(summary['status_counts']['cad_inventory_only'],1)
            self.assertEqual(summary['unique_sha256'],3)
            self.assertEqual(before,{p.name:m.sha(p) for p in root.iterdir()})
            with zipfile.ZipFile(session/'materials_text_index.zip') as z:
                self.assertIn('SUMMARY.json',z.namelist())
                self.assertTrue(any(n.endswith('.txt') and n.startswith('documents/') for n in z.namelist()))

    def test_output_inside_source_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            args=argparse.Namespace(root=temp,out=str(Path(temp)/'out'),max_rows=10,waveform_rows=10,office_timeout=1,no_office=True)
            with self.assertRaises(ValueError): m.run(args)

if __name__=='__main__': unittest.main()
