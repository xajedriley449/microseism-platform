"""Optional re-extraction of exact source cells. Does not edit the Excel workbook."""
import argparse
import csv
from pathlib import Path
import openpyxl
from core import dump, sha


def extract(source, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('Use a new extraction directory')
    output.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.load_workbook(source, read_only=True, data_only=True)
    sheet = wb['63上06']
    rows = []
    for index, row in enumerate(sheet.iter_rows(values_only=True), 1):
        if index < 5 or row[1] is None or '06' not in str(row[1]):
            continue
        def numeric(v):
            return format(float(v), '.12g') if isinstance(v, (int, float)) else ('' if v is None else str(v))
        rows.append(dict(source_row=index, date_raw=str(row[0]), workface=str(row[1]).replace('\n',''),
                         advance_m=numeric(row[3]), cumulative_m=numeric(row[4]),
                         remaining_m=numeric(row[5]), production_opinion=str(row[25] or '').strip()))
    wb.close()
    dest = output/'reports_raw.csv'
    with dest.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    dump(output/'source.json', dict(filename=Path(source).name, source_sha256=sha(source),
         library_file_id='libfile_1f531e4604608191b5bdff032f0aa7f9', sheet='63上06',
         columns={'A':'date_raw','B':'workface','D':'advance_m','E':'cumulative_m','F':'remaining_m','Z':'production_opinion'},
         records=len(rows), reports_sha256=sha(dest),
         excluded_fields='No energy, event count, warning grade or response outcome is exported'))
    print(f'Extracted {len(rows)} rows: {dest}')


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();extract(a.source,a.output)
