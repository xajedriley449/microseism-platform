"""Local CSV header/coverage audit only; never invent or merge event features by row."""
import argparse
from pathlib import Path
import re
import numpy as np
import pandas as pd
from .core import ROOT, fresh, write_json, sha


def parse_distance(text):
    # Only explicit directional phrases. Bare numbers and panel IDs are ambiguous.
    matches = re.findall(r'(面前|面后)\s*([+-]?\d+(?:\.\d+)?)\s*(?:米|m)?', str(text))
    values = [(1 if d == '面前' else -1)*abs(float(v)) for d, v in matches]
    if not values or len(set(values)) != 1:
        return np.nan
    return values[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/6306_all.csv')
    p.add_argument('--output', type=Path, default=ROOT/'output_6306_fusion/raw_audit')
    p.add_argument('--encoding', help='Explicit override if automatic strict decoding fails')
    args = p.parse_args()
    errors, df, encoding = [], None, None
    for enc in ([args.encoding] if args.encoding else ['utf-8-sig', 'gb18030']):
        try:
            df = pd.read_csv(args.input, encoding=enc)
            encoding = enc
            break
        except UnicodeDecodeError as exc:
            errors.append(str(exc))
    if df is None:
        raise ValueError(errors)
    out = fresh(args.output)
    columns = [{'column': str(k), 'nonempty': int(df[k].notna().sum())} for k in df.columns]
    pd.DataFrame(columns).to_csv(out/'columns.csv', index=False, encoding='utf-8-sig')
    text_columns = [k for k in df.columns if any(word in str(k) for word in ['位置', '巷道'])]
    summary = dict(source=str(args.input), source_sha256=sha(args.input), rows=len(df), encoding=encoding,
                   candidate_text_columns=text_columns, parsed_distances=0,
                   warning='Candidates are NOT model inputs; verify event_id via source_event_map and text meaning first')
    if text_columns:
        text = df[text_columns].fillna('').astype(str).agg(' '.join, axis=1)
        distances = text.map(parse_distance)
        result = pd.DataFrame({'data_row_0based': np.arange(len(df)), 'source_text': text, 'candidate_dist_to_face_m': distances})
        result.to_csv(out/'face_distance_candidates.csv', index=False, encoding='utf-8-sig')
        summary.update(parsed_distances=int(distances.notna().sum()),
                       ahead=int((distances > 0).sum()), behind=int((distances < 0).sum()), at_face=int((distances == 0).sum()))
    write_json(out/'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
