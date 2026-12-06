"""Check archived aggregate anchors without requiring the mine's research data."""
from csv import DictReader
from hashlib import sha256
import json
from math import isclose
from pathlib import Path


root = Path(__file__).resolve().parent
follow = 'dongtan_followthrough_20261207'
prior = 'dongtan_reinforcement_20261207'


def read(name):
    with (root / name).open(encoding='utf-8-sig', newline='') as source:
        return list(DictReader(source))


def row(rows, **key):
    match, = [record for record in rows if all(record[name] == value for name, value in key.items())]
    return match


def near(record, key, expected, tolerance=0.00005):
    assert isclose(float(record[key]), expected, abs_tol=tolerance, rel_tol=0), (key, record[key], expected)


manifest = json.loads((root / 'MANIFEST.json').read_text('utf-8'))
for item in manifest:
    path = root / item['path']
    content = path.read_bytes()
    assert sha256(content).hexdigest() == item['sha256'], item['path']

ranks = read(f'{prior}/budget/summary.csv')
for model, hits1, hits5 in (('recent_59', 102, 124), ('paper_triview', 99, 129)):
    arm = row(ranks, split='evaluation', band='C+D', model=model)
    assert (arm['n'], arm['hits_at_1'], arm['hits_at_5']) == ('139', str(hits1), str(hits5))

inverse = row(read(f'{follow}/coverage_inverse/inverse_coverage.csv'), split='evaluation', coverage_pct='90')
assert inverse['events_required'] == '126'
near(inverse, 'paper_triview_volume_pct', 3.954, 0.0005)
near(inverse, 'recent_59_volume_pct', 5.449, 0.0005)
assert float(inverse['month_delta_lwr_pp']) < 0 < float(inverse['month_delta_upr_pp'])

contrast = {'candidate': 'sections', 'reference': 'baseline_z_matched'}
for period, split, count, delta in (
    ('historical', 'evaluation', '139', -0.0838), ('historical', 'extension', '10', -0.1054),
    ('later', 'later', '60', -0.1096),
):
    result = row(read(f'{follow}/dependence/{period}_paired.csv'), split=split, group='C+D', **contrast)
    assert result['n'] == count
    near(result, 'delta_cond_z_nll', delta)
    assert float(result['block14_upper']) < 0 if split != 'extension' else float(result['block14_upper']) > 0

joint = row(read(f'{follow}/coordinate_uncertainty/joint/early/summary.csv'),
            split='evaluation', threshold='C+D', scenario='Z25', **contrast)
near(joint, 'delta', -0.0547)
assert float(joint['month_upper']) < 0 and float(joint['block14_upper']) < 0
print(f'Verified {len(manifest)} archived files and thesis aggregate anchors.')
