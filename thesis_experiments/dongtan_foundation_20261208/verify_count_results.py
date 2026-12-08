"""Verify the newest thesis count results using the packaged aggregate tables."""

from csv import DictReader
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def row(path, **criteria):
    with (ROOT / path).open(encoding='utf-8-sig', newline='') as stream:
        record, = [entry for entry in DictReader(stream)
                   if all(entry[key] == value for key, value in criteria.items())]
    return record


def near(record, key, expected):
    assert isclose(float(record[key]), expected, rel_tol=0, abs_tol=0.000005), (record, key, expected)


def main():
    for split, days, events, base, improved, qwen, tabicl_delta in (
            ('evaluation', '383', '139', 0.70178, 0.67108, 0.68596, -0.01065),
            ('extension', '93', '10', 0.41754, 0.32810, 0.37390, 0.03566)):
        for model, expected in (('recent_rate', base), ('chronos-3_multienergy', improved)):
            result = row('temporal/已核验结果/count_summary.csv', split=split, model=model, arm='locked_mix')
            assert (result['days'], result['events']) == (days, events)
            near(result, 'count_nll', expected)
        assert float(result['hi14']) < 0
        qwen_row = row('text/results/count_control_comparison_strict.csv', split=split,
                       model='frozen_blend', metric='poisson_nll')
        near(qwen_row, 'score', qwen)
        tree = row('tabular/控制核验/paired_tabicl_vs_small_tree.csv', split=split)
        near(tree, 'delta_nll', tabicl_delta)
        for budget in ('1', '5'):
            region = row('temporal/已核验结果/regional_summary.csv', split=split, budget=budget,
                         model='chronos-3_multienergy', arm='locked_mix', calibration='gamma_operations')
            assert float(region['lo14']) < 0 < float(region['hi14'])
    text = row('temporal/文本复核结果/matched_text_delta.csv', split='evaluation', arm='locked_mix')
    assert float(text['lo14']) < 0 < float(text['hi14'])
    sources = ('d_direct_recent_rate', 'recent_rate', 'chronos-3_multienergy', 'chronos-3_multienergy_operations')
    for split, days, events, scores in (
            ('evaluation', '383', '10', (0.12339, 0.11612, 0.11461, 0.11392)),
            ('extension', '93', '1', (0.06810, 0.06377, 0.05401, 0.05223))):
        for source, nll in zip(sources, scores, strict=True):
            result = row('temporal/d_mark_summary.csv', split=split, count_source=source)
            assert (result['days'], result['d_events']) == (days, events)
            near(result, 'mean_d_poisson_nll', nll)
    intervals = json.loads((ROOT / 'temporal/d_mark_intervals.json').read_text(encoding='utf-8'))
    near(intervals, 'frozen_d_mark', 0.0752895753)
    assert intervals['block_days'] == 14
    assert intervals['d_mark_fit_last_day'] == '2021-12-30'
    lo, hi = intervals['paired_results']['evaluation']['ci95']
    near({'lo': lo, 'hi': hi}, 'lo', -0.01165)
    near({'lo': lo, 'hi': hi}, 'hi', 0.00711)
    print('Verified Chronos, TabICL, Qwen, fixed-region and D-grade count result anchors.')


if __name__ == '__main__':
    main()
