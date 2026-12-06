"""Compare replayed score files and independently dispatch the locked sparse rule."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENV = ROOT / 'dongtan_environment_extension_20261205'
DEEP = ROOT / 'dongtan_deep_experiments_20261205'
OPT = ROOT / 'dongtan_validation_optimization_20261205'
VIEWS = ROOT / 'dongtan_mainline_review_20261205/views'


def csv_agrees(old, new):
    a, b = pd.read_csv(old), pd.read_csv(new)
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=3e-10, rtol=3e-10)
    errors = [abs(a[c]-b[c]).max() for c in a.select_dtypes('number').columns]
    error = float(np.nanmax(errors)) if errors else 0.0
    return {'rows':len(a), 'max_num_abs_difference':error}


def sparse_dispatch(later):
    policy_path = OPT / 'history/exact_grid_selection/locked.json'
    lock = json.loads(policy_path.read_text(encoding='utf-8'))
    assert (lock['rule'], lock['scale'], lock['cap']) == ('threshold', 1, 1.0)
    events = pd.read_csv(later, parse_dates=['day','asof_day'])
    assert events['asof_day'].eq(events['day']-pd.Timedelta(days=2)).all()
    scores = ['xyz_nll', 'hit1', 'hit5']
    events[scores] = events[scores].astype(float)
    layers = ['no_mining_plus_CD','no_mining_plus_multienergy']
    keys = ['event_id','day','energy_j','history_cd']
    common = events.loc[events['model'].isin(layers)].pivot(index=keys, columns='model', values=scores)
    assert len(common) == 60 and not common.isna().any().any()
    b, m = (common.xs(arm, level='model', axis=1) for arm in layers)
    choices = b.index.get_level_values('history_cd') <= lock['scale']
    switch = b.copy()
    switch.loc[choices] = m.loc[choices]
    result = switch.assign(
        high_only_nll=b['xyz_nll'], delta=switch['xyz_nll']-b['xyz_nll'], switched=choices).reset_index()
    archived = pd.read_csv(OPT/'history/external_policy_scores.csv', parse_dates=['day'])
    archived = archived.loc[archived['policy'].eq('exact_2022_threshold')].set_index(keys).sort_index()
    independent = result.set_index(keys).sort_index().loc[archived.index]
    np.testing.assert_allclose(independent['xyz_nll'],archived['xyz_nll'],atol=1e-11,rtol=0)
    np.testing.assert_array_equal(independent[['hit1','hit5']],archived[['hit1','hit5']])
    report = []
    for scope, sample in [('all',result),('2025',result.loc[result['day'].dt.year.eq(2025)]),
                          ('D_100_kJ',result.loc[result['energy_j'].ge(100_000)]),
                          ('switched_only',result.loc[result['switched']])]:
        report.append({'scope':scope,'events':len(sample),'event_days':sample['day'].nunique(),
                       'switched_events':int(sample['switched'].sum()),
                       'switched_days':sample.loc[sample['switched'],'day'].nunique(),
                       'nll_baseline':sample['high_only_nll'].mean(),'nll_switch':sample['xyz_nll'].mean(),
                       'delta':sample['delta'].mean(),'hit1':int(sample['hit1'].sum()),'hit5':int(sample['hit5'].sum())})
    pd.DataFrame(report).to_csv(HERE/'sparse_switch_independent_summary.csv',index=False)
    result.to_csv(HERE/'sparse_switch_independent_events.csv',index=False)
    return {row['scope']:row for row in report}


def inspect_archives():
    enc = pd.read_csv(ENV/'network/results/summary.csv').query('energy_group == "C+D"')
    focus = enc.loc[enc['model'].ne('KDE')]
    selected = focus.loc[focus.groupby('split')['xyz_density_nll'].idxmin(),['split','model','events','xyz_density_nll']]
    assert selected.set_index('split')['model'].to_dict() == {'evaluation':'convgru','extension':'ema','validation':'lag_attention'}
    select = pd.read_csv(ENV/'geology/dated_2023/placebos.csv')
    reference = select.loc[select['shift_x'].eq(0)&select['shift_y'].eq(0),'later_delta'].iloc[0]
    better = int(select['later_delta'].lt(reference).sum())
    assert better == 3 and len(select) == 13
    summaries = pd.read_csv(DEEP/'daily/production/summary.csv').query('energy_group == "C+D" and split == "evaluation"')
    names = summaries['model'].tolist()
    events = pd.read_csv(DEEP/'daily/production/event_scores.csv').query('split == "evaluation"')
    assert events.groupby('model')['event_id'].nunique().eq(139).all()
    measured = events.groupby('model')['nll'].mean().reindex(names)
    np.testing.assert_allclose(measured,summaries['density_nll'],atol=1e-11,rtol=0)
    return {'minimum_network_on_each_split':selected.to_dict('records'),'2023_fault_placebos_better_than_real':better,
            'production_nll_reconstructed_rows':len(events)}


if __name__ == '__main__':
    pairs = [
        ('later_target_catalogue',OPT/'independent/results',HERE/'later_raw_replay','event_scores.csv'),
        ('gnss_workbook',ENV/'gnss/results_convgru',HERE/'gnss_convgru_raw_replay','event_scores.csv'),
        ('dated_fault_geometry',ENV/'geology/dated_2023',HERE/'dated_faults_raw_replay','event_scores.csv'),
        ('dated_fault_placebos',ENV/'geology/dated_2023',HERE/'dated_faults_raw_replay','placebos.csv'),
        ('paired_coordinate_association',VIEWS/'association_sensitivity',HERE/'association_frozen_replay','event_scores.csv'),
        ('postdated_fault_geometry',ENV/'geology/results_v1',HERE/'postdated_faults_raw_replay','event_scores.csv'),
        ('postdated_fault_placebos',ENV/'geology/results_v1',HERE/'postdated_faults_raw_replay','placebos.csv'),
        ('dated_goaf_geometry',DEEP/'local_geology/goaf_results',HERE/'dated_goaf_replay','event_scores.csv'),
        ('soft_roof_geometry',DEEP/'local_geology/soft_roof_results',HERE/'soft_roof_replay','event_scores.csv'),
    ]
    audit = {'independent_replays':{label:csv_agrees(old/file,new/file) for label,old,new,file in pairs}}
    audit.update(inspect_archives())
    audit['sparse_switch'] = sparse_dispatch(HERE/'later_raw_replay/event_scores.csv')
    (HERE/'replay_agreement.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(audit, ensure_ascii=False, indent=2))
