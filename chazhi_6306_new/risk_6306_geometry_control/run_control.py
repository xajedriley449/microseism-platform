"""Parameter-matched fixed cut-eye control and event-cell ranking diagnostics."""
import argparse
from datetime import datetime
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT/'risk_6306_mining'))
import run_mining as old
from core import sha, dump, to_local, face_distance

IMPLEMENTATION = ['run_control.py']
MODES = ['reference', 'production', 'fixed', 'face']
LABELS = ['Micro', '+ Production', '+ Fixed geometry', '+ Moving face']


def fixed_context(ctx):
    """Replace geometry values only; preserve production, missingness and all targets."""
    arr = ctx['arr']
    gx, gy = np.meshgrid((arr['x_edges'][:-1]+arr['x_edges'][1:])/2,
                         (arr['y_edges'][:-1]+arr['y_edges'][1:])/2)
    u, v = to_local(gx, gy)
    distance, ahead = face_distance(u, v, 0.)
    aux = ctx['aux'].copy()
    mask = aux[:, 6].copy()
    old.require(np.isin(mask, [0, 1]).all(), 'Invalid geometry availability mask')
    old.require(np.all(mask == mask[:, :1, :1]), 'Position validity must be spatially uniform')
    aux[:, 4] = distance[None]/1000.*mask
    aux[:, 5] = ahead[None]/1000.*mask
    np.testing.assert_array_equal(aux[:, :4], ctx['aux'][:, :4])
    np.testing.assert_array_equal(aux[:, 6], ctx['aux'][:, 6])
    protocol = dict(ctx['protocol'], control_experiment=dict(
        version=1, mode='fixed_cuteye', fixed_station_m=0.,
        geometry='constant cut-eye segment u=0, v in [0,250]; not an actual daily face',
        channels=10, masks='exactly the same lagged masks as moving-face arm',
        comparison='fixed vs face: identical model, parameters, seeds, labels and dates',
        inference_limit='one static spatial-encoding control; cannot establish causal mining mechanism',
        implementation={name: sha(HERE/name) for name in IMPLEMENTATION}))
    return dict(ctx, aux=aux, protocol=protocol)


def verify_hashes(folder, hashes):
    for name, expected in hashes.items():
        old.require(sha(Path(folder)/name) == expected, f'Artifact changed: {folder}/{name}')


def checked_run(folder, ctx, period, seed, mode):
    cfg = old.read_json(folder/'run_config.json')
    end = old.read_json(folder/'completed.json')
    required = {'run_config.json', 'loss_log.csv', 'last_model.pth', 'predictions.npz'}
    old.require(set(end.get('hashes', {})) == required, 'Incomplete training artifact manifest')
    score = old.load_completed(folder, ctx, period, seed, mode)
    old.require(np.isfinite(score).all() and ((score >= 0) & (score <= 1)).all(), 'Invalid scores')
    _, ei = old.select_period(ctx['samples'], period)
    old.require(score.shape == ctx['arr']['target'][ei, 1].shape, 'Prediction shape mismatch')
    log = pd.read_csv(folder/'loss_log.csv')
    np.testing.assert_array_equal(log.epoch, np.arange(1, 16))
    old.require(np.isfinite(log.train_bce).all() and (log.train_bce >= 0).all(), 'Invalid loss log')
    expected_channels = 7 if mode == 'production' else 10
    old.require(cfg['input_channels'] == expected_channels, 'Input channel count mismatch')
    return score, cfg, dict(end['hashes'], **{'completed.json': sha(folder/'completed.json')})


def collect_prior(previous, references, ctx, seeds):
    """Verify all reused binary artifacts and reconstruct the earlier summary."""
    previous = Path(previous)
    complete = old.read_json(previous/'completed.json')
    old.require(complete.get('status') == 'verified_postprocessing_complete', 'Previous run incomplete')
    old.require(set(seeds) <= set(complete['seeds']), 'Missing requested seed in previous run')
    old.require(complete['new_runs'] == 4*len(complete['seeds']), 'Previous run count mismatch')
    old.require(old.read_json(previous/'protocol.json') == ctx['protocol'], 'Previous protocol mismatch')
    verify_hashes(previous, complete['report_hashes'])
    reference_record = old.read_json(previous/'references.json')
    hashes = dict(complete['report_hashes'])
    for name in ['completed.json', 'protocol.json', 'references.json']:
        hashes[name] = sha(previous/name)
    records = [{'path': str(previous.resolve()), 'hashes': hashes}]
    scores = {}; configs = {}; previous_metrics = pd.read_csv(previous/'metrics.csv')
    for period in ['A', 'B']:
        for seed in seeds:
            folder = Path(references)/f'train_{period}_high_all_seed{seed}'
            score, hashes = old.validate_reference(folder, ctx, period, seed)
            old.require(hashes == reference_record[f'{period}_{seed}']['hashes'], 'Original baseline changed since mining experiment')
            scores[(period, seed, 'reference')] = score
            records.append(dict(path=str(folder.resolve()), hashes=hashes))
            for mode in ['production', 'face']:
                folder = previous/f'{period}_{mode}_seed{seed}'
                score, cfg, hashes = checked_run(folder, ctx, period, seed, mode)
                scores[(period, seed, mode)] = score
                configs[(period, seed, mode)] = cfg
                records.append(dict(path=str(folder.resolve()), hashes=hashes))
    for (period, seed, mode), score in scores.items():
        _, ids = old.select_period(ctx['samples'], period)
        target = ctx['arr']['target'][ids, 1]
        count = ctx['arr']['event_counts'][ids, 1]
        m = old.metrics(score, target, count, True)
        row = previous_metrics.query('period == @period and seed == @seed and mode == @mode')
        old.require(len(row) == 1, 'Prior summary row missing/duplicated')
        row = row.iloc[0]
        checks = dict(cell_AP=m['cell_average_precision'], daily_AP=old.daily_ap(score, target),
                      brier=m['brier'], days=len(ids), events=int(count.sum()))
        for f in [5, 10, 20]:
            checks[f'recall_top{f}'] = m[f'top{f}']['event_recall']
            checks[f'area_top{f}'] = m[f'top{f}']['mean_alarm_area']
        for key, value in checks.items():
            old.require(np.isclose(row[key], value, rtol=1e-8, atol=1e-12), f'Prior metric mismatch: {period}/{seed}/{mode}/{key}')
    return scores, configs, records


def rank_bounds(values, value):
    """Descending 1-based ranks; preserve ties instead of arbitrarily breaking them."""
    v = np.asarray(values)
    return int((v > value).sum())+1, int((v >= value).sum())


def event_rows(ctx, scores):
    """One row per positive date/grid cell, with multiplicity; not fabricated event IDs."""
    arr = ctx['arr']; rows = []; daily = []
    for (period, seed, mode), score in scores.items():
        _, ids = old.select_period(ctx['samples'], period)
        counts = arr['event_counts'][ids, 1]
        maxima = score.max((1, 2))
        for j, index in enumerate(ids):
            day_best, day_worst = rank_bounds(maxima, maxima[j])
            daily.append(dict(period=period, seed=seed, mode=mode, date=str(arr['dates'][index]),
                high_events=int(counts[j].sum()), day_positive=int(counts[j].any()),
                day_score=float(maxima[j]), day_rank_best=day_best, day_rank_worst=day_worst))
            for row, col in np.argwhere(counts[j] > 0):
                value = score[j, row, col]
                best, worst = rank_bounds(score[j], value)
                global_best, global_worst = rank_bounds(score, value)
                valid = bool(ctx['aux'][index-1, 6, row, col])
                rows.append(dict(period=period, seed=seed, mode=mode, date=str(arr['dates'][index]),
                    row=int(row), col=int(col), event_count=int(counts[j, row, col]),
                    grid_x=float((arr['x_edges'][col]+arr['x_edges'][col+1])/2),
                    grid_y=float((arr['y_edges'][row]+arr['y_edges'][row+1])/2), score=float(value),
                    spatial_rank_best=best, spatial_rank_worst=worst,
                    spatial_rank_mid=(best+worst)/2, spatial_cell_count=score.shape[1]*score.shape[2],
                    space_time_rank_best=global_best, space_time_rank_worst=global_worst,
                    day_rank_best=day_best, day_rank_worst=day_worst, evaluated_days=len(ids),
                    latest_report_date=(pd.Timestamp(str(arr['dates'][index]))-pd.Timedelta(days=2)).strftime('%Y-%m-%d'),
                    face_position_valid=int(valid),
                    grid_centre_to_lagged_face_m=float(ctx['aux'][index-1, 4, row, col]*1000) if valid else None,
                    grid_centre_ahead_of_lagged_face_m=float(ctx['aux'][index-1, 5, row, col]*1000) if valid else None))
    return pd.DataFrame(rows), pd.DataFrame(daily)


def export_diagnostics(out, ctx, scores, configs, previous):
    events, daily = event_rows(ctx, scores)
    events.to_csv(out/'event_cell_ranks.csv', index=False, encoding='utf-8-sig')
    daily.to_csv(out/'daily_ranks.csv', index=False, encoding='utf-8-sig')
    rows = []; day_rows = []
    for (period, seed, mode), score in scores.items():
        _, ids = old.select_period(ctx['samples'], period)
        target = ctx['arr']['target'][ids,1]; count = ctx['arr']['event_counts'][ids,1]
        m = old.metrics(score, target, count, True)
        r = dict(period=period, seed=seed, mode=mode, days=len(ids), events=int(count.sum()),
                 cell_AP=m['cell_average_precision'], daily_AP=old.daily_ap(score,target), brier=m['brier'])
        for f in [5,10,20]:
            r[f'recall_top{f}']=m[f'top{f}']['event_recall']; r[f'area_top{f}']=m[f'top{f}']['mean_alarm_area']
        rows.append(r)
        for j,index in enumerate(ids):
            day_rows.append(dict(period=period, seed=seed, mode=mode, date=str(ctx['arr']['dates'][index]),
                high_events=int(count[j].sum()), day_positive=int(target[j].any()), day_score=float(score[j].max()),
                hit_top5=float((old.alarm_weights(score[j],.05)*count[j]).sum()),
                hit_top10=float((old.alarm_weights(score[j],.10)*count[j]).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(out/'metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(day_rows).to_csv(out/'daily_scores.csv', index=False, encoding='utf-8-sig')
    table.groupby(['period','mode'])[['cell_AP','daily_AP','recall_top5','recall_top10','recall_top20']].agg(['mean','std']).to_csv(
        out/'metrics_mean_sd.csv', encoding='utf-8-sig')
    comparisons = []
    for (period, seed), group in table.groupby(['period', 'seed']):
        g = group.set_index('mode')
        for left, right in [('face', 'reference'), ('face', 'production'), ('fixed', 'production'), ('face', 'fixed')]:
            if left not in g.index or right not in g.index:
                continue
            comparisons.append(dict(period=period, seed=int(seed), left=left, right=right,
                delta_cell_AP=float(g.loc[left, 'cell_AP']-g.loc[right, 'cell_AP']),
                delta_daily_AP=float(g.loc[left, 'daily_AP']-g.loc[right, 'daily_AP']),
                delta_recall_top10=float(g.loc[left, 'recall_top10']-g.loc[right, 'recall_top10'])))
    pd.DataFrame(comparisons).to_csv(out/'control_comparisons.csv', index=False)
    params = []
    for (period, seed, mode), cfg in configs.items():
        params.append(dict(period=period, seed=seed, mode=mode, channels=cfg['input_channels'], parameters=cfg['parameters']))
    pd.DataFrame(params).to_csv(out/'parameter_counts.csv', index=False)
    plot_metrics(table, out/'ap_comparison.png')
    lines = ['# 6306 固定几何对照与逐事件网格诊断', '',
        f'复用来源：{Path(previous).name}。所有旧模型、预测和日志在本次运行中重新校验哈希；AP和覆盖指标从预测重算。',
        '固定几何组（fixed）保留微震、日报推进量、生产意见和所有掩码，仅将几何参考线固定在切眼 u=0。',
        '动态几何组（face）沿用累计进尺位置。两组均10通道、同参数量、同种子、同15轮最终模型、同样本。',
        '不调整原有网格、标签、面积预算、时间边界或训练轮数；不在A/B选择阈值或最好轮次。',
        '先看 face−fixed 的每个种子方向，再看均值；固定几何同样提高时，原提升可能包含静态空间编码收益。',
        '仅一个固定空间编码对照仍不能确证采动因果机制，且推进量、生产意见仍含时间信息。',
        'A/B已被查看，本轮是探索性补充。3个种子重复同一批事件，标准差不是置信区间。',
        '空间AP为所有评估日×网格的合并排序；日级AP是最大网格分数对事件日期的排序。二者不可当成准确率。',
        'event_cell_ranks.csv 每行对应一个事件占据网格，event_count 保留重数；没有伪造原始事件ID或坐标。',
        '排名1为最高，best/worst表示并列范围；事件距离使用网格中心与D−2日报，非精确震源到煤壁距离。',
        '参数量见parameter_counts.csv；所有日期的分数见daily_ranks.csv。', '',
        '```', table.groupby(['period','mode'])[['cell_AP','daily_AP','recall_top10']].agg(['mean','std']).to_string(), '```']
    (out/'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def plot_metrics(table, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for i, period in enumerate(['A', 'B']):
        for j, metric in enumerate(['cell_AP', 'daily_AP']):
            ax = axes[i, j]
            group = table[table.period == period]
            modes = [m for m in MODES if m in set(group['mode'])]
            for seed, frame in group.groupby('seed'):
                values = frame.set_index('mode').loc[modes, metric]
                ax.plot(range(len(modes)), values, 'o-', label=f'Seed {seed}', alpha=.8, lw=1.2)
            mean = group.groupby('mode')[metric].mean().loc[modes]
            ax.scatter(range(len(modes)), mean, marker='_', color='black', s=350, linewidths=2.2, zorder=5, label='Mean')
            ax.set_xticks(range(len(modes)), [LABELS[MODES.index(m)] for m in modes], fontsize=8)
            ax.set_title(f'{period}: '+('Pooled day-cell AP' if metric == 'cell_AP' else 'Daily max-score AP'))
            ax.set_ylabel('AP'); ax.set_ylim(bottom=0); ax.grid(axis='y', alpha=.2)
            if i == 0 and j == 0: ax.legend(fontsize=8)
    fig.suptitle('Same events across seeds; exploratory follow-up', fontsize=12)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['audit', 'run'])
    p.add_argument('--previous', type=Path, default=PROJECT/'output_6306_mining_v1/session_20261031_224956_978069')
    p.add_argument('--references', type=Path, default=PROJECT/'output_6306_levels')
    p.add_argument('--data', type=Path, default=PROJECT/'input_6306_levels')
    p.add_argument('--reports', type=Path, default=PROJECT/'risk_6306_mining/source/reports_raw.csv')
    p.add_argument('--output', type=Path)
    p.add_argument('--device', choices=['cpu','cuda'], default='cuda')
    p.add_argument('--seed42-only', action='store_true', help='Smoke test only; not the full three-seed experiment')
    a = p.parse_args()
    seeds = [42] if a.seed42_only else [42,43,44]
    ctx = old.prepare(a.data, a.reports)
    fixed = fixed_context(ctx)
    scores, configs, records = collect_prior(a.previous, a.references, ctx, seeds)
    out = a.output or PROJECT/'output_6306_geometry_control_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    protocol = dict(fixed['protocol'], seeds=seeds, reused_artifacts=records)
    if (out/'control_protocol.json').exists():
        old.require(old.read_json(out/'control_protocol.json') == protocol, 'Resume protocol/artifact mismatch; use a new session')
    elif out.exists() and any(out.iterdir()):
        raise FileExistsError('Nonempty unrelated output; use a new session')
    if (out/'completed.json').exists():
        old.require(a.action == 'run', 'Use a NEW output for audit; this output contains a completed control experiment')
        end = old.read_json(out/'completed.json')
        old.require(end.get('status') == 'geometry_control_complete' and end.get('seeds') == seeds,
                    'Invalid completed control experiment')
        verify_hashes(out, end['report_hashes'])
        for period in ['A','B']:
            for seed in seeds:
                checked_run(out/f'{period}_fixed_seed{seed}', fixed, period, seed, 'face')
    out.mkdir(parents=True, exist_ok=True)
    dump(out/'control_protocol.json', protocol)
    old.write_audit(out, ctx)
    dump(out/'prior_verification.json', dict(status='all_reused_artifacts_hashed_and_metrics_recomputed', records=records))
    # Diagnostics for all existing results are saved before new training starts.
    if not (out/'completed.json').exists():
        export_diagnostics(out, ctx, scores, configs, a.previous)
    if a.action == 'audit':
        dump(out/'diagnostics_completed.json', dict(status='prior_diagnostics_complete_no_new_training', seeds=seeds))
        print(f'Diagnostics complete; NO new training: {out}', flush=True)
        return
    new_count = 0; resumed_count = 0
    for period in ['A', 'B']:
        for seed in seeds:
            folder = out/f'{period}_fixed_seed{seed}'
            if not folder.exists():
                # Existing training function is reused unchanged; mode face means all 7 auxiliary channels.
                old.train_one(folder, fixed, period, seed, 'face', a.device)
                new_count += 1
            else:
                resumed_count += 1
            score, cfg, _ = checked_run(folder, fixed, period, seed, 'face')
            dynamic_cfg = configs[(period, seed, 'face')]
            old.require(cfg['parameters'] == dynamic_cfg['parameters'] and cfg['input_channels'] == dynamic_cfg['input_channels'],
                        'Fixed and moving geometry parameter counts differ')
            for k in ['train_ids','eval_ids','micro_scales','advance_scale']:
                old.require(cfg[k] == dynamic_cfg[k], f'Unmatched control setting: {k}')
            scores[(period, seed, 'fixed')] = score
            configs[(period, seed, 'fixed')] = cfg
    for item in records:
        verify_hashes(item['path'], item['hashes'])
    export_diagnostics(out, ctx, scores, configs, a.previous)
    reports = ['metrics.csv','metrics_mean_sd.csv','daily_scores.csv','event_cell_ranks.csv','daily_ranks.csv',
               'control_comparisons.csv','parameter_counts.csv','REPORT.md','ap_comparison.png']
    dump(out/'completed.json', dict(status='geometry_control_complete', seeds=seeds, new_runs=new_count,
        resumed_runs=resumed_count, total_control_runs=2*len(seeds), reused_prior_runs=6*len(seeds),
        report_hashes={n:sha(out/n) for n in reports}, study_status='exploratory follow-up'))
    print(f'Completed: {out}', flush=True)


if __name__ == '__main__':
    main()
