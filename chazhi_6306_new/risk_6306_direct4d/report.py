"""Paired results with no significance claims, cherry-picking, or automatic expansion."""
from pathlib import Path
import json
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import require, clean, dump, table, sha

DIRECTIONS = dict(cell_AP=1, day_AP=1, cell_brier=-1, day_brier=-1, recall_top5=1,
                  recall_top10=1, recall_top20=1, time_bin_AP=1, event_time_top1_recall=1,
                  conditional_time_event_nll=-1, conditional_z_event_nll=-1,
                  joint_poisson_nll_per_day=-1, joint_half_deviance_per_day=-1,
                  conditional_joint_event_nll=-1)


def contrasts(rows):
    f = pd.DataFrame(rows); paired = []
    require(not f.duplicated(['period', 'seed', 'arm']).any(), 'Duplicate result rows')
    for (period, seed), group in f.groupby(['period', 'seed']):
        require(len(group) == 2 and set(group.arm) == {'projection', 'direct4d'}, 'Missing paired arm')
        g = group.set_index('arm')
        for metric, direction in DIRECTIONS.items():
            a, b = g.loc['direct4d', metric], g.loc['projection', metric]
            a = np.nan if a is None else a; b = np.nan if b is None else b
            paired.append(dict(period=period, seed=seed, metric=metric, projection=b, direct4d=a,
                               delta_direct_minus_projection=a-b, signed_advantage=direction*(a-b)))
    paired = pd.DataFrame(paired); summary = []
    for (period, metric), g in paired.groupby(['period', 'metric']):
        v = g.dropna(subset=['signed_advantage'])
        summary.append(dict(period=period, metric=metric, seeds=len(v), projection_mean=v.projection.mean(),
                            direct4d_mean=v.direct4d.mean(), projection_sd=v.projection.std(ddof=1),
                            direct4d_sd=v.direct4d.std(ddof=1), delta_mean=v.delta_direct_minus_projection.mean(),
                            direct_better_seeds=int((v.signed_advantage > 1e-12).sum()),
                            direct_worse_seeds=int((v.signed_advantage < -1e-12).sum())))
    return paired, pd.DataFrame(summary)


def generate(out, collections, joint_daily, joint_events, configs, audit, counts):
    names = ('metrics', 'daily_scores', 'event_cell_ranks', 'time_bin_scores', 'view_metrics',
             'time_head_metrics', 'consistency_daily')
    for name, rows in zip(names, collections): table(out, name, rows)
    table(out, 'joint_daily_scores', joint_daily); table(out, 'joint_event_voxels', joint_events)
    table(out, 'parameter_counts', configs)
    paired, summary = contrasts(collections[0])
    table(out, 'paired_differences', paired); table(out, 'contrast_summary', summary)
    f = pd.DataFrame(collections[0])
    means = f.groupby(['period', 'arm'])[list(DIRECTIONS)].agg(['mean', 'std'])
    means.columns = ['_'.join(c) for c in means.columns]; table(out, 'metrics_mean_sd', means.reset_index())
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, metric in zip(axes.flat, ('cell_AP', 'day_AP', 'joint_poisson_nll_per_day', 'conditional_joint_event_nll')):
        sub = paired[paired.metric == metric]
        for period, g in sub.groupby('period'):
            ax.scatter(g.projection, g.direct4d, label=period)
            for r in g.itertuples():
                if pd.notna(r.projection) and pd.notna(r.direct4d): ax.annotate(str(r.seed), (r.projection, r.direct4d), fontsize=8)
        vals = sub[['projection', 'direct4d']].to_numpy(dtype=float); vals = vals[np.isfinite(vals)]
        if vals.size:
            lo, hi = vals.min(), vals.max(); pad = max((hi-lo)*.08, 1e-5)
            ax.plot([lo-pad, hi+pad], [lo-pad, hi+pad], '--', color='gray', linewidth=1)
        ax.set(xlabel='Projection supervision', ylabel='Direct 4D supervision', title=metric)
        ax.legend()
    fig.tight_layout(); fig.savefig(Path(out) / 'paired_comparison.png', dpi=170); plt.close(fig)
    record = dict(audit=audit, execution_counts_this_invocation=counts, result_rows=len(f),
                  primary_metrics=['cell_AP', 'day_AP'], joint_diagnostics=list(DIRECTIONS)[-3:],
                  normalization='Direct4D uses training-only normalized mean daily half-Poisson-deviance',
                  stopping_rule='No automatic extra seeds, epochs, losses, networks, or geological inputs',
                  inference='Descriptive paired experiment on previously examined A/B periods; seeds are not independent events')
    dump(Path(out) / 'SUMMARY.json', clean(record))
    lines = ['# 6306 直接四维监督固定对照', '',
             f"输入：{audit['inputs']}；固定 {audit['epochs']} 轮；A/B × 种子 42、43、44。", '',
             'projection：保持原 XY/日级占用目标及 XZ/YZ/TX/TY/TZ 辅助损失。',
             'direct4d：只对共同四维期望计数场使用 Poisson 半偏差；不保留 XY、日级或投影辅助损失。',
             '两个方案使用相同完整网络、初始化、历史输入、掩码、训练日期、批序、优化器和固定最终轮。',
             '这同时改变了监督分辨率与目标权重构成，不能把差异单独归因于四维标签；比较的是两套完整监督方案。',
             'direct4d 按日求和后用训练期常数参考模型的平均半偏差作固定归一化；没有调参。',
             '稀疏标签仅节省存储。所有有效零事件体素仍通过预测率总和进入损失。计数可大于1，不二值化。',
             '六投影始终由共同场求和；一致性仍由结构保证，不能当作预测增益。', '',
             '## 结果', '', '```', summary.to_string(index=False), '```', '',
             '## 解释边界', '',
             '- 主指标仍为 cell_AP 和 day_AP；保留原有效面积预算覆盖、Brier 与日内指标。',
             '- 共同四维 Poisson NLL、半偏差和事件条件联合 NLL 对两组都计算，越小越好。',
             '- 原 evaluation_objective 是同一套投影目标下的诊断分数；两组训练 loss 数值不可直接比较。',
             '- 四维 NLL 依赖当前分箱与 Poisson 工作假设；不是实际物理应力场的误差。',
             '- 三个种子的标准差不是置信区间；A/B 已被反复查看，结果为探索性补充。',
             '- 直接监督更好/相近/更差均如实保留；不自动追加 combined、4D 卷积或地质实验。',
             '- 未新增独立验证集，固定15轮不是分别充分调参后的最优比较。',
             '- 标签中的无事件沿用现有目录口径，不等于监测完整性已经逐日核实。', '',
             '回传 direct4d_results.zip。模型与断点保留本地，结果包不包含原始目录及大权重。']
    (Path(out) / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')


def cases(out, tasks, predictions, dates):
    views = ('xy', 'xz', 'yz', 'tx', 'ty', 'tz')
    for task in tasks:
        if task['seed'] != 42: continue
        p, ids, stage = task['period'], task['ev'], task['stage']
        event_indices = np.flatnonzero(stage['labels']['xy'][ids].sum((1, 2)) > 0)
        if not len(event_indices): continue
        chosen = sorted(set(event_indices[[0, len(event_indices)//2, -1]].tolist()))
        for j in chosen:
            fig, axes = plt.subplots(3, 6, figsize=(16, 7))
            for c, view in enumerate(views):
                matrices = [stage['labels'][view][ids[j]]] + [predictions[(p, 42, a)][view][j] for a in ('projection', 'direct4d')]
                vmax = max(float(m.max()) for m in matrices) or 1
                for r, matrix in enumerate(matrices):
                    axes[r, c].imshow(np.where(stage['masks'][view], matrix, np.nan), origin='lower', aspect='auto', vmin=0, vmax=vmax)
                    axes[r, c].set_title(f'{view.upper()} [0, {vmax:.3g}]' if r == 0 else '', fontsize=10)
                    axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
                axes[0, 0].set_ylabel('Observed counts'); axes[1, 0].set_ylabel('Projection'); axes[2, 0].set_ylabel('Direct4D')
            fig.suptitle(f'{p}: {dates[ids[j]]}; seed42; first/middle/last event date')
            fig.tight_layout(); fig.savefig(Path(out) / f'case_{p}_{dates[ids[j]]}.png', dpi=150); plt.close(fig)


def archive(out):
    out = Path(out)
    files = [p for p in sorted(out.rglob('*')) if p.is_file() and
             p.relative_to(out).parts[0] not in ('models', 'predictions', 'reproduction') and
             p.name not in ('completed.json', 'ARCHIVE_MANIFEST.json', 'FAILED.json', 'INTERRUPTED.json') and
             p.suffix in ('.csv', '.json', '.md', '.png', '.log')]
    hashes = {p.relative_to(out).as_posix(): sha(p) for p in files}
    dump(out / 'ARCHIVE_MANIFEST.json', hashes)
    tmp = out / 'direct4d_results.zip.pending'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in files: z.write(p, p.relative_to(out).as_posix())
        z.write(out / 'ARCHIVE_MANIFEST.json', 'ARCHIVE_MANIFEST.json')
    tmp.replace(out / 'direct4d_results.zip')
