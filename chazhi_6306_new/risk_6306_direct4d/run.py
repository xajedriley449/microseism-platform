"""Run one fixed comparison: existing projection supervision vs direct 4D Poisson."""
import argparse
import platform
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from .common import (HERE, PROJECT, dump, table, setup, completed, finish, read_json, require,
                     verify, sha, environment, code_identity, safe_output, exclusive)
from .context import resolve_baseline, load_context, reproduce
from .train import fit, load_model, predict
from .joint import fit_joint_stats, summarize_joint
from ._snapshot.features import audit_features
from ._snapshot._legacy.metrics import score
from .report import generate, cases, archive


def execute(ctx, protocol, tasks, hashes, aux_info, out, action, device, policy, mode):
    started = time.monotonic(); out = Path(out); device = torch.device(device)
    settings = protocol['settings']; code = code_identity()
    spec = dict(version=1, task='6306 next-day E>=1e5 J hard counts', inputs=mode, policy=policy,
                settings=settings, seeds=protocol['seeds'], environment=environment(device), implementation=code,
                source_fingerprints=ctx['fingerprints'], comparator_fingerprints=hashes,
                comparisons=['projection', 'direct4d'], joint_label_sha256={t['period']:t['joint'].digest for t in tasks},
                supervision='direct4d replaces ALL original loss terms; no combined arm',
                normalization='training-only mean daily half-deviance of area-weighted constant reference',
                study_status='exploratory_existing_A_B', checkpoint_selection='fixed_final_epoch')
    setup(out, spec)
    if completed(out):
        print('Verified complete. No new training:', out, flush=True); return out
    audit = dict(inputs=mode, policy=policy, epochs=settings['epochs'], periods=['A', 'B'], seeds=protocol['seeds'],
                 new_formal_fits=6 if policy == 'reuse' else 12, expected_metric_rows=12, weight_search_runs=0,
                 identical_initialization='entire network, including engineering branch when selected',
                 label_axes='D,T,Z,Y,X', energy_threshold_J=1e5, future_time_bins=4,
                 zero_voxels='included in summed predicted rate; not discarded or downsampled',
                 negative_sampling=False, projection_target_match='all six projections exactly matched on all dates',
                 reference_weights='original selected weights, without new selection',
                 early_stopping=False, training_metrics_only=True)
    dump(out / 'audit.json', audit)
    print('Output:', out, flush=True)
    print('Frozen budget:', audit['new_formal_fits'], 'new fits x', settings['epochs'], 'epochs; inputs:', mode, flush=True)
    audit_dir = out / 'audit'; audit_dir.mkdir(exist_ok=True)
    for period in ('A', 'B'):
        t = next(t for t in tasks if t['period'] == period)
        t['joint'].save(audit_dir / f'{period}_joint_labels.npz')
        dump(audit_dir / f'{period}_preprocessing.json', t['stage']['audit'])
        dump(audit_dir / f'{period}_joint_loss_stats.json', fit_joint_stats(t['joint'], t['train'], t['stage']['area']))
        table(audit_dir, f'{period}_dates', [dict(partition=part, date=str(ctx['arr']['dates'][i]), target_index=int(i),
                  events=int(t['stage']['labels']['xy'][i].sum())) for part, ids in [('train',t['train']),('evaluation',t['ev'])] for i in ids])
    if aux_info is not None: audit_features(audit_dir / 'engineering', ctx, tasks, *aux_info)
    if action == 'audit':
        print('AUDIT COMPLETE: labels/configurations checked; no training. Old prediction replay runs before formal fitting.', flush=True)
        return out
    require(device.type != 'cuda' or torch.cuda.is_available(), 'CUDA unavailable; activate the original env2')
    torch.set_num_threads(settings['threads'])
    if device.type == 'cuda': torch.cuda.reset_peak_memory_stats(device)
    configs = []; counts = dict(new_fits=0, completed_models_reused=0, old_comparators_reused=0)
    # Reproduce all old outputs before training any direct model, without scoring A/B.
    if policy == 'reuse':
        for t in tasks:
            folder = out / 'reproduction' / f"{t['period']}_seed{t['seed']}"
            setup(folder, dict(model_sha256=sha(t['old_folder']/'last_model.pth'),
                               prediction_sha256=sha(t['old_prediction']), environment=environment(device)))
            if not completed(folder):
                print('Replaying old projection model:', t['period'], t['seed'], flush=True)
                errors = reproduce(t, settings, mode, device)
                dump(folder / 'errors.json', dict(max_absolute_errors=errors, rtol=2e-5, atol=1e-7)); finish(folder)
            counts['old_comparators_reused'] += 1
            configs.append(dict(period=t['period'], seed=t['seed'], arm='projection',
                                parameters=t['old_config']['parameters'], initial_state_sha256=t['initial_state_sha256'],
                                source='verified_original_checkpoint'))
    planned = ['direct4d'] if policy == 'reuse' else ['projection', 'direct4d']
    if action == 'report':
        for t in tasks:
            for arm in planned:
                require(completed(out / 'models' / f"{t['period']}_{arm}_seed{t['seed']}"),
                        'Report requires all planned training to have finished; use run to resume')
    for t in tasks:
        for arm in planned:
            folder = out / 'models' / f"{t['period']}_{arm}_seed{t['seed']}"
            cfg, reused = fit(folder, t, settings, device, arm, mode, dict(period=t['period'], experiment=spec))
            counts['completed_models_reused' if reused else 'new_fits'] += 1
            configs.append(dict(period=t['period'], seed=t['seed'], arm=arm, parameters=cfg['parameters'],
                                initial_state_sha256=cfg['initial_state_sha256'], source='new_fixed_recipe'))
    for t in tasks:
        pair = [c for c in configs if c['period']==t['period'] and c['seed']==t['seed']]
        require(len(pair)==2 and len({c['initial_state_sha256'] for c in pair})==1
                and len({c['parameters'] for c in pair})==1, 'Paired full-network equality failed')
    print('All planned fits finished. Evaluating both supervision schemes on every period and seed.', flush=True)
    collections = [[] for _ in range(7)]; joint_daily = []; joint_events = []; predictions = {}
    (out / 'predictions').mkdir(exist_ok=True)
    for t in tasks:
        for arm in ('projection', 'direct4d'):
            folder = t['old_folder'] if arm=='projection' and policy=='reuse' else out/'models'/f"{t['period']}_{arm}_seed{t['seed']}"
            model = load_model(folder/'last_model.pth', t, settings, mode, device)
            pred, days, events = predict(model, t, settings, device, ctx['arr']['dates'], arm)
            del model
            rows = score(pred, t['stage'], t['ev'], ctx, t['period'], t['seed'], arm,
                         fit_loss_stats(t['stage'], t['train']), t['weights'])
            rows[0].update(summarize_joint(days)); collections[0].append(rows[0])
            for i in range(1, 7): collections[i].extend(rows[i])
            joint_daily.extend(days); joint_events.extend(events)
            key = (t['period'], t['seed'], arm); predictions[key] = pred
            np.savez_compressed(out/'predictions'/f'{key[0]}_{arm}_seed{key[1]}.npz', **pred)
    require(len(collections[0]) == 12, 'Incomplete planned result set')
    for evidence in (hashes, ctx['fingerprints']): verify(Path('/'), evidence)
    verify(HERE, code)
    generate(out, collections, joint_daily, joint_events, configs, audit, counts)
    cases(out, tasks, predictions, ctx['arr']['dates'])
    dump(out/'runtime.json', dict(seconds_this_invocation=time.monotonic()-started, python=sys.version,
             platform=platform.platform(), environment=environment(device), sources_unchanged=True,
             peak_allocated_GiB=torch.cuda.max_memory_allocated(device)/2**30 if device.type=='cuda' else None,
             real_experiment=not str(ctx['source_run']).startswith('SYNTHETIC')))
    for name in ('FAILED.json','INTERRUPTED.json'): (out/name).unlink(missing_ok=True)
    archive(out); finish(out, new_fit_budget=audit['new_formal_fits'], analysis='fixed_direct4d_comparison')
    print('COMPLETE. Return:', out/'direct4d_results.zip', flush=True)
    return out


from ._snapshot._legacy._vendor.model import fit_loss_stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', nargs='?', default='audit', choices=('check', 'audit', 'run', 'report'))
    p.add_argument('--project', type=Path, default=PROJECT)
    for name in ('joint', 'baseline', 'source-run', 'reports', 'output'): p.add_argument('--'+name, type=Path)
    p.add_argument('--inputs', choices=('engineering','micro'), default='engineering')
    p.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    p.add_argument('--policy', choices=('reuse','refit'), default='reuse')
    p.add_argument('--clear-lock', action='store_true'); a = p.parse_args(argv)
    verify(HERE, read_json(HERE/'package_manifest.json'))
    if a.action == 'check':
        import unittest
        result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromName('risk_6306_direct4d.test_direct4d'))
        if not result.wasSuccessful(): raise SystemExit(1)
        return
    project = a.project.resolve(); joint = (a.joint or project/'output_6306_engineering_joint_v1'/'session_main').resolve()
    reports = (a.reports or project/'risk_6306_mining'/'source'/'reports_raw.csv').resolve()
    baseline = resolve_baseline(project, joint, a.baseline, a.inputs)
    print('Checking original source data, model configuration, labels, and input identity...', flush=True)
    ctx, protocol, tasks, hashes, aux = load_context(project, joint, baseline, a.source_run, reports, a.inputs, a.device, a.policy)
    out = (a.output or project/'output_6306_direct4d_v1'/('session_main' if a.inputs=='engineering' else 'session_micro')).resolve()
    out = safe_output(out, project, [joint, baseline, ctx['source_run'], reports.parent])
    with exclusive(out, a.clear_lock):
        try: execute(ctx, protocol, tasks, hashes, aux, out, a.action, a.device, a.policy, a.inputs)
        except KeyboardInterrupt:
            if (out/'protocol.json').exists() and not (out/'completed.json').exists():
                dump(out/'INTERRUPTED.json', dict(resume='Run the identical command; last completed epoch is retained.'))
            raise
        except Exception as e:
            if (out/'protocol.json').exists() and not (out/'completed.json').exists():
                dump(out/'FAILED.json', dict(error=repr(e), traceback=traceback.format_exc()))
            raise


if __name__ == '__main__': main()
