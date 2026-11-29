"""Complete derived-field ablations; fixed DEV selection, paired A/B evaluation."""
import argparse
from pathlib import Path
import shutil
import tempfile
import time
import traceback
import zipfile
import numpy as np
import pandas as pd
from .utils import require, sha, dump, read_json, setup, digest, lock, safe_output, verified, finish, table, save_npz

HERE = Path(__file__).resolve().parent
DEFAULTS = dict(epochs=15, hidden=16, batch_size=8, lr=.001, weight_decay=.0001, gradient_clip=5., threads=4)


def code_identity():
    return {p.relative_to(HERE).as_posix(): sha(p) for p in sorted(HERE.rglob('*.py'))}


def verify_package():
    path = HERE/'PACKAGE_SHA256.json'
    if path.exists():
        for name, value in read_json(path).items(): require(sha(HERE/name) == value, 'Package file changed: '+name)


def archive(out):
    out = Path(out)
    paths = [p for p in out.rglob('*') if p.is_file() and not {'models', 'predictions'} & set(p.relative_to(out).parts)
             and (p.suffix in ('.csv', '.json', '.txt', '.html', '.png', '.svg') or p.name.endswith('_geometry.npz'))
             and p.name not in ('completed.json', 'ARCHIVE_MANIFEST.json', 'FAILED.json', 'INTERRUPTED.json')]
    dump(out/'ARCHIVE_MANIFEST.json', {p.relative_to(out).as_posix(): sha(p) for p in paths})
    tmp = out/'derived_fields_results.zip.pending'
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED) as z:
        for p in paths+[out/'ARCHIVE_MANIFEST.json']: z.write(p, p.relative_to(out))
    tmp.replace(out/'derived_fields_results.zip')


def training_audit(out):
    logs = []; summaries = []; gradients = []
    for path in sorted(Path(out).rglob('training_summary.json')):
        cfg = read_json(path); name = path.parent.relative_to(out).as_posix()
        frame = pd.read_csv(path.parent/'loss_log.csv'); frame.insert(0, 'run', name); logs.append(frame)
        summaries.append(dict(run=name, seed=cfg['seed'], weights=str(cfg['weights']), epochs=cfg['settings']['epochs'],
            initial_model_sha256=cfg['initial_model_sha256'], parameters=cfg['parameters'], training_seconds=cfg['training_seconds'],
            peak_cuda_allocated_bytes=cfg['peak_cuda_allocated_bytes']))
        if (path.parent/'gradient_diagnostics.csv').exists():
            g = pd.read_csv(path.parent/'gradient_diagnostics.csv'); g.insert(0, 'run', name); gradients.append(g)
    if logs: table(out, 'training_curves', pd.concat(logs, ignore_index=True))
    if gradients: table(out, 'gradient_diagnostics', pd.concat(gradients, ignore_index=True))
    table(out, 'training_runs', summaries)


def previous_baseline(out, previous, stages, seeds):
    rows = []; previous = Path(previous) if previous else None
    for stage in stages:
        for seed in seeds:
            meta = dict(period=stage.name, seed=seed, previous=str(previous))
            candidates = [] if previous is None else [previous/'predictions'/f'{stage.name}_{arm}_seed{seed}.npz' for arm in ('coupled', 'coupled_base', 'base')]
            found = [p for p in candidates if p.exists()]
            if len(found) != 1:
                rows.append(dict(**meta, status='not_checked_missing_or_ambiguous_cache')); continue
            old = found[0]; new = Path(out)/'predictions'/f'{stage.name}_base_seed{seed}.npz'
            metadata = read_json(old.with_suffix('.json'))
            require(sha(old) == metadata['sha256'], 'Previous prediction hash changed: '+str(old))
            with np.load(old, allow_pickle=False) as a, np.load(new, allow_pickle=False) as b:
                if not np.array_equal(a['ids'], b['ids']) or a['count'].shape != b['count'].shape:
                    rows.append(dict(**meta, status='not_comparable_calendar_or_grid')); continue
                values = {k+'_max_abs_difference': float(np.max(np.abs(a[k].astype(float)-b[k].astype(float)))) for k in ('count', 'energy')}
                exact = all(np.array_equal(a[k], b[k]) for k in ('count', 'energy'))
            rows.append(dict(**meta, status='exact_prediction_match' if exact else 'different_recheck_settings_environment_and_protocol', **values))
    table(out, 'previous_baseline_check', rows)


def status(out):
    out = Path(out)
    require((out/'protocol.json').exists(), 'No protocol in '+str(out))
    spec = read_json(out/'protocol.json')
    print('OUTPUT:', out, '\nPROFILE:', spec['profile'], '\nSCOPE:', spec['aux_scope'])
    if (out/'selection'/'selection.json').exists():
        selection = read_json(out/'selection'/'selection.json')
        print('SELECTION:', selection['choices'])
    for root in [out/'selection'/'models', out/'models']:
        if root.exists():
            for folder in sorted(root.iterdir()):
                print(folder.name, 'complete' if verified(folder) else 'partial; resume same command')
    print('RESULT:', 'complete' if verified(out) else 'in progress / interrupted')
    for name in ('FAILED.json', 'INTERRUPTED.json'):
        if (out/name).exists(): print(name, read_json(out/name)['error'])


def execute(stages, out, settings, seeds, device, profile, fingerprints, action='run', figures=True, bootstrap=2000, previous=None):
    import torch
    from .loss import normalizers
    from ._base.baselines import build
    from .selection import choose
    from .train import fit, predict, environment
    from .evaluate import evaluate
    from .field_metrics import evaluate_fields
    from .diagnostics import daily_records, summarize_records
    from .energy_diagnostics import summarize_energy_records
    from .intervals import generate as intervals
    from .report import generate
    out = Path(out); started = time.perf_counter(); protocol = read_json(out/'protocol.json'); pid = digest(protocol)
    require(device == 'cpu' or torch.cuda.is_available(), 'CUDA unavailable. Activate env2, or use --device cpu in a new output.')
    dev = next(s for s in stages if s.name == 'DEV'); formal = [s for s in stages if s.name != 'DEV']
    selection = choose(dev, out/'selection', settings, device, pid, protocol['aux_scope'],
                       report_only=action == 'report', combinations=protocol['combinations'])
    arms = selection['formal_arms']; runtime = []; pairs = []; derived = []
    print('FROZEN ARMS:', arms, flush=True)
    for stage in formal:
        save_npz(out/'audit'/f'{stage.name}_geometry.npz', volume=stage.volume, area=stage.area,
                 x_edges=stage.x_edges, y_edges=stage.y_edges, z_edges=stage.z_edges)
        stats = stage.train_stats(); norms = normalizers(stage, stats, protocol['aux_scope'])
        dump(out/'audit'/f'{stage.name}_loss_normalizers.json', norms)
        for seed in seeds:
            initial = []
            for arm, weights in arms.items():
                name = f'{stage.name}_{arm}_seed{seed}'; folder = out/'models'/name
                if action == 'report':
                    require(verified(folder), 'Report requires completed model: '+name)
                    summary = read_json(folder/'training_summary.json')
                else:
                    summary = fit(folder, stage, stats, norms, 'coupled', seed, settings, device, pid, weights=weights, diagnostics=True)
                require(summary['weights'] == weights and summary['protocol_id'] == pid, 'Model identity mismatch')
                initial.append(summary['initial_model_sha256'])
                if action != 'train':
                    path = out/'predictions'/(name+'.npz'); pred = predict(folder, stage, stage.evaluation, device, path)
                    derived.append(daily_records(stage, path, arm, seed))
                    runtime.append(dict(period=stage.name, arm=arm, seed=seed, parameters=summary['parameters'],
                        training_seconds=summary['training_seconds'], peak_cuda_allocated_bytes=summary['peak_cuda_allocated_bytes'],
                        inference_seconds=pred['inference_seconds'], milliseconds_per_day=pred['milliseconds_per_day']))
            require(len(set(initial)) == 1, 'Paired full initialization differs')
            pairs.append(dict(period=stage.name, seed=seed, initial_model_sha256=initial[0], identical=True))
        if action != 'train':
            build(stage, out/'predictions')
            for baseline in ('uniform', 'static', 'recent10'):
                derived.append(daily_records(stage, out/'predictions'/f'{stage.name}_{baseline}.npz', baseline, -1))
    training_audit(out); table(out, 'paired_initialization', pairs)
    if action == 'train':
        print('TRAINING COMPLETE. Re-run with action run or report and identical settings.', flush=True); return
    if formal:
        table(out, 'runtime', runtime)
        daily, summary = evaluate(formal, out, seeds, arms)
        fields = evaluate_fields(formal, out, seeds, arms)
        frame = pd.concat(derived, ignore_index=True); table(out, 'daily_derived_fields', frame)
        table(out, 'daily_grade_summary', summarize_records(frame))
        table(out, 'daily_total_energy_summary', summarize_energy_records(frame))
        intervals(out, daily, fields, frame, arms, bootstrap)
        previous_baseline(out, previous, formal, seeds)
    generate(out, selection, formal, figures)
    if figures and formal:
        from .plots import cases, summaries
        print('Drawing physical-coordinate cases and contribution plots...', flush=True)
        summaries(out); cases(formal, out, arms, seeds[0])
        generate(out, selection, formal, figures)  # Include verified plot index.
    for path, value in fingerprints.items(): require(sha(path) == value, 'Input changed during run: '+path)
    require(code_identity() == protocol['code'], 'Implementation changed during run')
    dump(out/'invocation.json', dict(seconds=time.perf_counter()-started, environment=environment(device),
        synthetic=profile == 'synthetic', source_hashes_verified=True, formal_arms=arms))
    for name in ('FAILED.json', 'INTERRUPTED.json'): (out/name).unlink(missing_ok=True)
    archive(out)
    finish(out, ['derived_fields_results.zip', 'ARCHIVE_MANIFEST.json', 'protocol.json', 'selection/selection.json'],
           profile=profile, planned_fits=selection['dev_fits']+len(arms)*len(formal)*len(seeds))
    print('COMPLETE:', out/'derived_fields_results.zip', flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', default='run', choices=('audit', 'run', 'train', 'report', 'status'))
    parser.add_argument('--profile', choices=('pilot', 'quick', 'full'), default='full')
    parser.add_argument('--aux-scope', choices=('voxel', 'block2', 'block4', 'day'), default='voxel')
    parser.add_argument('--project', type=Path, default=HERE.parent)
    parser.add_argument('--source-run', type=Path); parser.add_argument('--reports', type=Path)
    parser.add_argument('--output', type=Path); parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--epochs', type=int, default=15); parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--threads', type=int, default=4); parser.add_argument('--no-figures', action='store_true')
    parser.add_argument('--clear-lock', action='store_true'); parser.add_argument('--synthetic', action='store_true')
    parser.add_argument('--no-combinations', action='store_true'); parser.add_argument('--previous-base', type=Path)
    args = parser.parse_args(argv); verify_package()
    require(args.epochs > 0 and args.batch_size > 0 and args.threads > 0, 'Positive settings required')
    profile = 'synthetic' if args.synthetic else args.profile
    settings = dict(DEFAULTS, epochs=args.epochs, batch_size=args.batch_size, threads=args.threads)
    if args.synthetic: settings['hidden'] = 3
    seeds = [42, 43, 44] if profile == 'full' else [42]
    out = safe_output(args.output or args.project/'output_6306_derived_fields_v1'/f'{profile}_{args.aux_scope}', args.project)
    if args.action == 'status': status(out); return
    with lock(out, args.clear_lock):
        try:
            with tempfile.TemporaryDirectory(prefix='derived_fields_prepare_') as temp:
                try:
                    if args.synthetic:
                        from .synthetic import make_stages
                        stages = make_stages(); fingerprints = {}
                        dump(Path(temp)/'SYNTHETIC_ONLY.json', dict(warning='NOT REAL MINE DATA OR SCIENTIFIC RESULTS'))
                    else:
                        from ._base.data import prepare
                        names = ['DEV'] if profile == 'pilot' else ['DEV', 'A', 'B']
                        stages, fingerprints = prepare(args.project, profile, Path(temp), args.source_run, args.reports, period_names=names)
                except BaseException as exc:
                    failure = out.parent/(out.name+'_preparation_failure_'+str(time.time_ns()))
                    shutil.copytree(temp, failure)
                    dump(failure/'FAILED.json', dict(error=repr(exc), traceback=traceback.format_exc(),
                        advice='Inspect frozen source, monitoring and Z audit. No silent clipping/imputation.'))
                    shutil.make_archive(str(failure), 'zip', failure)
                    print('Preparation diagnostics saved:', str(failure)+'.zip', flush=True); raise
                spec = dict(version=1, experiment='systematic_derived_fields', profile=profile, settings=settings, seeds=seeds,
                    code=code_identity(), inputs=fingerprints, device=args.device, figures=not args.no_figures,
                    aux_scope=args.aux_scope, combinations=not args.no_combinations,
                    architecture='original coupled Network and base multiscale loss unchanged; no classification head',
                    alpha_candidates=[0, .1, .3, 1.], selection_seed=42,
                    selection='DEV only, own four proper primary scores; alpha 0 eligible; retain four best positive ablations',
                    combination_gate='at most one magnitude+risk pair; single improvement>=1%, all scores<=110% baseline; joint improves best member two-score mean>=0.5%',
                    checkpoint='fixed final epoch; per-epoch resume; identical initial model and batch order across paired arms',
                    thresholds_J=[1000, 10000, 100000], base_scales=[1, 2, 4, 'day'],
                    stage_splits={s.name: dict(train=s.train.tolist(), evaluation=s.evaluation.tolist(), z_edges=s.z_edges.tolist()) for s in stages},
                    evaluation_status='synthetic_only' if args.synthetic else 'exploratory; A/B previously inspected',
                    gradient_diagnostic='fixed train-only batch at initialization/final epoch; no optimization modification')
                setup(out, spec)
                if args.action != 'report' and verified(out):
                    print('Already complete and verified:', out/'derived_fields_results.zip'); return
                shutil.copytree(temp, out/'audit', dirs_exist_ok=True)
            count = len(stages)-1
            print(f'Fits: {13+5*count*len(seeds)} guaranteed; at most {14+6*count*len(seeds)} with DEV-gated joint; {settings["epochs"]} epochs each.', flush=True)
            if args.action == 'audit':
                print('AUDIT COMPLETE; no training:', out/'audit'); return
            previous = args.previous_base or args.project/'output_6306_count_energy_v1'/'full'
            execute(stages, out, settings, seeds, args.device, profile, fingerprints, args.action,
                    not args.no_figures, bootstrap=40 if args.synthetic else 2000, previous=previous)
        except BaseException as exc:
            if (out/'protocol.json').exists():
                dump(out/('INTERRUPTED.json' if isinstance(exc, KeyboardInterrupt) else 'FAILED.json'),
                    dict(error=repr(exc), traceback=traceback.format_exc(), resume='Fix cause; rerun identical command. Never delete protocol.json to bypass identity checks.'))
            raise


if __name__ == '__main__': main()
