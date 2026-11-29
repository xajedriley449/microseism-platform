"""Run from project root: python -m risk_6306_structure_control.run audit|run."""
import argparse
import sys
import platform
import time
from pathlib import Path
import numpy as np
import torch
from .common import (HERE,PROJECT,dump,clean,table,setup,completed,finish,sha,verify,read_json,
                     require,separate_output,environment)
from .baseline import find_baseline,load_context,reuse_issues,reproduce
from .train import fit,load_prediction
from .metrics import score
from .report import generate,archive


def execute(ctx,protocol,tasks,baseline,out,fingerprints,audit_rows,action,device,policy):
    start=time.monotonic(); device=torch.device(device); settings=protocol['settings']
    code={p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*.py')}
    code['source_manifest.json']=sha(HERE/'source_manifest.json')
    spec=dict(version=1,baseline=str(baseline),baseline_fingerprints=fingerprints,
        raw_fingerprints=ctx['fingerprints'],implementation=code,common_policy=policy,
        settings=settings,seeds=protocol['seeds'],environment=environment(device),
        comparisons=['common_six','independent_six'],primary_time_source='tx',
        source_implementation=protocol['implementation'],study_status='exploratory_existing_A_B')
    setup(out,spec)
    if completed(out): print('Verified complete; no new fitting:',out,flush=True); return out
    issues=reuse_issues(tasks,device)
    audit=dict(status='audit_passed' if policy=='refit' or not issues else 'reuse_blocked',
        common_policy=policy,reuse_environment_issues=issues,
        frozen_epochs=settings['epochs'],seeds=protocol['seeds'],periods=['A','B'],
        new_formal_fits=6 if policy=='reuse' else 12,weight_search_runs=0,
        original_gpu_hardware='Not recorded in old run config; exact physical GPU identity cannot be certified',
        initialization='Shared encoders and fusion are copied exactly from the original seeded common network',
        safeguards=['identical chronological splits and training-only preprocessing',
                    'same SIX objective and original selected weights',
                    'same optimizer, batches, training permutation seed, gradient clipping and final epoch',
                    'no A/B scoring until all planned fitting finishes',
                    'no automatic refit fallback or parameter search'])
    dump(out/'audit.json',audit); table(out,'audit_runs',audit_rows)
    print('Output:',out,flush=True)
    print('Frozen budget:',audit['new_formal_fits'],'new formal fits;',settings['epochs'],'epochs each',flush=True)
    if issues and policy=='reuse':
        raise ValueError('Old-model reuse blocked: '+'; '.join(issues)+
            '. Restore the original environment, or explicitly use -CommonPolicy refit with a NEW -Output (12 fits).')
    if action=='audit':
        print('AUDIT COMPLETE. No real training and no test-metric selection.',flush=True); return out
    require(device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable; activate env2. No fitting started.')
    torch.set_num_threads(settings['threads'])
    if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
    predictions={}; configs=[]; counts=dict(new_fits=0,resumed_or_reused_completed_fits=0,reused_original_common=0)
    # Validate every original SIX prediction before training any independent network.
    if policy=='reuse':
        for task in tasks:
            key=(task['period'],task['seed'],'common'); folder=out/'reused_common'/f'{key[0]}_seed{key[1]}'
            reuse_spec=dict(baseline_folder=str(task['folder']),
                hashes=read_json(task['folder']/'completed.json')['hashes'],environment=environment(device))
            setup(folder,reuse_spec)
            if completed(folder): pred=load_prediction(folder,task['stage'],task['ev'],'common')
            else:
                pred,errors=reproduce(task,device,settings)
                np.savez_compressed(folder/'predictions.npz',**pred)
                dump(folder/'reproduction.json',dict(max_absolute_errors=errors,rtol=2e-5,atol=1e-7,
                    uses_original_saved_scores=True,all_evaluation_dates_reproduced=True))
                finish(folder)
            predictions[key]=pred; counts['reused_original_common']+=1
            cfg=task['common_cfg']
            configs.append(dict(period=key[0],seed=key[1],arm='common',source='original_six',
                parameters=cfg['parameters'],initial_backbone_sha256=cfg['_backbone_sha256']))
    # Complete the entire planned fitting batch before generating comparative A/B scores.
    for task in tasks:
        for arm in (['independent'] if policy=='reuse' else ['common','independent']):
            key=(task['period'],task['seed'],arm)
            pred,cfg,reused=fit(out/'models'/f'{key[0]}_{arm}_seed{key[1]}',
                task['stage'],task['train'],task['ev'],key[1],task['weights'],settings,device,arm,
                identity=dict(baseline=str(baseline),period=key[0],spec=spec))
            predictions[key]=pred
            counts['resumed_or_reused_completed_fits' if reused else 'new_fits']+=1
            configs.append(dict(period=key[0],seed=key[1],arm=arm,source='new_fixed_recipe_fit',
                parameters=cfg['parameters'],initial_backbone_sha256=cfg['initial_backbone_sha256']))
    for task in tasks:
        c=[r for r in configs if r['period']==task['period'] and r['seed']==task['seed']]
        require(len(c)==2 and c[0]['initial_backbone_sha256']==c[1]['initial_backbone_sha256'],
                'Paired backbone initialization mismatch')
    collections=[[] for _ in range(7)]
    for task in tasks:
        for arm in ('common','independent'):
            result=score(predictions[(task['period'],task['seed'],arm)],task['stage'],task['ev'],ctx,
                         task['period'],task['seed'],arm,task['common_cfg']['stats'],task['weights'])
            collections[0].append(result[0])
            for i in range(1,7): collections[i].extend(result[i])
    verify(Path('/'),fingerprints); verify(Path('/'),ctx['fingerprints']); verify(HERE,code)
    generate(out,collections,configs,audit,counts)
    gpu=dict(name=torch.cuda.get_device_name(device),peak_allocated_GiB=torch.cuda.max_memory_allocated(device)/2**30,
             peak_reserved_GiB=torch.cuda.max_memory_reserved(device)/2**30) if device.type=='cuda' else None
    dump(out/'runtime.json',dict(seconds_this_invocation=time.monotonic()-start,python=sys.version,
        platform=platform.platform(),gpu=gpu,environment=environment(device),
        source_unchanged=True,baseline_unchanged=True,
        memory_scope='This invocation only; PyTorch allocator, excludes other processes and driver allocations'))
    archive(out); finish(out,new_fit_budget=audit['new_formal_fits'],analysis='fixed_all_pairs')
    print('COMPLETE:',out,flush=True); print('Return this file for analysis:',out/'structure_results.zip',flush=True)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',nargs='?',default='audit',choices=['audit','run'])
    parser.add_argument('--project',type=Path,default=PROJECT)
    parser.add_argument('--baseline',type=Path); parser.add_argument('--source-run',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--common-policy',choices=['reuse','refit'],default='reuse')
    args=parser.parse_args(); project=args.project.resolve()
    if args.action=='run':
        require(args.device!='cuda' or torch.cuda.is_available(),
                'CUDA unavailable. Activate the original env2; CPU refitting requires explicit --device cpu --common-policy refit.')
    # Validate shipped source files; no package installation or file overwrite occurs.
    verify(HERE,read_json(HERE/'package_manifest.json'))
    baseline=find_baseline(project,args.baseline)
    ctx,protocol,tasks,fingerprints,rows=load_context(project,baseline,args.source_run)
    out=(args.output or project/'output_6306_structure_control_v1'/'session_main').resolve()
    out=separate_output(out,baseline,ctx['source_run'],project)
    execute(ctx,protocol,tasks,baseline,out,fingerprints,rows,args.action,args.device,args.common_policy)


if __name__=='__main__': main()
