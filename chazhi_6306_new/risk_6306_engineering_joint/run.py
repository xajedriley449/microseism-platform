"""Fixed 2x2 integration experiment. Run from the existing project root."""
import argparse
import contextlib
import json
import os
import platform
import socket
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from ._legacy.common import dump,read_json,sha,verify,require,setup,completed,finish,environment,table,state_digest
from ._legacy.baseline import find_baseline,load_context,reuse_issues,reproduce
from ._legacy.metrics import score
from ._legacy.models import validate_predictions
from .features import load_reports,build_aux,attach,audit_features
from .reuse import check_structure,reproduce_independent
from .train import fit,predict_saved
from .report import generate,cases,archive,ARMS

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent


def safe_output(out,project,baseline,source,structure,reports):
    out=Path(out).resolve()
    protected=[HERE,Path(baseline),Path(source),Path(structure),Path(reports).parent,
               Path(project)/'data',Path(project)/'input_6306_levels',Path(project)/'input_6306_daily_xy']
    protected += list(Path(project).glob('risk_6306*'))
    for p in protected:
        p=p.resolve()
        require(out!=p and p not in out.parents and out not in p.parents,'Output overlaps protected directory: '+str(p))
    return out


@contextlib.contextmanager
def exclusive(out,clear=False):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    path=out.parent/('.'+out.name+'.engineering_joint.lock')
    if path.exists() and clear:
        old=read_json(path)
        require(old.get('hostname')==socket.gethostname(),'Lock belongs to another host; inspect it before removal')
        pid=int(old['pid']);alive=True
        if os.name=='nt':
            import ctypes
            kernel=ctypes.WinDLL('kernel32',use_last_error=True)
            kernel.OpenProcess.restype=ctypes.c_void_p
            kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
            kernel.CloseHandle.argtypes=[ctypes.c_void_p]
            handle=kernel.OpenProcess(0x1000,False,pid)
            if handle:kernel.CloseHandle(handle)
            else:alive=ctypes.get_last_error()!=87
        else:
            try:os.kill(pid,0)
            except ProcessLookupError:alive=False
            except PermissionError:alive=True
        require(not alive,'Recorded process is still alive. Do not start concurrent runs.')
        path.unlink()
    try:fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise ValueError('Another run or a stale lock exists: '+str(path)+'. After verifying the old process stopped, use -ClearLock / --clear-lock.')
    with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),hostname=socket.gethostname(),output=str(out)),f)
    try:yield
    finally:path.unlink(missing_ok=True)


def resolve_baseline(project,structure,explicit):
    if explicit:return Path(explicit).resolve()
    record=Path(structure)/'protocol.json'
    if record.exists():
        name=Path(read_json(record)['baseline'].replace('\\','/')).name
        candidate=Path(project)/'output_6306_projection_supervision_v1'/name
        if candidate.exists():return candidate.resolve()
    return find_baseline(project)


def code_identity():
    return {p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*')
            if p.is_file() and p.suffix in ('.py','.json','.ps1') and p.name!='package_manifest.json'}


def execute(ctx,protocol,tasks,baseline,structure,old_info,fingerprints,aux_info,out,action,device,policy):
    """Also exercised end-to-end with synthetic sources; formal CLI enforces 15 epochs."""
    started=time.monotonic();out=Path(out);device=torch.device(device)
    settings=protocol['settings'];raw_aux,lineage,clean,report_audit,report_source,report_hashes=aux_info
    spec=dict(version=1,task='existing 6306 E>=1e5 J, next day, 10-day history',
        baseline=str(baseline),structure=str(structure),baseline_fingerprints=fingerprints,
        source_fingerprints=ctx['fingerprints'],report_fingerprints=report_hashes,
        implementation=code_identity(),settings=settings,seeds=protocol['seeds'],policy=policy,
        environment=environment(device),comparisons=list(ARMS),report_lag_days=1,
        latest_report_for_target='D-2',study_status='exploratory_existing_A_B',
        integration='7-channel engineering ConvLSTM residual before output; zero output initialization',
        primary_metrics=['cell_AP','day_AP'],new_weight_searches=0)
    setup(out,spec)
    if completed(out):print('Verified complete; no new training:',out,flush=True);return out
    audit=dict(new_formal_fits=12 if policy=='reuse' else 24,epochs=settings['epochs'],
        periods=['A','B'],seeds=protocol['seeds'],policy=policy,
        expected_result_rows=24,auxiliary_inputs=7,weight_searches=0,
        final_epoch_selection='fixed, no online A/B metrics',stopping_rule='finish this 2x2 only')
    dump(out/'audit.json',audit)
    print('Output:',out,flush=True);print('Frozen formal budget:',audit['new_formal_fits'],'fits x',settings['epochs'],'epochs',flush=True)
    audit_features(out/'audit',ctx,tasks,raw_aux,lineage,clean,report_audit,report_source)
    augmented={}
    for task in tasks:
        if task['period'] not in augmented:augmented[task['period']]=attach(task['stage'],raw_aux,task['train'])
    for period,stage in augmented.items():dump(out/'audit'/f'{period}_preprocessing.json',stage['audit'])
    if action=='audit':print('AUDIT COMPLETE; no real training.',flush=True);return out
    require(device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable: activate the existing env2')
    torch.set_num_threads(settings['threads'])
    predictions={};configs=[];counts=dict(new_fits=0,completed_fits_reused=0,old_models_reused=0)
    # All twelve old predictions must reproduce before ANY new fitting.
    if policy=='reuse':
        for task in tasks:
            p,s=task['period'],task['seed']
            for structural in ('common','independent'):
                arm=structural+'_micro';key=(p,s,arm);folder=out/'reused_micro'/f'{p}_{arm}_seed{s}'
                old_folder=task['folder'] if structural=='common' else old_info[(p,s)]['folder']
                setup(folder,dict(source=str(old_folder),source_completion_sha256=sha(old_folder/'completed.json'),environment=environment(device)))
                if completed(folder):
                    with np.load(folder/'predictions.npz',allow_pickle=False) as z:pred={k:z[k].copy() for k in z.files}
                    validate_predictions(pred,task['stage'],task['ev'],structural)
                else:
                    print('Reproducing old checkpoint:',p,s,structural,flush=True)
                    pred,errors=(reproduce(task,device,settings) if structural=='common'
                                 else reproduce_independent(old_info[(p,s)],task,device))
                    np.savez_compressed(folder/'predictions.npz',**pred)
                    dump(folder/'reproduction.json',dict(max_absolute_errors=errors,rtol=2e-5,atol=1e-7))
                    finish(folder)
                predictions[key]=pred;counts['old_models_reused']+=1
                oldcfg=task['common_cfg'] if structural=='common' else old_info[(p,s)]['cfg']
                configs.append(dict(period=p,seed=s,arm=arm,parameters=oldcfg['parameters'],source='verified_old_checkpoint',
                    initial_backbone_sha256=task['common_cfg']['_backbone_sha256'],engineering_initial_sha256=None))
    # Finish the full fixed fitting batch before producing any new held-out predictions or scores.
    for task in tasks:
        modes=('engineering',) if policy=='reuse' else ('micro','engineering')
        for mode in modes:
            stage=task['stage'] if mode=='micro' else augmented[task['period']]
            for structural in ('common','independent'):
                arm=structural+'_'+mode;p,s=task['period'],task['seed']
                folder=out/'models'/f'{p}_{arm}_seed{s}'
                if action=='report':require((folder/'completed.json').exists(),'Report requires all model training complete: '+str(folder))
                _,cfg,reused=fit(folder,stage,task['train'],task['ev'],s,task['weights'],settings,device,
                    structural,identity=dict(period=p,spec=spec),mode=mode,defer_prediction=True)
                counts['completed_fits_reused' if reused else 'new_fits']+=1
                configs.append(dict(period=p,seed=s,arm=arm,parameters=cfg['parameters'],source='new_fixed_recipe',
                    initial_backbone_sha256=cfg['initial_backbone_sha256'],engineering_initial_sha256=cfg['engineering_initial_sha256']))
    for task in tasks:
        paired=[c for c in configs if c['period']==task['period'] and c['seed']==task['seed']]
        require(len(paired)==4 and len({c['initial_backbone_sha256'] for c in paired})==1,'Four-cell backbone initialization mismatch')
        eng=[c for c in paired if c['arm'].endswith('_engineering')]
        require(len({c['engineering_initial_sha256'] for c in eng})==1,'Engineering branch initialization mismatch')
    print('All planned training complete. Evaluating every arm and seed.',flush=True)
    for task in tasks:
        for arm in ARMS:
            key=(task['period'],task['seed'],arm)
            if key in predictions:continue
            structural,mode=arm.split('_');stage=task['stage'] if mode=='micro' else augmented[task['period']]
            predictions[key]=predict_saved(out/'models'/f'{key[0]}_{arm}_seed{key[1]}',stage,task['ev'],device,settings['batch_size'],structural,mode)
    collections=[[] for _ in range(7)]
    for task in tasks:
        for arm in ARMS:
            key=(task['period'],task['seed'],arm);pred=predictions[key]
            # Labels, loss statistics and masks are identical in all four cells.
            result=score(pred,task['stage'],task['ev'],ctx,task['period'],task['seed'],arm,task['common_cfg']['stats'],task['weights'])
            collections[0].append(result[0])
            for i in range(1,7):collections[i].extend(result[i])
            dest=out/'predictions'/f'{key[0]}_{arm}_seed{key[1]}.npz';dest.parent.mkdir(exist_ok=True)
            np.savez_compressed(dest,**pred)
    for hashes in (fingerprints,ctx['fingerprints'],report_hashes):verify(Path('/'),hashes)
    verify(HERE,spec['implementation'])
    generate(out,collections,configs,audit,counts);cases(out,tasks,predictions,ctx['arr']['dates'])
    dump(out/'runtime.json',dict(seconds_this_invocation=time.monotonic()-started,python=sys.version,
        platform=platform.platform(),environment=environment(device),sources_unchanged=True,
        real_experiment=not str(ctx.get('source_run','')).startswith('SYNTHETIC')))
    for name in ('FAILED.json','INTERRUPTED.json'):(out/name).unlink(missing_ok=True)
    archive(out);finish(out,new_fit_budget=audit['new_formal_fits'],analysis='fixed_2x2_all_24_cells')
    print('COMPLETE. Return:',out/'engineering_joint_results.zip',flush=True)
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='audit',choices=('audit','run','report'))
    p.add_argument('--project',type=Path,default=PROJECT)
    p.add_argument('--baseline',type=Path);p.add_argument('--source-run',type=Path)
    p.add_argument('--structure',type=Path);p.add_argument('--reports',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--policy',choices=('reuse','refit'),default='reuse')
    p.add_argument('--clear-lock',action='store_true');a=p.parse_args(argv)
    project=a.project.resolve();structure=(a.structure or project/'output_6306_structure_control_v1'/'session_main').resolve()
    reports=(a.reports or project/'risk_6306_mining'/'source'/'reports_raw.csv').resolve()
    verify(HERE,read_json(HERE/'package_manifest.json'))
    baseline=resolve_baseline(project,structure,a.baseline)
    print('Checking original data, labels, split, weights and checkpoints...',flush=True)
    ctx,protocol,tasks,fingerprints,rows=load_context(project,baseline,a.source_run)
    require(protocol['settings']==dict(epochs=15,hidden=16,batch_size=16,lr=.001,weight_decay=.0001,threads=4),
            'Unexpected formal training recipe; this package targets the inspected frozen experiment')
    out=(a.output or project/'output_6306_engineering_joint_v1'/'session_main').resolve()
    out=safe_output(out,project,baseline,ctx['source_run'],structure,reports)
    old_info={}
    if a.policy=='reuse':
        issues=reuse_issues(tasks,a.device)
        require(not issues,'Old common runtime differs: '+'; '.join(issues)+'. Use original env2/device or explicit --policy refit with a NEW --output (24 fits).')
        old_info,h,_=check_structure(structure,baseline,tasks,a.device);fingerprints.update(h)
    clean,audit,rhash,source=load_reports(reports);aux,lineage=build_aux(clean,ctx['arr'])
    aux_info=(aux,lineage,clean,audit,source,rhash)
    with exclusive(out,a.clear_lock):
        try:execute(ctx,protocol,tasks,baseline,structure,old_info,fingerprints,aux_info,out,a.action,a.device,a.policy)
        except KeyboardInterrupt:
            if (out/'protocol.json').exists() and not (out/'completed.json').exists():
                dump(out/'INTERRUPTED.json',dict(status='interrupted',resume='Run the identical command; last completed epoch is retained.'))
            raise
        except Exception as e:
            if (out/'protocol.json').exists() and not (out/'completed.json').exists():
                dump(out/'FAILED.json',dict(error=repr(e),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':main()
