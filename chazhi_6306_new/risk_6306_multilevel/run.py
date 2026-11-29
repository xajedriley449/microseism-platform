"""Fixed 12-fit experiment: common engineering field, high-only versus three bands."""
import argparse
import contextlib
import os
from pathlib import Path
import socket
import time
import traceback
import zipfile
import numpy as np
import torch
from .data import prepare,audit,SETTINGS,SEEDS
from .model import ARMS
from .train import fit,predict_saved
from .evaluate import evaluate
from .report import generate
from ._eval.core import require,read_json,sha,table
from ._engineer._legacy.common import dump,setup,completed,finish,environment

HERE=Path(__file__).resolve().parent


def code_identity():
    return {p.relative_to(HERE).as_posix():sha(p) for p in sorted(HERE.rglob('*.py'))}


@contextlib.contextmanager
def lock(out,clear=False):
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True);p=out.parent/('.'+out.name+'.multilevel.lock')
    if clear and p.exists():
        info=read_json(p);require(info['hostname']==socket.gethostname(),'Lock belongs to another host')
        pid=int(info['pid']);alive=True
        if os.name=='nt':
            import ctypes
            k=ctypes.WinDLL('kernel32',use_last_error=True)
            k.OpenProcess.restype=ctypes.c_void_p;k.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32]
            k.CloseHandle.argtypes=[ctypes.c_void_p]
            h=k.OpenProcess(0x1000,False,pid)
            if h:k.CloseHandle(h)
            else:alive=ctypes.get_last_error()!=87
        else:
            try:os.kill(pid,0)
            except ProcessLookupError:alive=False
            except PermissionError:alive=True
        require(not alive,'Recorded process is still running');p.unlink()
    try:fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise ValueError('Run lock exists: '+str(p)+'. After checking the old process stopped, use --clear-lock.')
    with os.fdopen(fd,'w') as f:
        import json
        json.dump(dict(pid=os.getpid(),hostname=socket.gethostname()),f)
    try:yield
    finally:p.unlink(missing_ok=True)


def safe_output(out,project,joint,source):
    out=Path(out).resolve();project=Path(project).resolve()
    protected=[HERE,joint,source,project/'data']+list(project.glob('input_6306*'))+list(project.glob('risk_6306*'))
    for p in protected:
        p=Path(p).resolve();require(out!=p and p not in out.parents and out not in p.parents,'Output overlaps protected path: '+str(p))
    return out


def archive(out):
    paths=[p for p in out.rglob('*') if p.is_file() and p.relative_to(out).parts[0] not in ('models','predictions')
           and p.suffix in ('.csv','.json','.md','.png','.npz')
           and p.name not in ('completed.json','ARCHIVE_MANIFEST.json','FAILED.json','INTERRUPTED.json')]
    dump(out/'ARCHIVE_MANIFEST.json',{p.relative_to(out).as_posix():sha(p) for p in paths})
    with zipfile.ZipFile(out/'multilevel_results.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in paths+[out/'ARCHIVE_MANIFEST.json']:z.write(p,p.relative_to(out))


def execute(ctx,out,device='cpu',settings=None,seeds=SEEDS,action='run',figures=True,synthetic=False):
    settings=dict(settings or SETTINGS);out=Path(out);device=torch.device(device);start=time.monotonic()
    ec=ctx['ec']
    spec=dict(version=1,experiment='fixed_common_engineering_high_vs_multilevel',settings=settings,seeds=list(seeds),
              arms=list(ARMS),thresholds_J=[1000.,10000.,100000.],weights=ctx['weights'],
              loss='mean of train-normalized original per-band objectives; high-only uses band3',
              four_class_decision='argmax of Poisson maximum-energy grade probabilities; ties choose lower grade',
              evaluation_status='exploratory_existing_A_B',inputs=ec['evidence'].hashes.copy(),
              implementation=code_identity(),environment=environment(device),synthetic=synthetic,
              formal_fit_budget=2*len(seeds)*len(ctx['stages']),figures=figures)
    setup(out,spec)
    if completed(out):print('Verified complete; no new training:',out/'multilevel_results.zip',flush=True);return out
    torch.set_num_threads(settings['threads']);audit(ctx,out)
    if action=='audit':print('AUDIT COMPLETE; no training:',out,flush=True);return out
    require(device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable; activate env2 or explicitly use --device cpu')
    configurations=[];new_fits=0;reused=0
    for period,stage in ctx['stages'].items():
        train,ev=ec['periods'][period]
        for seed in seeds:
            pair=[]
            for arm in ARMS:
                folder=out/'models'/f'{period}_{arm}_seed{seed}'
                if action=='report':require(completed(folder),'Report requires all fixed fits completed: '+str(folder))
                cfg,was_reused=fit(folder,stage,train,ev,ctx['stats'][period],ctx['weights'][period],settings,seed,arm,device,
                                   identity=dict(period=period,protocol=spec))
                pair.append(cfg);configurations.append(dict(period=period,**cfg));reused+=int(was_reused);new_fits+=int(not was_reused)
            require(pair[0]['shared_and_high_initial_sha256']==pair[1]['shared_and_high_initial_sha256'],
                    'Paired initialization differs')
    print('All planned fits completed; evaluating fixed final checkpoints.',flush=True)
    predictions={}
    for period,stage in ctx['stages'].items():
        for seed in seeds:
            for arm in ARMS:
                name=f'{period}_{arm}_seed{seed}'
                pred=predict_saved(out/'models'/name,stage,ec['periods'][period][1],device)
                predictions[(period,arm,seed)]=pred
                (out/'predictions').mkdir(exist_ok=True);np.savez_compressed(out/'predictions'/(name+'.npz'),**pred)
    classes,spatial=evaluate(ctx,out,predictions,seeds,compare_old=not synthetic)
    fields=('period','arm','seed','parameters','shared_and_high_parameters','shared_and_high_initial_sha256')
    table(out,'parameter_counts',[{k:c[k] for k in fields} for c in configurations])
    generate(out,ctx,classes,spatial,configurations,figures)
    ec['evidence'].verify()
    require(code_identity()==spec['implementation'],'Implementation changed during run')
    dump(out/'audit'/'consumed_file_hashes.json',ec['evidence'].hashes)
    dump(out/'runtime.json',dict(seconds_this_invocation=time.monotonic()-start,new_fits=new_fits,reused_fits=reused,
                                source_inputs_unchanged=True,synthetic=synthetic))
    for name in ('FAILED.json','INTERRUPTED.json'):(out/name).unlink(missing_ok=True)
    archive(out);finish(out,analysis='fixed_multilevel',fits=len(configurations))
    print('COMPLETE. Return:',out/'multilevel_results.zip',flush=True);return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='run',choices=('run','audit','report'))
    p.add_argument('--project',type=Path,default=HERE.parent);p.add_argument('--joint-run',type=Path)
    p.add_argument('--reports',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda');p.add_argument('--no-figures',action='store_true')
    p.add_argument('--clear-lock',action='store_true');a=p.parse_args(argv)
    manifest=read_json(HERE/'package_manifest.json')
    for name,digest in manifest.items():require(sha(HERE/name)==digest,'Package changed: '+name)
    project=a.project.resolve();joint=(a.joint_run or project/'output_6306_engineering_joint_v1'/'session_main').resolve()
    out=(a.output or project/'output_6306_multilevel_v1'/'session_main').resolve()
    print('Fixed budget: 12 fits x 15 epochs; no new threshold, seed, epoch, or loss-weight search.',flush=True)
    # Acquire the task lock before expensive preparation; no source directories are writable targets.
    out=safe_output(out,project,joint,project/'output_6306_rotated_v1')
    with lock(out,a.clear_lock):
        try:
            ctx=prepare(project,joint,a.reports)
            execute(ctx,out,a.device,action=a.action,figures=not a.no_figures)
        except BaseException as exc:
            if (out/'protocol.json').exists() and not (out/'completed.json').exists():
                dump(out/('INTERRUPTED.json' if isinstance(exc,KeyboardInterrupt) else 'FAILED.json'),
                     dict(error=repr(exc),traceback=traceback.format_exc(),resume='Run the identical command.'))
            raise


if __name__=='__main__':main()
