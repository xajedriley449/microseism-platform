"""Run complete follow-up diagnostics without changing the baseline experiment."""
import argparse
from pathlib import Path
from datetime import datetime
import platform
import sys
import time
import zipfile
import torch
from .common import (HERE,PROJECT,find_baseline,verify_baseline,prepare_context,setup,sha,verify,
    require,read_json,dump,completed,finish)
from . import diagnose,retrain


def archive(out):
    target=out/'diagnostic_results.zip'
    with zipfile.ZipFile(target.with_suffix('.zip.pending'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(out.rglob('*')):
            if not p.is_file() or p==target or p.name.endswith('.pending') or p.name=='completed.json':continue
            if p.suffix in ('.pth','.npz') or 'epochs' in p.parts:continue
            z.write(p,p.relative_to(out).as_posix())
    target.with_suffix('.zip.pending').replace(target)


def execute(ctx,baseline,out,protocol,fingerprints,action,device,batch=4,gradient_days=128,epochs=45,train_batch=16):
    device=torch.device(device);require(device.type!='cuda' or torch.cuda.is_available(),'CUDA unavailable; activate your training env or use -Device cpu')
    torch.set_num_threads(protocol['settings']['threads'])
    code={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.ps1')}
    spec=dict(version=1,baseline=str(baseline),baseline_hashes=fingerprints,implementation=code,action=action,
        device=str(device),torch_version=str(torch.__version__),inference_batch=batch,gradient_days=gradient_days,
        inner_epochs=epochs,train_batch=train_batch,seeds=protocol['seeds'],
        safeguards=['frozen original model weights','all priors fit on train target IDs','inner-only retraining',
                    'no full 4D input expansion','zero-time-weight control retained','original data/checkpoints never overwritten'])
    setup(out,spec)
    if completed(out):print('All outputs verified; nothing to rerun:',out,flush=True);return out
    start=time.monotonic()
    if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
    print('Output:',out,flush=True)
    print('Action:',action,'Frozen models:',len(protocol['seeds'])*6 if action!='retrain' else 0,
          'Inner training runs:',len(protocol['seeds'])*10 if action!='diagnose' else 0,flush=True)
    if action in ('diagnose','all'):diagnose.execute(ctx,baseline,out/'frozen',protocol,device,batch,gradient_days)
    if action in ('retrain','all'):retrain.execute(ctx,baseline,out/'inner_controls',protocol,device,epochs,train_batch,batch)
    # Verify raw-source and baseline immutability again after all work.
    verify(Path('/'),ctx['fingerprints']);verify(Path('/'),fingerprints);verify(HERE,code)
    gpu=dict(name=torch.cuda.get_device_name(device),total_GiB=torch.cuda.get_device_properties(device).total_memory/2**30,
        peak_allocated_GiB=torch.cuda.max_memory_allocated(device)/2**30,
        peak_reserved_GiB=torch.cuda.max_memory_reserved(device)/2**30) if device.type=='cuda' else None
    dump(out/'runtime.json',dict(action=action,seconds_this_invocation=time.monotonic()-start,gpu=gpu,
        python=sys.version,platform=platform.platform(),torch=str(torch.__version__),
        baseline_unchanged=True,raw_source_unchanged=True,
        memory_note='PyTorch peak allocator statistics only; other processes and driver allocations excluded.'))
    summaries={name:read_json(out/name/'SUMMARY.json') for name in ('frozen','inner_controls') if (out/name/'SUMMARY.json').exists()}
    # Small top-level navigation; detailed summaries remain below the read limit individually.
    dump(out/'SUMMARY.json',dict(action=action,baseline=str(baseline),gpu=gpu,
        frozen_flags=summaries.get('frozen',{}).get('flags'),
        inner_recommendations=summaries.get('inner_controls',{}).get('recommendations'),
        next_read=['frozen/SUMMARY.json','frozen/time_paired.csv','frozen/event_spatial_paired.csv',
            'frozen/gradients.csv','inner_controls/SUMMARY.json','inner_controls/paired_against_zero_time_weight.csv'],
        interpretation='Exploratory diagnosis of already inspected A/B data; no independent test claim.'))
    (out/'READ_ME_FIRST.md').write_text('\n'.join(['# 6306 后续诊断结果','',
        '先看 SUMMARY.json。frozen 是原18个模型的固定检查点诊断；inner_controls 是仅内部数据的训练对照。',
        'diagnostic_results.zip 汇总全部诊断报告、图和 CSV 分片，不包含原始数据、模型检查点或预测数组。',
        'frozen/conditional_time.png：模型与训练时间先验、均匀先验比较；低 NLL 更好。',
        'frozen/spatial_regressions.png：全部测试事件 ~5% 面积预算下的覆盖变化。',
        'inner_controls/convergence.png：固定检查点的训练/验证损失曲线。',
        'readable_parts 中每片 CSV 小于 90 KB；阅读大文件时用这些分片。',
        '运行记录 runtime.json 包含本次 PyTorch 显存峰值。显存结果不代表完整四维输入网络的成本。',
        'A/B 只有少量事件且已查看多次；多种子稳定性不等于独立样本置信区间。']),encoding='utf-8')
    archive(out);finish(out,dict(action=action,baseline_unchanged=True))
    print('COMPLETE:',out,flush=True);return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',nargs='?',default='diagnose',choices=['diagnose','retrain','all'])
    p.add_argument('--baseline',type=Path);p.add_argument('--output',type=Path)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--batch-size',type=int,default=4,help='Frozen inference and gradient diagnostic minibatch')
    p.add_argument('--gradient-days',type=int,default=128,help='0 means all train days; otherwise stratified sample')
    p.add_argument('--epochs',type=int,default=45);p.add_argument('--train-batch',type=int,default=16)
    a=p.parse_args();require(a.batch_size>0 and a.train_batch>0 and a.epochs>0,'Batch/epochs must be positive')
    require(a.gradient_days==0 or a.gradient_days>=2,'Gradient days must be 0 or >=2')
    baseline=find_baseline(a.baseline);protocol,fingerprints=verify_baseline(baseline);ctx=prepare_context(baseline,protocol)
    out=(a.output or PROJECT/'output_6306_projection_diagnostics_v1'/('session_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))).resolve()
    require(out!=baseline and baseline not in out.parents and out not in baseline.parents,'Output must be separate from baseline')
    execute(ctx,baseline,out,protocol,fingerprints,a.action,a.device,a.batch_size,a.gradient_days,a.epochs,a.train_batch)


if __name__=='__main__':main()
