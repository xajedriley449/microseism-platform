"""从项目根目录执行：python stage06_models/run.py all"""
from pathlib import Path
import argparse,contextlib,json,os,sys,time,traceback,subprocess,zipfile
from common import load_json,atomic_json,fingerprint,source_hashes,environment

@contextlib.contextmanager
def run_lock(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    with open(directory/'run.lock','a+b') as f:
        f.seek(0);f.write(b'0');f.flush();f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:raise RuntimeError('这个输出目录正在被另一个进程使用，请勿同时启动同一实验。') from e
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def validate_config(c):
    for k in ['history_days','split_gap_days','epochs','patience','batch_size','hidden_channels','checkpoint_every_batches','cpu_threads']:
        if not isinstance(c[k],int) or c[k]<1:raise ValueError(k+'必须为正整数')
    if not c['models'] or not set(c['models'])<={'A','B','C'} or len(set(c['models']))!=len(c['models']):raise ValueError('models需为A/B/C的无重复列表')
    if not c['seeds'] or any(not isinstance(x,int) or x<0 for x in c['seeds']) or len(set(c['seeds']))!=len(c['seeds']):raise ValueError('seeds需为非负整数无重复列表')
    if any(b<=0 or b>1 for b in c['coverage_budgets']):raise ValueError('覆盖预算需处于(0,1]')
    if c['learning_rate']<=0 or c['weight_decay']<0 or c['gradient_clip']<=0:raise ValueError('训练超参数非法')

def prepare(root,cfg,run,smoke=False):
    from data import Catalog,fit_scaler,audit,AuxiliaryProvider
    cat=Catalog(root,cfg);splits=cat.target_days()
    if smoke:
        # 包含少量高能日以覆盖事件排名/案例导出的代码分支，不能用于比较性能。
        sizes={'train':12,'validation':6,'test':6}
        splits={k:sorted(set(v[:sizes[k]-2]+[d for d in v if (cat.group(d).energy_j>=1e5).any()][:2])) for k,v in splits.items()}
    identity_cfg={k:v for k,v in cfg.items() if k not in ['device','cpu_threads','keep_dense_predictions','notes']}
    fixed={'config':identity_cfg,'code_sha256':source_hashes(),'input_sha256':cat.hashes,'smoke':smoke,
       'target_dates':{k:[str(d.date()) for d in ds] for k,ds in splits.items()}}
    identity=fingerprint(fixed);p=Path(run)/'protocol.json'
    if p.exists():
        old=load_json(p)
        if old['identity']!=identity:raise ValueError('输出目录已有不同配置/源码/数据的实验。请用--output指定新目录，禁止混用结果。')
        scaler=load_json(Path(run)/'audit/scaler.json')
    else:
        scaler=fit_scaler(cat,splits['train'])
        # 先核验辅助资料，再建立不可混用的实验记录。
        aux=AuxiliaryProvider(cat);aux_audit={'kind':cfg['auxiliary'],'conditional_geology':cfg['auxiliary'] in ['G','MG']}
        if cfg['auxiliary'] in ['M','MG']:
            import pandas as pd
            frames=sorted({d-pd.Timedelta(days=k) for d in splits['train'] for k in range(1,cfg['history_days']+1)})
            usable=sum(bool(aux.mining(d)[2].any()) for d in frames)
            if not usable:raise ValueError('采动表在训练历史窗内没有任何可用位置，请检查日期、时区、来源与position_valid；不能用全缺失M开展实验。')
            aux_audit.update(training_history_frames=len(frames),mining_valid_frames=usable,mining_valid_fraction=usable/len(frames))
        atomic_json(Path(run)/'audit/auxiliary_inputs.json',aux_audit)
        atomic_json(Path(run)/'audit/scaler.json',scaler)
        audit(cat,splits,Path(run)/'audit',scaler)
        atomic_json(p,{'identity':identity,**fixed,'config':cfg,'environment':environment(),
          'smoke_selection':'各组前若干天加最早2个高能日，仅覆盖流程分支，禁止解读性能' if smoke else None})
    return cat,splits,scaler,identity

def doctor(root,cfg):
    import torch
    if tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2])<(2,1):raise RuntimeError('需要PyTorch>=2.1；请保留或安装适配本机CUDA的版本，脚本不自动修改PyTorch。')
    for name in ['numpy','pandas','sklearn','matplotlib']:__import__(name)
    from data import Catalog
    c=Catalog(root,cfg)
    if str(cfg['device']).startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('配置要求CUDA，但当前Python的PyTorch无法使用GPU。请激活env2并核对CUDA版PyTorch；流程测试可用smoke --device cpu。')
    result={**environment(),'project_root':str(root),'events':len(c.events),'shape_ZYX':list(c.shape),'device_requested':cfg['device']}
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True);return result

def selftest(run,identity):
    marker=Path(run)/'selftest_passed.json'
    if marker.exists() and load_json(marker).get('identity')==identity:return
    completed=subprocess.run([sys.executable,'-m','unittest','discover','-s',str(Path(__file__).parent),'-p','test_core.py','-v'],capture_output=True,text=True,encoding='utf-8',errors='replace',env={**os.environ,'PYTHONIOENCODING':'utf-8'})
    (Path(run)/'selftest.log').write_text(completed.stdout+'\n'+completed.stderr,encoding='utf-8')
    print(completed.stdout+completed.stderr,flush=True)
    if completed.returncode:raise RuntimeError('核心测试未通过，详见selftest.log，未启动正式训练。')
    atomic_json(marker,{'identity':identity,'passed':True})

def forecast(cat,scaler,cfg,run,identity,device,args):
    import numpy as np,pandas as pd,torch
    from data import DailyDataset,collate
    from engine import make_model,move
    from model import projections
    from common import read_checkpoint,sha
    if not args.date:raise ValueError('forecast必须明确--date YYYY-MM-DD；只使用该日之前的历史。')
    day=pd.Timestamp(args.date).normalize();h=cfg['history_days']
    if day>cat.end+pd.Timedelta(days=1) or day-pd.Timedelta(days=h)<cat.start:raise ValueError('预测日超出目录可提供完整历史窗的范围；请先补充最新数据后建立新的可追踪运行。')
    kind=args.model or load_json(Path(run)/'selection_validation_only.json')['selected_model'];seeds=[args.seed] if args.seed is not None else cfg['seeds']
    if kind not in cfg['models'] or not set(seeds)<=set(cfg['seeds']):raise ValueError('模型/种子未包含在这个实验配置内')
    b=move(collate([DailyDataset(cat,[day],scaler)[0]]),device);fields=[];sources=[]
    with torch.no_grad():
        for seed in seeds:
            job=Path(run)/f'{kind}_seed{seed}';done=load_json(job/'completed.json')
            if done['identity']!=identity or sha(job/'best.pt')!=done['best_sha256']:raise ValueError('模型身份或权重文件不符')
            saved=read_checkpoint(job/'best.pt',device);m=make_model(cat,cfg,scaler,kind,seed,device);m.load_state_dict(saved['model']);m.eval();fields.append(m(b).cpu());sources.append(done['best_sha256'])
    field=torch.stack(fields).mean(0);proj=projections(field);out=Path(run)/'forecasts'/str(day.date());out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'forecast.npz',expected_count=field[0].numpy(),occupancy_probability=-np.expm1(-field[0].numpy()),**{k:v[0].numpy() for k,v in proj.items()})
    lo=np.asarray(cat.domain['min_xyz_m']);cell=np.asarray(cat.domain['cell_xyz_m']);rows=[]
    for band in range(4):
        lam=field[0,band].numpy().reshape(-1);ids=np.argsort(-lam,kind='stable')[:max(1,int(cat.V*.05))]
        for idx in ids:
            z,y,x=np.unravel_index(int(idx),cat.shape);xyz=lo+(np.array([x,y,z])+.5)*cell
            rows.append({'band':band,'voxel_id':int(idx),'u_m':xyz[0],'v_m':xyz[1],'raw_z_m':xyz[2],'expected_count':float(lam[idx])})
    pd.DataFrame(rows).to_csv(out/'top5pct_cells.csv',index=False,encoding='utf-8-sig')
    atomic_json(out/'forecast_info.json',{'target_day':str(day.date()),'history_start':str((day-pd.Timedelta(days=h)).date()),'history_end':str((day-pd.Timedelta(days=1)).date()),
      'model':kind,'seeds':seeds,'identity':identity,'weight_sha256':sources,'expected_daily_counts':field.sum((2,3,4))[0].tolist(),
      'history_touches_catalog_terminal_day':bool(day>cat.end),'monitoring_verified':all(cat.monitoring(day-pd.Timedelta(days=k))=='valid' for k in range(1,h+1)),
      'notes':'目录结尾可能不完整；检查历史窗监测状态后才能解读。top5pct_cells仅展示，边界同分未体现唯一空间判断。','smoke':load_json(Path(run)/'protocol.json')['smoke']})
    print('预测已保存：'+str(out),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['doctor','prepare','train','evaluate','all','smoke','report','pack','forecast'])
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--config',type=Path,default=Path(__file__).with_name('config.json'))
    parser.add_argument('--output',type=Path);parser.add_argument('--device');parser.add_argument('--date');parser.add_argument('--model',choices=['A','B','C']);parser.add_argument('--seed',type=int)
    args=parser.parse_args();root=args.root.resolve();cfg=load_json(args.config);smoke=args.action=='smoke'
    if smoke:cfg.update(epochs=1,patience=1,batch_size=2,hidden_channels=4,seeds=[42],device='cpu',checkpoint_every_batches=2,auxiliary='none')
    if args.device:cfg['device']=args.device
    run=(args.output or root/'outputs'/('stage06_smoke_v1' if smoke else cfg['experiment_name'])).resolve()
    # 已存在运行的评价/预测直接读取其冻结配置，可用CPU重载GPU训练结果。
    if args.action in ['evaluate','forecast'] and (run/'protocol.json').exists():
        old=load_json(run/'protocol.json');cfg=old['config'];smoke=old['smoke']
        if args.device:cfg['device']=args.device
    validate_config(cfg)
    with run_lock(run):
        try:
            if args.action in ['report','pack']:
                from report import make_report,feedback_zip
                p=make_report(run) if args.action=='report' else feedback_zip(run);print('结果包：'+str(p));return
            info=doctor(root,cfg);atomic_json(run/'environment_last.json',info)
            if args.action=='doctor':return
            import torch
            torch.set_num_threads(cfg['cpu_threads'])
            if torch.cuda.is_available():
                torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
            cat,splits,scaler,identity=prepare(root,cfg,run,smoke);device=torch.device(cfg['device'])
            from report import make_report,feedback_zip,choose_by_validation
            if args.action=='forecast':forecast(cat,scaler,cfg,run,identity,device,args);feedback_zip(run);return
            if args.action in ['all','smoke','train']:selftest(run,identity)
            if args.action in ['all','smoke','train']:
                from engine import train_one
                for kind in cfg['models']:
                    for seed in cfg['seeds']:train_one(cat,splits,scaler,cfg,run,kind,seed,identity,device)
                choose_by_validation(run,cfg,identity)
            if args.action in ['all','smoke','evaluate']:
                from engine import predict_model,evaluate_baselines
                choose_by_validation(run,cfg,identity)
                for kind in cfg['models']:
                    for seed in cfg['seeds']:predict_model(cat,splits['test'],scaler,cfg,run,kind,seed,identity,device)
                evaluate_baselines(cat,splits,scaler,cfg,run,identity)
            p=make_report(run);atomic_json(run/'last_action.json',{'action':args.action,'success':True,'identity':identity})
            (run/'failure.txt').unlink(missing_ok=True);p=feedback_zip(run)
            print('\n完成。报告：'+str(run/'report.html')+'\n回传结果包：'+str(p),flush=True)
        except BaseException:
            detail=traceback.format_exc();(run/'failure.txt').write_text(detail,encoding='utf-8')
            try:
                dst=run.parent/(run.name+'_feedback.zip')
                with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as z:
                    for p in run.rglob('*'):
                        if p.is_file() and p.suffix in ['.json','.csv','.txt','.log','.md'] and p.stat().st_size<25*2**20:z.write(p,Path(run.name)/p.relative_to(run))
                print('未完成；已生成诊断结果包：'+str(dst),file=sys.stderr,flush=True)
            except Exception:pass
            raise

if __name__=='__main__':main()
