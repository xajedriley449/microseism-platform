"""冻结 Stage06 协议，续训 B；训练拟合、验证选择、测试评价分别执行。"""
from pathlib import Path
import json,os,time,contextlib,shutil
import numpy as np
import pandas as pd
import torch
from common import load_json,atomic_json,fingerprint,source_hashes,sha,read_checkpoint,save_checkpoint,environment
from data import Catalog,DailyDataset
from engine import train_one,make_model,move,loader
from metrics import evaluate_predictions,safe_ap
from rate_models import HistoryFeatures,select_rate_pack,predict_rates,replace_rates,RecentKDE

@contextlib.contextmanager
def lock_run(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'run.lock').open('a+b') as f:
        f.seek(0);f.write(b'0');f.flush();f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:raise RuntimeError('同一输出目录已有运行进程，请勿重复启动。') from e
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f.fileno(),fcntl.LOCK_UN)

def check_checkpoint(job,parent_identity,seed):
    done=load_json(job/'completed.json')
    if done['identity']!=parent_identity or done['model']!='B' or done['seed']!=seed or sha(job/'best.pt')!=done['best_sha256']:
        raise ValueError(f'来源模型身份/权重不符：{job}')
    hashes={}
    for name in ['last.pt','best.pt']:
        saved=read_checkpoint(job/name)
        if saved['identity']!=parent_identity or saved['kind']!='B' or saved['seed']!=seed:raise ValueError(f'来源断点身份不符：{job/name}')
        hashes[name]=sha(job/name)
        if name=='last.pt' and (saved['state']['epoch']!=done['epochs_completed'] or saved['state']['next_batch']!=0):
            raise ValueError('来源训练尚未完整结束，先完成 Stage06 再续训。')
    return done,hashes

def import_checkpoint(source,dest,identity,parent_identity,seed):
    done,hashes=check_checkpoint(source,parent_identity,seed)
    if (dest/'lineage.json').exists():
        old=load_json(dest/'lineage.json')
        if old['identity']!=identity or old['source_sha256']!=hashes:raise ValueError('续训来源变化，拒绝混用')
        return old
    if (dest/'last.pt').exists() or (dest/'best.pt').exists():
        # 无 lineage 的半成品只可能是上一次复制中断；来源核验后重新复制。
        if (dest/'completed.json').exists():raise ValueError('已完成模型缺少来源记录')
    dest.mkdir(parents=True,exist_ok=True)
    for name in ['last.pt','best.pt']:
        saved=read_checkpoint(source/name);saved['identity']=identity
        saved['parent_identity']=parent_identity;save_checkpoint(dest/name,saved)
    lineage={'identity':identity,'parent_identity':parent_identity,'seed':seed,'source_sha256':hashes,
      'source_epochs':done['epochs_completed'],'inherited_training_seconds':done['training_seconds_excluding_validation'],
      'optimizer_and_rng_preserved':True,'source_unchanged':all(sha(source/n)==h for n,h in hashes.items())}
    atomic_json(dest/'lineage.json',lineage);return lineage

class Context:
    def __init__(self,root,source,out,cfg,preview=False,allow_smoke=False):
        self.root=root;self.source=source;self.out=out;self.opts=cfg;self.preview=preview
        parent=load_json(source/'protocol.json');self.parent=parent;self.smoke=bool(parent['smoke'])
        if self.smoke and not allow_smoke:raise ValueError('来源是流程测试。正式运行拒绝读取 smoke 模型；流程检查用 --allow-smoke。')
        if parent['code_sha256']!=source_hashes():raise ValueError('Stage06 源码与已训练模型协议不一致。请恢复原源码，不能静默混用。')
        self.cfg={**parent['config'],'device':cfg['device'],'cpu_threads':cfg['cpu_threads']}
        if self.cfg['auxiliary']!='none':raise ValueError('本轮只比较基础模型；需要无辅助变量的 Stage06 来源。')
        self.cat=Catalog(root,self.cfg)
        if self.cat.hashes!=parent['input_sha256']:raise ValueError('事件、网格或监测表已改变，不能续训到原实验。')
        self.splits={k:[pd.Timestamp(d) for d in v] for k,v in parent['target_dates'].items()}
        actual=self.cat.target_days()
        for k,ds in self.splits.items():
            if not ds or ds!=sorted(set(ds)) or not set(ds)<=set(actual[k]):raise ValueError('来源日期协议非法')
            if not self.smoke and ds!=actual[k]:raise ValueError('来源与当前日期分组不一致')
        self.scaler=load_json(source/'audit/scaler.json');self.seeds=self.cfg['seeds']
        if 'B' not in self.cfg['models']:raise ValueError('来源没有 B 模型')
        parents={};self.parent_done={}
        for seed in self.seeds:
            done,hashes=check_checkpoint(source/f'B_seed{seed}',parent['identity'],seed)
            self.parent_done[seed]=done;parents[str(seed)]=hashes
        if not preview:
            if cfg['max_total_epochs']<=max(d['epochs_completed'] for d in self.parent_done.values()):raise ValueError('max_total_epochs 必须大于来源已训练轮数')
            self.cfg.update(epochs=cfg['max_total_epochs'],patience=cfg['patience'])
        fixed={'parent_identity':parent['identity'],'parent_weights':parents,'source_protocol_sha256':sha(source/'protocol.json'),
          'scaler_sha256':sha(source/'audit/scaler.json'),'stage07_code':{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
          'options':{k:v for k,v in cfg.items() if k not in ['device','cpu_threads','source_run']},'mode':'preview' if preview else 'refinement',
          'reference_outline_sha256':sha(root/'stage05_domain/outputs/engineering_reference_vertices.csv') if (root/'stage05_domain/outputs/engineering_reference_vertices.csv').exists() else None}
        self.identity=fingerprint(fixed);old=out/'protocol.json'
        if old.exists() and load_json(old)['identity']!=self.identity:raise ValueError('输出目录已有不同配置/来源/源码，请用 --output 指定新目录。')
        self.device=torch.device(cfg['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('未检测到可用CUDA，请在env2内运行。仅流程测试或出图可用 --device cpu。')
        torch.set_num_threads(cfg['cpu_threads'])
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        atomic_json(old,{'identity':self.identity,**fixed,'smoke':self.smoke,'target_dates':parent['target_dates'],
          'parent_config':parent['config'],'training_config':self.cfg,'environment':environment(),
          'evaluation_status':'原测试集已在上一轮查看；本轮为开发迭代，不能当作新的盲测确认。'})
        atomic_json(out/'environment_last.json',environment())
        (out/'reference').mkdir(exist_ok=True)
        # 小型冻结参照；不复制原权重或修改来源。
        for kind in ['A','B','C']:
            for seed in self.seeds:
                src=source/f'{kind}_seed{seed}'
                dst=out/'reference'/f'{kind}_seed{seed}'
                for name in ['completed.json','training_history.csv','test/metrics.csv','test/daily_metrics.csv','test/event_ranks.csv']:
                    p=src/name
                    if p.exists():(dst/name).parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst/name)
        self.features=HistoryFeatures(self.cat)

    def train(self):
        for seed in self.seeds:
            job=self.out/'continued'/f'B_seed{seed}'
            import_checkpoint(self.source/f'B_seed{seed}',job,self.identity,self.parent['identity'],seed)
            train_one(self.cat,self.splits,self.scaler,self.cfg,self.out/'continued','B',seed,self.identity,self.device)

    def select_seed(self):
        jobs={s:self.source/f'B_seed{s}' if self.preview else self.out/'continued'/f'B_seed{s}' for s in self.seeds}
        seed=min(self.seeds,key=lambda s:load_json(jobs[s]/'completed.json')['best_validation_loss'])
        atomic_json(self.out/'visual_seed.json',{'seed':seed,'selection':'最小验证损失；所有种子仍分别评价，出图不代表种子平均。'})
        return seed

    @torch.no_grad()
    def prediction(self,seed,split,original=False):
        variant='B_original' if original else 'B_long';job=self.source/f'B_seed{seed}' if original else self.out/'continued'/f'B_seed{seed}'
        expected=self.parent['identity'] if original else self.identity
        done=load_json(job/'completed.json');weight=sha(job/'best.pt')
        if done['identity']!=expected or weight!=done['best_sha256']:raise ValueError('预测权重身份校验失败')
        days=self.splits[split];out=self.out/'evaluations'/f'{variant}_seed{seed}'/split;out.mkdir(parents=True,exist_ok=True)
        pfile=out/'predictions.npy';key={'identity':self.identity,'weight':weight,'days':[str(d.date()) for d in days]}
        if pfile.exists() and (out/'prediction_complete.json').exists() and load_json(out/'prediction_complete.json')==key:
            return pfile
        model=make_model(self.cat,self.cfg,self.scaler,'B',seed,self.device);model.load_state_dict(read_checkpoint(job/'best.pt',self.device)['model']);model.eval()
        p=np.lib.format.open_memmap(pfile,mode='w+',dtype=np.float32,shape=(len(days),4,self.cat.V));offset=0;start=time.perf_counter()
        for batch in loader(DailyDataset(self.cat,days,self.scaler),self.cfg['batch_size']):
            lam=model(move(batch,self.device)).flatten(2).cpu().numpy();p[offset:offset+len(lam)]=lam;offset+=len(lam)
        p.flush();del p,model
        atomic_json(out/'inference.json',{'ms_per_day':(time.perf_counter()-start)*1000/len(days),'includes_loading_input':True})
        atomic_json(out/'prediction_complete.json',key);return pfile

    def evaluate(self,pfile,variant,seed,split):
        out=pfile.parent;marker=out/'evaluation_complete.json'
        if marker.exists() and load_json(marker)['identity']==self.identity:return
        n=self.parent_done[seed]['parameters'] if seed in self.parent_done else 0
        evaluate_predictions(self.cat,self.splits[split],pfile,out,self.cfg,{'model':variant,'seed':seed,'split':split,'parameters':n,'inference_ms_per_day':None})
        atomic_json(marker,{'identity':self.identity})

    def adjusted(self,pfile,seed,split,pack):
        out=self.out/'evaluations'/f'B_rate_seed{seed}'/split;out.mkdir(parents=True,exist_ok=True);dst=out/'predictions.npy'
        marker=out/'prediction_complete.json';key={'identity':self.identity,'rate_pack':fingerprint(pack)}
        if dst.exists() and marker.exists() and load_json(marker)==key:return dst
        base=np.load(pfile,mmap_mode='r');totals=np.asarray([row.sum(-1,dtype=np.float64) for row in base]);rates=predict_rates(pack,self.features,self.splits[split],totals)
        p=np.lib.format.open_memmap(dst,mode='w+',dtype=np.float32,shape=base.shape)
        for i in range(len(base)):p[i]=replace_rates(base[i],rates[i])
        p.flush();del p,base;atomic_json(marker,key);return dst

    def cleanup(self,*paths):
        if not self.opts['keep_dense_predictions']:
            for p in paths:Path(p).unlink(missing_ok=True)

    def execute(self):
        from rendering import color_limits,render_gallery
        completed=self.out/'completed.json';manifest=self.out/'gallery_manifest.json'
        if completed.exists() and manifest.exists() and load_json(completed)['identity']==self.identity:
            entries=load_json(manifest)['entries']
            expected=[self.out/e[k] for e in entries for k in (['daily','bands','voxels'] if e['key'] else ['daily'])]
            expected += [self.out/'cases'/f'{e["day"]}.npz' for e in entries if e['key']]
            expected += [self.out/'gallery.html',self.out/'review_gallery.html']
            if expected and all(p.exists() for p in expected):
                print('本轮已完成，图像齐全；保留模型和评价，仅重新整理报告与回传包。',flush=True);return
        if not self.preview:self.train()
        seed=self.select_seed();days=self.splits['test']
        if self.preview:
            valid=self.prediction(seed,'validation',True);limits=color_limits(valid,self.cat)
            test=self.prediction(seed,'test',True);self.evaluate(test,'B_original',seed,'test')
            render_gallery(self,days,test,limits,'B_original',seed)
            self.cleanup(valid,test);return
        # 所有验证预测先产生；计数选择与色标冻结后才评价测试。
        validpaths={s:self.prediction(s,'validation') for s in self.seeds}
        rates=[]
        for s,p in validpaths.items():
            self.evaluate(p,'B_long',s,'validation')
            with_array=np.load(p,mmap_mode='r');rates.append(np.asarray([r.sum(-1,dtype=np.float64) for r in with_array]));del with_array
        packpath=self.out/'rate_selection.json'
        if packpath.exists():pack=load_json(packpath)
        else:
            pack=select_rate_pack(self.features,self.splits['train'],self.splits['validation'],rates,self.opts['glm_alphas']);atomic_json(packpath,pack)
        adjusted_valid=self.adjusted(validpaths[seed],seed,'validation',pack)
        self.evaluate(adjusted_valid,'B_rate',seed,'validation')
        limits=color_limits(adjusted_valid,self.cat);atomic_json(self.out/'plot_color_limits.json',limits)
        kde=RecentKDE(self.cat,self.splits['train']);kp=self.out/'kde_selection.json'
        if kp.exists():ks=load_json(kp)
        else:
            print('用验证集选择历史活动参照的平滑尺度…',flush=True)
            ks=kde.select(self.splits['validation'],self.opts['kde_sigma_m_candidates']);atomic_json(kp,ks)
        self.cleanup(*validpaths.values(),adjusted_valid)
        atomic_json(self.out/'selection_frozen_before_test.json',{'identity':self.identity,'rate_sha256':sha(packpath),'kde_sha256':sha(kp),'visual_seed':seed,'selection_uses_test':False})
        for s in self.seeds:
            base=self.prediction(s,'test');self.evaluate(base,'B_long',s,'test')
            adj=self.adjusted(base,s,'test',pack);self.evaluate(adj,'B_rate',s,'test')
            if s==seed:render_gallery(self,days,adj,limits,'B_rate',seed)
            self.cleanup(base,adj)
        out=self.out/'evaluations'/'recent_kde'/'test';out.mkdir(parents=True,exist_ok=True)
        if not (out/'evaluation_complete.json').exists():
            dst=out/'predictions.npy';p=np.lib.format.open_memmap(dst,mode='w+',dtype=np.float32,shape=(len(days),4,self.cat.V))
            for i,d in enumerate(days):p[i]=kde.predict(d,ks).reshape(4,-1)
            p.flush();del p;self.evaluate(dst,'recent_kde',-1,'test');self.cleanup(dst)
        _,past=self.features.matrix(days);truth=self.features.labels(days)
        atomic_json(self.out/'daily_activity_reference.json',{'score':'past7 all-energy observed event count','HE_day_AP':safe_ap(truth[:,3],past.sum(1)),
            'notes':'这是排序分数，不是发生概率；不计算Brier。'})
