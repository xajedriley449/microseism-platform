"""公平训练A/B/C，先冻结验证选择与报警阈值，再评估测试。"""
from pathlib import Path
from types import SimpleNamespace
import time,json
import numpy as np
import pandas as pd
import torch
from common import load_json,atomic_json,fingerprint,source_hashes,sha,read_checkpoint,environment
from data import Catalog,DailyDataset,fit_scaler
from engine import make_model,move,loader
from core08 import train_one08,select_architecture,forward_with_rate,check_completed,SELECTORS
from metrics08 import evaluate_predictions08
from operating08 import select_threshold
from rate_models import RecentKDE
from rendering import color_limits,render_gallery

class Context:
    def __init__(self,root,source,out,opts,smoke=False):
        self.root=root;self.source=source;self.out=out;self.opts=opts;self.smoke=smoke
        parent=load_json(source/'protocol.json')
        if parent['smoke'] and not smoke:raise ValueError('正式运行必须使用正式Stage06协议')
        if parent['code_sha256']!=source_hashes():raise ValueError('Stage06源码与原协议不同；恢复原源码后再运行')
        self.cfg={**parent['config'],**{k:opts[k] for k in ['models','seeds','epochs','min_epochs','patience','min_delta','device','cpu_threads']}}
        if self.cfg['auxiliary']!='none':raise ValueError('本轮为无辅助变量基础编码器比较')
        self.cat=Catalog(root,self.cfg)
        if self.cat.hashes!=parent['input_sha256']:raise ValueError('事件/域/监测输入与Stage06不一致')
        actual=self.cat.target_days();self.splits={k:[pd.Timestamp(d) for d in v] for k,v in parent['target_dates'].items()}
        for k,ds in self.splits.items():
            if not ds or ds!=sorted(set(ds)) or not set(ds)<=set(actual[k]):raise ValueError('日期分组异常')
            if not parent['smoke'] and ds!=actual[k]:raise ValueError('正式日期与原协议不一致')
        self.scaler=load_json(source/'audit/scaler.json')
        if smoke:
            self.cfg.update(models=['A','B','C'],seeds=[42],epochs=2,min_epochs=1,patience=1,batch_size=2,hidden_channels=4,checkpoint_every_batches=3)
            for k,n in [('train',12),('validation',6),('test',6)]:
                ds=self.splits[k];high=[d for d in ds if (self.cat.group(d).band==3).any()][:2]
                self.splits[k]=sorted(set(high+ds[:max(0,n-len(high))]))
            self.scaler=fit_scaler(self.cat,self.splits['train'])
        if (np.asarray(self.scaler['mean_daily_counts'])<0).any():raise ValueError('训练尺度非法')
        if not any((self.cat.group(d).band==3).any() for d in self.splits['validation']):raise ValueError('验证期没有高能事件')
        self.device=torch.device(self.cfg['device'])
        if self.device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('未检测到CUDA；在env2运行，或显式 --device cpu')
        torch.set_num_threads(self.cfg['cpu_threads']);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        fixed={'parent_identity':parent['identity'],'source_protocol_sha256':sha(source/'protocol.json'),
          'scaler_source_sha256':sha(source/'audit/scaler.json'),'input_sha256':self.cat.hashes,
          'code_sha256':{p.name:sha(p) for p in sorted(Path(__file__).parent.glob('*.py'))},
          'dependencies_sha256':{n:sha(root/'stage07_refinement'/n) for n in ['rate_models.py','rendering.py','workflow.py']},
          'reference_outline_sha256':sha(root/'stage05_domain/outputs/engineering_reference_vertices.csv') if (root/'stage05_domain/outputs/engineering_reference_vertices.csv').exists() else None,
          'options':{k:v for k,v in opts.items() if k not in ['device','cpu_threads','source_run']},'smoke':smoke,
          'training_config':{k:v for k,v in self.cfg.items() if k not in ['device','cpu_threads']},
          'target_dates':{k:[str(d.date()) for d in v] for k,v in self.splits.items()}}
        self.identity=fingerprint(fixed)
        if (out/'protocol.json').exists() and load_json(out/'protocol.json')['identity']!=self.identity:raise ValueError('目录中已有不同实验；用 --output 指定新目录')
        atomic_json(out/'protocol.json',{'identity':self.identity,**fixed,'environment':environment(),
          'evaluation_status':'沿用已经查看过的测试期，属于开发迭代，非新的盲测。',
          'headline_metrics':['Precision','Recall','F1','TP','FP','FN','coverage_0.01','coverage_0.025','coverage_0.05','count_MAE','count_RMSE'],
          'AP_pass_threshold':None,'threshold_rule':'每个已选权重在验证集最大化日级F1，同分优先更高阈值；再冻结到测试。',
          'selection_rule':'高能联合NLL用于主权重选择，总体原损失为对照；均非AP门槛；两权重来自同一次训练。'})
        atomic_json(out/'scaler.json',self.scaler)

    def job(self,kind,seed):return self.out/'models'/f'{kind}_seed{seed}'

    @torch.no_grad()
    def prediction(self,kind,seed,selector,split):
        job=self.job(kind,seed);done=check_completed(job,self.identity,kind,seed);weight=job/f'best_{selector}.pt'
        days=self.splits[split];out=self.out/'evaluations'/f'{kind}_seed{seed}_{selector}'/split;out.mkdir(parents=True,exist_ok=True)
        pf=out/'predictions.npy';rf=out/'rates.npy';marker=out/'prediction_complete.json'
        key={'identity':self.identity,'weight_sha256':done['best_sha256'][selector],'dates':[str(d.date()) for d in days]}
        if pf.exists() and rf.exists() and marker.exists() and load_json(marker)==key:return pf,rf
        marker.unlink(missing_ok=True)
        m=make_model(self.cat,self.cfg,self.scaler,kind,seed,self.device);saved=read_checkpoint(weight,self.device)
        if saved['identity']!=self.identity or saved['selector']!=selector:raise ValueError('权重身份错误')
        m.load_state_dict(saved['model']);m.eval();tick=time.perf_counter()
        p=np.lib.format.open_memmap(pf,mode='w+',dtype=np.float32,shape=(len(days),4,self.cat.V));rates=[];i=0
        for batch in loader(DailyDataset(self.cat,days,self.scaler),self.cfg['batch_size']):
            lam,mu=forward_with_rate(m,move(batch,self.device));a=lam.flatten(2).cpu().numpy();p[i:i+len(a)]=a;i+=len(a);rates.append(mu.double().cpu().numpy())
        p.flush();del p,m
        np.save(rf,np.concatenate(rates));atomic_json(out/'inference.json',{'ms_per_day':1000*(time.perf_counter()-tick)/len(days),'includes_input_loading':True})
        atomic_json(marker,key);return pf,rf

    def thresholds(self,rf):
        rates=np.load(rf);truth=np.stack([self.cat.target(d).sum((1,2,3)) for d in self.splits['validation']])
        return [select_threshold(truth[:,c],rates[:,c]) for c in range(4)]

    def cleanup(self,pfile):
        if not self.opts['keep_dense_predictions']:pfile.unlink(missing_ok=True)

    def kde_prediction(self,kde,selection,split):
        days=self.splits[split];out=self.out/'evaluations'/'recent_kde'/split;out.mkdir(parents=True,exist_ok=True)
        pf=out/'predictions.npy';rf=out/'rates.npy';p=np.lib.format.open_memmap(pf,mode='w+',dtype=np.float32,shape=(len(days),4,self.cat.V));rates=[]
        for i,d in enumerate(days):
            raw=kde.raw(d);_,recent=kde.count.one(d);mu=np.maximum((recent+kde.mean)/8,1e-9);rates.append(mu)
            p[i]=np.stack([kde.density(raw,c,selection['sigma_m_by_band'][c]).ravel()*mu[c] for c in range(4)])
        p.flush();del p;np.save(rf,np.stack(rates));return pf,rf

    def evaluate(self,pf,rf,thresholds,metadata):
        key={'identity':self.identity,'thresholds':thresholds,'metadata':metadata};mark=pf.parent/'evaluation_complete.json'
        if mark.exists() and load_json(mark)==key and (pf.parent/'metrics.csv').exists():return
        evaluate_predictions08(self.cat,self.splits['test'],pf,rf,pf.parent,self.cfg,metadata,thresholds)
        atomic_json(mark,key)

    def execute(self):
        for kind in self.cfg['models']:
            for seed in self.cfg['seeds']:train_one08(self.cat,self.splits,self.scaler,self.cfg,self.out,kind,seed,self.identity,self.device)
        if (self.out/'completed.json').exists():
            required=[self.out/'selection_frozen_before_test.json',self.out/'evaluations/recent_kde/test/metrics.csv']
            for kind in self.cfg['models']:
                for seed in self.cfg['seeds']:
                    for sel in SELECTORS:
                        e=self.out/'evaluations'/f'{kind}_seed{seed}_{sel}'/'test'
                        required.extend([e/'metrics.csv',e/'daily_metrics.csv',e/'rates.npy',e/'event_ranks.csv'])
                gp=self.out/'visuals'/kind/'gallery_manifest.json';required.append(gp)
                if gp.exists():
                    required.extend([gp.parent/'gallery.html',gp.parent/'review_gallery.html'])
                    for e in load_json(gp)['entries']:
                        required.extend(gp.parent/e[k] for k in (['daily','bands','voxels'] if e['key'] else ['daily']))
                        if e['key']:required.append(gp.parent/'cases'/f"{e['day']}.npz")
            if all(p.exists() for p in required):
                print('训练、指标与图像已齐全；仅重新整理报告。',flush=True);return
        jobs=[self.job(k,s) for k in self.cfg['models'] for s in self.cfg['seeds']]
        selected=select_architecture(jobs,self.identity)
        thresholds={};limits=[]
        for kind in self.cfg['models']:
            for seed in self.cfg['seeds']:
                for selector in SELECTORS:
                    pf,rf=self.prediction(kind,seed,selector,'validation');key=f'{kind}_seed{seed}_{selector}';thresholds[key]=self.thresholds(rf)
                    if selector=='high' and seed==selected['visual_seed_by_model'][kind]:limits.append(color_limits(pf,self.cat))
                    self.cleanup(pf)
        cv=np.max([x['count_vmax'] for x in limits],axis=0)
        common={'count_vmax':cv.tolist(),'probability_vmax':(-np.expm1(-cv[3])).tolist(),'spatial_q_vmax':max(x['spatial_q_vmax'] for x in limits),
          'fit':'各编码器展示种子的验证期色标上界取最大值，三编码器共用固定色标，测试不参与。'}
        kde=RecentKDE(self.cat,self.splits['train']);ks=kde.select(self.splits['validation'],self.opts['kde_sigma_m_candidates'])
        pf,rf=self.kde_prediction(kde,ks,'validation');thresholds['recent_kde']=self.thresholds(rf);self.cleanup(pf)
        freeze={'identity':self.identity,'architecture':selected,'thresholds':thresholds,'color_limits':common,'kde':ks,'test_used_for_selection':False}
        fpath=self.out/'selection_frozen_before_test.json'
        if fpath.exists() and load_json(fpath)!=freeze:raise ValueError('重复运行的验证选择不同，拒绝覆盖已冻结阈值')
        atomic_json(fpath,freeze)
        for kind in self.cfg['models']:
            for seed in self.cfg['seeds']:
                for selector in SELECTORS:
                    key=f'{kind}_seed{seed}_{selector}';pf,rf=self.prediction(kind,seed,selector,'test')
                    self.evaluate(pf,rf,thresholds[key],{'model':kind,'seed':seed,'selector':selector,'split':'test'})
                    if selector=='high' and seed==selected['visual_seed_by_model'][kind]:
                        dest=self.out/'visuals'/kind;dest.mkdir(parents=True,exist_ok=True)
                        ctx=SimpleNamespace(root=self.root,out=dest,cat=self.cat,smoke=self.smoke,identity=self.identity,
                          opts={**self.opts,'render_every_test_day':kind==selected['choices']['high']['model']})
                        render_gallery(ctx,self.splits['test'],pf,common,kind+' high-validation selection',seed)
                        (dest/'report.html').write_text('<meta charset="utf-8"><a href="../../report.html">返回Stage08结果汇总</a>',encoding='utf-8')
                    self.cleanup(pf)
        pf,rf=self.kde_prediction(kde,ks,'test');self.evaluate(pf,rf,thresholds['recent_kde'],{'model':'recent_kde','seed':-1,'selector':'baseline','split':'test'});self.cleanup(pf)
        atomic_json(self.out/'completed.json',{'identity':self.identity,'success':True,'smoke':self.smoke})
