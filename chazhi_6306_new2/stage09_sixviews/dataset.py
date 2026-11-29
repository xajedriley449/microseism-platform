"""复用Stage08目录、划分和尺度；逐日缓存，不重复构造滑动窗，不加载事件分支。"""
from pathlib import Path
import gc, math, shutil
import numpy as np
import pandas as pd
import torch
from .utils import *

EXPECTED_SOURCE={
 'model.py':'e020aa2c1e31322be48aabd6fa0ebfec7c0bcc2314338bc65b953390bd82c27c',
 'data.py':'732e591a34186265aef135633b5921f4648edc8a1f4ffb31a42613ecd8c611d2',
 'common.py':'d23d14974ab0d459579ab1597a3929dbc07cbda296622642ccad5f5c7726e950'}

def six_targets(g,shape,bins=4):
    Z,Y,X=shape
    result={k:np.zeros((4,*s),np.float32) for k,s in
            zip(VIEWS,[(Y,X),(Z,X),(Z,Y),(bins,X),(bins,Y),(bins,Z)])}
    if not len(g):return result
    stamp=g.timestamp
    seconds=stamp.dt.hour*3600+stamp.dt.minute*60+stamp.dt.second+stamp.dt.microsecond/1e6
    t=np.floor(seconds.to_numpy()/(86400/bins)).astype(np.int64)
    if np.any((t<0)|(t>=bins)):raise ValueError('非法日内时间')
    c=g.band.to_numpy(int);x=g.ix_new.to_numpy(int);y=g.iy_new.to_numpy(int);z=g.iz_new.to_numpy(int)
    for k,(a,b) in zip(VIEWS,[(y,x),(z,x),(z,y),(t,x),(t,y),(t,z)]):np.add.at(result[k],(c,a,b),1)
    return result

class Context:
    def __init__(self,root,out,cfg,smoke=False):
        from data import Catalog
        self.root=Path(root).resolve();self.out=Path(out).resolve();self.cfg=cfg;self.smoke=smoke
        source=self.root/cfg['source_run'];parent=read_json(source/'protocol.json')
        if parent['smoke']:raise ValueError('Stage08来源不能是smoke结果')
        for name,h in EXPECTED_SOURCE.items():
            if sha(self.root/'stage06_models'/name)!=h:raise ValueError(f'Stage06 {name}与已核对版本不同；拒绝静默改变基础网络/数据规则。')
        selection=read_json(source/'selection_frozen_before_test.json')
        if selection['identity']!=parent['identity'] or selection['architecture']['choices']['high']['model']!='A':raise ValueError('Stage08高能规则未选择A，或协议身份不一致')
        data_cfg=dict(parent['training_config'])
        if data_cfg['auxiliary']!='none' or data_cfg['history_days']!=7:raise ValueError('本轮要求无辅助变量、7日历史')
        self.cat=Catalog(self.root,data_cfg)
        if self.cat.hashes!=parent['input_sha256']:raise ValueError('源数据/研究域/监测文件与Stage08不一致')
        self.scaler=read_json(source/'scaler.json')
        if sha(source/'scaler.json')!=parent['scaler_source_sha256']:raise ValueError('尺度文件与Stage08不一致')
        actual=self.cat.target_days()
        self.splits={k:[pd.Timestamp(d) for d in ds] for k,ds in parent['target_dates'].items()}
        if self.splits!=actual:raise ValueError('日期分组与Stage08不一致')
        raw=pd.read_csv(self.cat.paths['events'],usecols=['timestamp'])['timestamp'].astype(str)
        if not raw.str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all():raise ValueError('源timestamp必须带时区；不允许把无时区时刻默认为UTC。')
        if cfg['time_bins']!=4:raise ValueError('本版协议固定四个6小时时段')
        if cfg['effective_batch']<1 or any(cfg['effective_batch']%b for b in cfg['microbatch_candidates']):raise ValueError('microbatch必须整除effective_batch')
        if smoke:
            for k,n in [('train',16),('validation',8),('test',12)]:
                high=[d for d in self.splits[k] if (self.cat.group(d).band==3).any()][:2]
                self.splits[k]=sorted(set(self.splits[k][:n-len(high)]+high))
        self.shape=self.cat.shape;self.h=4 if smoke else data_cfg['hidden_channels']
        self.means=np.asarray(self.scaler['mean_daily_counts'],np.float32)
        self.calendar=list(self.cat.calendar);self.day_index={d:i for i,d in enumerate(self.calendar)}
        self.indices={k:np.asarray([self.day_index[d] for d in ds],np.int64) for k,ds in self.splits.items()}
        self.prior=np.full((4,cfg['time_bins']),cfg['prior_pseudocount'],np.float64)
        for d in self.splits['train']:
            a=six_targets(self.cat.group(d),self.shape,cfg['time_bins'])['TX']
            self.prior+=a.sum(-1)
        self.prior=(self.prior/self.prior.sum(1,keepdims=True)).astype(np.float32)
        fixed={'parent_identity':parent['identity'],'parent_protocol_sha256':sha(source/'protocol.json'),
          'input_sha256':self.cat.hashes,'source_sha256':EXPECTED_SOURCE,'config':cfg,'smoke':smoke,
          'code_sha256':{p.name:sha(p) for p in sorted(PACKAGE.glob('*.py'))},
          'target_dates':{k:[str(d.date()) for d in ds] for k,ds in self.splits.items()},
          'scaler':self.scaler,'time_prior':self.prior.tolist(),'hidden_channels':self.h}
        self.out.mkdir(parents=True,exist_ok=True)
        protocol=self.out/'protocol.json'
        from .compatibility import resume_identity
        self.identity=resume_identity(fixed,protocol)
        if not protocol.exists():write_json(protocol,{'identity':self.identity,**fixed,'environment':environment(),
          'target':'直接六投影计数；T为北京时间[00,06),[06,12),[12,18),[18,24)',
          'selection':'验证六图高能平均泊松NLL（复合评分，非4D联合似然）；P3用固定训练期时间比例补全',
          'scope':'沿用开发测试期；地质高程/工程边界/监测有效性待独立核实；非新的盲测',
          'inputs':'过去7日逐日计数与能量，未输入日内小时；权重端到端重新训练',
          'consistency':'所有头共享每能级日总量；P6C额外软约束公共1D边缘，不保证存在共同4D分布'})

    def prepare(self):
        cache=self.out/'cache';marker=cache/'complete.json'
        files=['grid','global','flags',*VIEWS]
        if marker.exists() and read_json(marker).get('identity')==self.identity and all((cache/(k+'.npy')).exists() for k in files):return
        cache.mkdir(exist_ok=True);marker.unlink(missing_ok=True)
        D=len(self.calendar);Z,Y,X=self.shape;T=self.cfg['time_bins']
        shapes={'grid':(D,8,Z,Y,X),'global':(D,8),'flags':(D,3)}
        shapes.update({k:(D,4,*s) for k,s in zip(VIEWS,[(Y,X),(Z,X),(Z,Y),(T,X),(T,Y),(T,Z)])})
        required=sum(math.prod(s)*4 for s in shapes.values())
        if shutil.disk_usage(cache).free<required*1.2:raise RuntimeError('磁盘空间不足以建立逐日缓存')
        maps={k:np.lib.format.open_memmap(cache/(k+'.npy'),mode='w+',dtype=np.float32,shape=s) for k,s in shapes.items()}
        lineage=[];counts={k:np.zeros(4,dtype=np.int64) for k in self.splits}
        split_by_day={d:k for k,ds in self.splits.items() for d in ds}
        for i,d in enumerate(self.calendar):
            raw=self.cat.raw_grid(d);status=self.cat.monitoring(d)
            maps['grid'][i]=np.log1p(raw)/np.asarray(self.scaler['grid_log_scale'],np.float32)[:,None,None,None]
            maps['global'][i]=np.log1p(raw.sum((1,2,3),dtype=np.float64))/self.scaler['global_log_scale']
            maps['flags'][i]=[self.cat.catalog_counts.get(d,0)>0,status=='valid',status!='unknown']
            g=self.cat.group(d) if status!='invalid' else self.cat.empty
            targets=six_targets(g,self.shape,T)
            for k,a in targets.items():maps[k][i]=a
            truth=raw[:4].sum((1,2,3))
            if any(not np.array_equal(a.sum((1,2)),truth) for a in targets.values()):raise AssertionError('六图计数不守恒')
            for k,axis in [('XY',1),('XZ',2),('YZ',3)]:
                if not np.array_equal(targets[k],raw[:4].sum(axis)):raise AssertionError('三维与二维标签不一致')
            if d in split_by_day:
                s=split_by_day[d];counts[s]+=truth.astype(np.int64)
                lineage.append({'split':s,'target_day':str(d.date()),'history_start':str((d-pd.Timedelta(days=7)).date()),
                  'history_end':str((d-pd.Timedelta(days=1)).date()),'monitoring':status,'record_present':bool(self.cat.catalog_counts.get(d,0)>0),
                  **{f'count_band{c}':int(truth[c]) for c in range(4)}})
            if i%200==0:print(f'缓存逐日数据 {i+1}/{D}',flush=True)
        for a in maps.values():a.flush()
        del maps;gc.collect()
        pd.DataFrame(lineage).to_csv(self.out/'sample_lineage.csv',index=False,encoding='utf-8-sig')
        e=self.cat.events.copy();e['time_bin']=e.timestamp.dt.hour//6
        e.to_csv(self.out/'event_lineage.csv',index=False,encoding='utf-8-sig')
        write_json(self.out/'data_audit.json',{'identity':self.identity,'days':{k:len(ds) for k,ds in self.splits.items()},
          'counts':{k:v.tolist() for k,v in counts.items()},'cache_bytes':required,'label_conservation':True,
          'domain_volume_m3':math.prod(int(n) for n in self.shape)*math.prod(self.cat.domain['cell_xyz_m']),
          'outside_events':int((~e.inside).sum()),'outside_high_events':int(((~e.inside)&(e.band==3)).sum()),
          'time_prior_fit_split':'train','time_prior':self.prior.tolist(),'domain':self.cat.domain})
        write_json(marker,{'identity':self.identity,'shapes':{k:list(s) for k,s in shapes.items()},'bytes':required})

class Cache:
    def __init__(self,ctx,device,residency='auto'):
        self.ctx=ctx;self.device=torch.device(device);self.residency='cpu';self.arrays={}
        arrays={k:np.load(ctx.out/'cache'/f'{k}.npy',mmap_mode='r') for k in ['grid','global','flags',*VIEWS]}
        needed=sum(a.nbytes for a in arrays.values())
        gpu=self.device.type=='cuda'
        free=torch.cuda.mem_get_info(self.device)[0] if gpu else 0
        want=gpu and residency!='cpu' and needed<free*.35
        if residency=='gpu' and not want:raise RuntimeError('空闲显存不足以按保守预算常驻缓存')
        if want:
            try:
                for k,a in arrays.items():self.arrays[k]=torch.from_numpy(np.array(a)).to(self.device)
                self.residency='gpu'
            except torch.cuda.OutOfMemoryError:
                self.arrays.clear();gc.collect();torch.cuda.empty_cache()
                if residency=='gpu':raise
        if self.residency=='cpu':
            for k,a in arrays.items():
                t=torch.from_numpy(np.array(a))
                self.arrays[k]=t.pin_memory() if gpu else t
        self.index_device=self.device if self.residency=='gpu' else torch.device('cpu')
        self.offsets=torch.arange(7,0,-1,device=self.index_device)
        self.prior=torch.tensor(ctx.prior,device=self.device)
        self.means=torch.tensor(ctx.means,device=self.device)
        self.bytes=needed

    def batch(self,ids,pad_to=None):
        n=len(ids);pad_to=pad_to or n
        if n==0 or pad_to<n:raise ValueError('空批次或pad_to过小')
        ix=torch.as_tensor(np.pad(np.asarray(ids),(0,pad_to-n),mode='edge'),dtype=torch.long,device=self.index_device)
        history=ix[:,None]-self.offsets[None,:]
        b={k:self.arrays[k][history].to(self.device,non_blocking=True) for k in ('grid','global','flags')}
        target={k:self.arrays[k][ix].to(self.device,non_blocking=True) for k in VIEWS}
        mask=torch.zeros(pad_to,device=self.device);mask[:n]=1
        return b,target,mask
