from pathlib import Path
import gc,math,shutil
import numpy as np
import pandas as pd
import torch
from .utils import *
from .targets import six_targets

EXPECTED_SOURCE={'model.py':'e020aa2c1e31322be48aabd6fa0ebfec7c0bcc2314338bc65b953390bd82c27c',
 'data.py':'732e591a34186265aef135633b5921f4648edc8a1f4ffb31a42613ecd8c611d2',
 'common.py':'d23d14974ab0d459579ab1597a3929dbc07cbda296622642ccad5f5c7726e950'}
CACHE_NAMES=('grid','global','flags',*VIEWS)

def mask_slots(ids,seed,epoch):
    """按样本/种子/轮次确定掩码，和batch切分、断点位置、全局RNG无关。"""
    x=np.asarray(ids,dtype=np.uint64)+np.uint64(seed*65537+epoch*1000003+1129)
    x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
    x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
    return ((x^(x>>np.uint64(31)))%np.uint64(7)).astype(np.int64)

class Context:
    def __init__(self,root,out,cfg,smoke=False):
        self.root=Path(root).resolve();self.out=Path(out).resolve();self.cfg=cfg;self.smoke=smoke
        setup_source(root)
        for name,h in EXPECTED_SOURCE.items():
            if sha(self.root/'stage06_models'/name)!=h:raise ValueError('Stage06源码与已核对版本不同：'+name)
        from data import Catalog
        self.source=self.root/cfg['source_run'];p=read_json(self.source/'protocol.json');done=read_json(self.source/'completed.json')
        if p['smoke'] or done['smoke'] or not done.get('success') or done['identity']!=p['identity']:raise ValueError('需已完成的正式Stage09结果')
        parent08=read_json(self.root/cfg['source_stage08']/'protocol.json')
        if parent08['identity']!=p['parent_identity']:raise ValueError('Stage08和Stage09来源不同')
        source08sel=read_json(self.root/cfg['source_stage08']/'selection_frozen_before_test.json')
        if source08sel['architecture']['choices']['high']['model']!='A':raise ValueError('原方案没有选择A')
        data_cfg=dict(parent08['training_config'])
        if data_cfg['auxiliary']!='none' or data_cfg['history_days']!=7:raise ValueError('要求7日历史、不使用未核实辅助变量')
        if cfg['history_days']!=7 or cfg['time_bins']!=4 or cfg['mask_days_per_window']!=1:raise ValueError('本版固定7日历史、四时段、遮挡一个完整历史日')
        if set(cfg['variants'])!={'R0_clean','R1_mask','R2_reconstruct'}:raise ValueError('本轮要求三组完整对照')
        if cfg['reconstruction_weight']<=0 or not 0<cfg['masked_forecast_weight']<1:raise ValueError('损失权重非法')
        if cfg['effective_batch']<1 or any(cfg['effective_batch']%b for b in cfg['microbatch_candidates']):raise ValueError('microbatch必须整除有效批量')
        if cfg['validation_interval']!=1:raise ValueError('本版固定每轮验证以保持断点/选模语义一致')
        self.cat=Catalog(root,data_cfg)
        if self.cat.hashes!=p['input_sha256']:raise ValueError('原始输入和Stage09不同')
        stamp=pd.read_csv(self.cat.paths['events'],usecols=['timestamp']).timestamp.astype(str)
        if not stamp.str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all():raise ValueError('时刻缺少时区，拒绝补造')
        self.parent=p;self.scaler=p['scaler'];self.means=np.array(self.scaler['mean_daily_counts'],np.float32)
        self.prior=np.array(p['time_prior'],np.float32);self.shape=self.cat.shape;self.h=2 if smoke else p['hidden_channels']
        self.splits={k:[pd.Timestamp(d) for d in ds] for k,ds in p['target_dates'].items()}
        if self.splits!=self.cat.target_days():raise ValueError('目标日划分与Stage09不同')
        if smoke:
            for key,n in [('train',8),('validation',6),('test',8)]:
                high=[d for d in self.splits[key] if (self.cat.group(d).band==3).any()][:2]
                self.splits[key]=sorted(set(self.splits[key][:n-len(high)]+high))
        self.calendar=list(self.cat.calendar);self.day_index={d:i for i,d in enumerate(self.calendar)}
        self.indices={k:np.array([self.day_index[d] for d in ds],np.int64) for k,ds in self.splits.items()}
        self.valid_history=np.array([self.cat.monitoring(d)!='invalid' for d in self.calendar],np.float32)
        source_hashes={name:sha(self.source/name) for name in ['protocol.json','completed.json','selection_frozen_before_test.json','data_audit.json']}
        frozen=read_json(self.source/'selection_frozen_before_test.json')
        for variant in ['P3','P6']:
            for seed in cfg['seeds']:
                job=f'{variant}_seed{seed}';d=read_json(self.source/'models'/job/'completed.json')
                if frozen['weights'][job]['weight_sha256']!=d['best_sha256']:raise ValueError('来源权重冻结不一致')
                for split in ['validation','test']:
                    rel=f'predictions/{job}/{split}';m=read_json(self.source/rel/'complete.json')
                    if m['key']['identity']!=p['identity'] or m['key']['weight']!=d['best_sha256'] or m['key']['execution_identity']!=d['execution_identity']:raise ValueError('源预测身份不一致')
                    source_hashes[rel+'/views.npz']=sha(self.source/rel/'views.npz')
        fixed={'parent_identity':p['identity'],'config':cfg,'smoke':smoke,'input_sha256':self.cat.hashes,
          'source_hashes':source_hashes,'external_source_sha256':EXPECTED_SOURCE,
          'code_sha256':{f.name:sha(f) for f in sorted(PACKAGE.glob('*.py'))},'scaler':self.scaler,'hidden_channels':self.h,
          'target_dates':{k:[str(d.date()) for d in ds] for k,ds in self.splits.items()}}
        self.identity=identity(fixed);self.out.mkdir(parents=True,exist_ok=True)
        protocol=self.out/'protocol.json'
        if protocol.exists() and read_json(protocol)['identity']!=self.identity:raise ValueError('配置/源码/数据已变化，原结果保留，请使用新--output')
        if not protocol.exists():write_json(protocol,{'identity':self.identity,**fixed,'environment':environment(),
          'selection':'验证期高能日级AP最大；同分时日级Brier更小；全部阈值在验证期冻结',
          'task':'只预测未知次日；历史遮挡重建是训练辅助任务，不合并为预测指标',
          'masking':'整日计数/能量/全局量/记录及监测状态同时隐藏；显式missing标记区分遮挡和真实零',
          'reconstruction':'共享主干和六图/日总量解码器；重建查询只指明历史第几日，不读取其标签',
          'scope':'沿用参与过开发的测试期；非新盲测；未知监测状态未补为已确认无事件'})

    def prepare(self):
        D=len(self.calendar);Z,Y,X=self.shape;T=4
        shapes={'grid':(D,8,Z,Y,X),'global':(D,8),'flags':(D,3)}
        shapes.update({k:(D,4,*s) for k,s in zip(VIEWS,[(Y,X),(Z,X),(Z,Y),(T,X),(T,Y),(T,Z)])})
        local=self.out/'cache';source=self.source/'cache';reference=self.out/'cache_reference.json'
        self.cache_dir=local
        can_reuse=(self.cfg['reuse_source_cache'] and (source/'complete.json').exists() and read_json(source/'complete.json').get('identity')==self.parent['identity'])
        if can_reuse and all((source/(k+'.npy')).exists() for k in CACHE_NAMES):self.cache_dir=source
        cached=(self.cache_dir==source) or (local/'complete.json').exists() and read_json(local/'complete.json').get('identity')==self.identity
        cached=cached and all((self.cache_dir/(k+'.npy')).exists() for k in CACHE_NAMES)
        if not cached:
            local.mkdir(exist_ok=True);(local/'complete.json').unlink(missing_ok=True)
            needed=sum(math.prod(s)*4 for s in shapes.values())
            if shutil.disk_usage(local).free<needed*1.2:raise RuntimeError('至少需要约1.2 GiB空闲磁盘建立缓存')
            maps={k:np.lib.format.open_memmap(local/(k+'.npy'),mode='w+',dtype=np.float32,shape=s) for k,s in shapes.items()}
            for i,d in enumerate(self.calendar):
                raw=self.cat.raw_grid(d);status=self.cat.monitoring(d)
                maps['grid'][i]=np.log1p(raw)/np.asarray(self.scaler['grid_log_scale'],np.float32)[:,None,None,None]
                maps['global'][i]=np.log1p(raw.sum((1,2,3),dtype=np.float64))/self.scaler['global_log_scale']
                maps['flags'][i]=[self.cat.catalog_counts.get(d,0)>0,status=='valid',status!='unknown']
                g=self.cat.group(d) if status!='invalid' else self.cat.empty;targets=six_targets(g,self.shape)
                count=raw[:4].sum((1,2,3))
                if any(not np.array_equal(v.sum((1,2)),count) for v in targets.values()):raise AssertionError('投影标签计数不守恒')
                for k,a in targets.items():maps[k][i]=a
                if i%300==0:print(f'建立逐日缓存 {i+1}/{D}',flush=True)
            for a in maps.values():a.flush()
            del maps;gc.collect();write_json(local/'complete.json',{'identity':self.identity,'shapes':shapes})
        arrays={k:np.load(self.cache_dir/(k+'.npy'),mmap_mode='r') for k in CACHE_NAMES}
        for k,a in arrays.items():
            if a.shape!=shapes[k] or a.dtype!=np.float32:raise ValueError('缓存维度/类型不符：'+k)
        self.counts=np.asarray(arrays['XY'].sum((2,3)))
        for k in VIEWS:
            if not np.array_equal(arrays[k].sum((2,3)),self.counts):raise ValueError('缓存六投影总量不一致')
        audit={'identity':self.identity,'days':{},'counts':{},'positive_days':{},'cache_read_only_reused':self.cache_dir==source,
          'cache_bytes':sum(a.nbytes for a in arrays.values()),'timezone':'Asia/Shanghai','history':'D-7...D-1; target=D',
          'mask':'单个完整历史日；其所有事件派生输入均隐藏；同一样本同一轮在R1/R2使用相同掩码',
          'monitoring':'unknown保留unknown；无记录日仅作为目录计数代理'}
        old=read_json(self.source/'data_audit.json');rows=[]
        for key,ids in self.indices.items():
            audit['days'][key]=len(ids);audit['counts'][key]=self.counts[ids].sum(0).astype(int).tolist()
            audit['positive_days'][key]=(self.counts[ids]>0).sum(0).astype(int).tolist()
            if not self.smoke and audit['counts'][key]!=old['counts'][key]:raise ValueError('与Stage09的事件计数不一致')
            for i in ids:rows.append({'split':key,'target_day':str(self.calendar[i].date()),'history_start':str(self.calendar[i-7].date()),
              'history_end':str(self.calendar[i-1].date()),'monitoring':self.cat.monitoring(self.calendar[i]),**{f'count_band{c}':int(self.counts[i,c]) for c in range(4)}})
        # 对复用缓存抽样重建原始特征，避免误指向另一套尺度/坐标缓存。
        probe=np.unique(np.r_[0,np.linspace(0,D-1,7,dtype=int),self.indices['train'][:2]])
        for i in probe:
            raw=self.cat.raw_grid(self.calendar[i]);expected=np.log1p(raw)/np.array(self.scaler['grid_log_scale'],np.float32)[:,None,None,None]
            if not np.array_equal(expected,arrays['grid'][i]):raise ValueError('缓存与原始特征不一致')
        pd.DataFrame(rows).to_csv(self.out/'sample_lineage.csv',index=False,encoding='utf-8-sig')
        e=self.cat.events.copy();e['time_bin']=e.timestamp.dt.hour//6;e.to_csv(self.out/'event_lineage.csv',index=False,encoding='utf-8-sig')
        write_json(self.out/'data_audit.json',audit);write_json(reference,{'identity':self.identity,'path':str(self.cache_dir),'read_only':self.cache_dir==source})

    def source_prediction(self,variant,seed,split):
        path=self.source/f'predictions/{variant}_seed{seed}/{split}/views.npz'
        with np.load(path,allow_pickle=False) as f:pred={k:f[k] for k in f.files}
        lookup={d:i for i,d in enumerate(self.parent['target_dates'][split])};take=[lookup[str(d.date())] for d in self.splits[split]]
        pred={k:v[take] for k,v in pred.items()}
        if any(not np.isfinite(v).all() or (v<0).any() for v in pred.values()):raise ValueError('源预测非法')
        return pred

    def truth(self,split):return {k:np.asarray(np.load(self.cache_dir/(k+'.npy'),mmap_mode='r')[self.indices[split]]) for k in VIEWS}

class Cache:
    def __init__(self,ctx,device,residency='auto'):
        self.ctx=ctx;self.device=torch.device(device);self.phase='prepare';self.residency='cpu';self.arrays={}
        arrays={k:np.load(ctx.cache_dir/(k+'.npy'),mmap_mode='r') for k in CACHE_NAMES};self.bytes=sum(a.nbytes for a in arrays.values())
        gpu=self.device.type=='cuda';free=torch.cuda.mem_get_info(self.device)[0] if gpu else 0
        want=gpu and residency!='cpu' and self.bytes<free*.35
        if residency=='gpu' and not want:raise RuntimeError('不足以安全常驻GPU缓存；使用--cache auto或cpu')
        if want:
            try:
                for k,a in arrays.items():self.arrays[k]=torch.from_numpy(np.array(a)).to(self.device)
                self.residency='gpu'
            except torch.cuda.OutOfMemoryError:
                self.arrays.clear();gc.collect();torch.cuda.empty_cache()
                if residency=='gpu':raise
        if self.residency=='cpu':
            for k,a in arrays.items():
                t=torch.from_numpy(np.array(a));self.arrays[k]=t.pin_memory() if gpu else t
        self.storage=self.device if self.residency=='gpu' else torch.device('cpu')
        self.offsets=torch.arange(7,0,-1,device=self.storage);self.means=torch.tensor(ctx.means,device=self.device)
        self.valid=torch.tensor(ctx.valid_history,device=self.storage);self.set_epoch(0,0)

    def set_epoch(self,seed,epoch):self.seed=int(seed);self.epoch=int(epoch)

    def batch(self,ids,pad_to=None):
        n=len(ids);size=pad_to or n
        if not n or size<n:raise ValueError('空批次或padding过小')
        ix_np=np.pad(np.asarray(ids,dtype=np.int64),(0,size-n),mode='edge')
        ix=torch.tensor(ix_np,device=self.storage);history=ix[:,None]-self.offsets[None,:]
        if ix_np.min()<7:raise ValueError('历史不足')
        slot_np=mask_slots(ix_np,self.seed,self.epoch);slot=torch.tensor(slot_np,device=self.storage)
        selected=history[torch.arange(size,device=self.storage),slot]
        b={k:self.arrays[k][history].to(self.device,non_blocking=True) for k in ['grid','global','flags']}
        b['hidden_day']=torch.nn.functional.one_hot(torch.tensor(slot_np,device=self.device),7).float()
        y={k:self.arrays[k][ix].to(self.device,non_blocking=True) for k in VIEWS}
        y.update({'rec_'+k:self.arrays[k][selected].to(self.device,non_blocking=True) for k in VIEWS})
        y['reconstruction_valid']=self.valid[selected].to(self.device)
        mask=torch.zeros(size,device=self.device);mask[:n]=1
        return b,y,mask
