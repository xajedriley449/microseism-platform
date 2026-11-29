from pathlib import Path
import gc, math, shutil
import numpy as np
import pandas as pd
import torch
from .utils import *
from .targets import six_targets
from .production import prepare_production

EXPECTED_SOURCE={'model.py':'e020aa2c1e31322be48aabd6fa0ebfec7c0bcc2314338bc65b953390bd82c27c',
 'data.py':'732e591a34186265aef135633b5921f4648edc8a1f4ffb31a42613ecd8c611d2',
 'common.py':'d23d14974ab0d459579ab1597a3929dbc07cbda296622642ccad5f5c7726e950'}
CACHE_NAMES=('grid','global','flags',*VIEWS)


class Context:
    def __init__(self, root, out_base, cfg, smoke=False):
        self.root=Path(root).resolve();self.cfg=cfg;self.smoke=smoke
        required={p+'_'+a for p in ('P3','P6') for a in ('N','ACT')}
        if set(cfg['variants'])!=required or len(cfg['variants'])!=4:raise ValueError('本版本固定P3/P6×N/ACT四组矩阵')
        if not 0<cfg['minimum_activity_last_frame_fraction']<=1:raise ValueError('采动可用比例阈值必须在 (0,1]')
        if any(cfg[k]<0 for k in ('space_weight','time_weight','consistency_weight','time_residual_bound','activity_rate_bound','activity_modulation_bound')):raise ValueError('损失与时间修正权重不能为负')
        if len(set(cfg['seeds']))!=len(cfg['seeds']) or not cfg['seeds']:raise ValueError('种子不能为空或重复')
        setup_source(root)
        for name,h in EXPECTED_SOURCE.items():
            if sha(self.root/'stage06_models'/name)!=h:raise ValueError('Stage06 源码与核对版本不同：'+name)
        from data import Catalog
        self.source=self.root/cfg['source_run']
        p=read_json(self.source/'protocol.json');done=read_json(self.source/'completed.json')
        if p['smoke'] or done['smoke'] or not done.get('success') or done['identity']!=p['identity']:raise ValueError('需要已完成的正式 Stage09 来源')
        parent08=read_json(self.root/cfg['source_stage08']/'protocol.json')
        if parent08['identity']!=p['parent_identity']:raise ValueError('Stage08/09 来源不一致')
        selected=read_json(self.root/cfg['source_stage08']/'selection_frozen_before_test.json')
        if selected['architecture']['choices']['high']['model']!='A':raise ValueError('来源未选择 A')
        data_cfg=dict(parent08['training_config'])
        if data_cfg['auxiliary']!='none' or data_cfg['history_days']!=7:raise ValueError('要求原始无辅助信息、7 日历史协议')
        if cfg['history_days']!=7 or cfg['time_bins']!=4:raise ValueError('本阶段固定 7 日历史、4 个日内时段')
        if cfg['effective_batch']<1 or any(cfg['effective_batch']%b for b in cfg['microbatch_candidates']):raise ValueError('microbatch 必须整除有效批量')
        if cfg['validation_interval']!=1:raise ValueError('每轮必须验证')
        self.cat=Catalog(root,data_cfg)
        if self.cat.hashes!=p['input_sha256']:raise ValueError('原始目录/研究域/监测表与 Stage09 不一致')
        stamp=pd.read_csv(self.cat.paths['events'],usecols=['timestamp']).timestamp.astype(str)
        if not stamp.str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all():raise ValueError('原始时刻缺少时区')
        self.parent=p;self.scaler=p['scaler'];self.means=np.array(self.scaler['mean_daily_counts'],np.float32)
        self.prior=np.array(p['time_prior'],np.float32)
        if self.prior.shape!=(4,4) or (self.prior<=0).any() or not np.allclose(self.prior.sum(1),1):raise ValueError('训练期时间先验非法')
        self.shape=self.cat.shape;self.h=2 if smoke else p['hidden_channels']
        self.splits={k:[pd.Timestamp(d) for d in ds] for k,ds in p['target_dates'].items()}
        if self.splits!=self.cat.target_days():raise ValueError('目标日划分与 Stage09 不同')
        if smoke:
            for key,n in [('train',8),('validation',6),('test',8)]:
                high=[d for d in self.splits[key] if (self.cat.group(d).band==3).any()][:2]
                self.splits[key]=sorted(set(self.splits[key][:n-len(high)]+high))
        self.calendar=list(self.cat.calendar);self.day_index={d:i for i,d in enumerate(self.calendar)}
        self.indices={k:np.array([self.day_index[d] for d in ds],np.int64) for k,ds in self.splits.items()}
        self.valid_history=np.array([self.cat.monitoring(d)!='invalid' for d in self.calendar],np.float32)
        self.activity,self.aux_audit,aux_hashes,self.production_tables=prepare_production(self)
        self.variants=[g['variant'] for g in self.aux_audit['groups'] if g['enabled']]
        self.tune_variant=next((v for v in ['P6_ACT','P6_N'] if v in self.variants),self.variants[-1])
        fixed={'parent_identity':p['identity'],'config':cfg,'smoke':smoke,'input_sha256':self.cat.hashes,
               'auxiliary_sha256':aux_hashes,'available_variants':self.variants,'external_source_sha256':EXPECTED_SOURCE,
               'code_sha256':{f.name:sha(f) for f in sorted(PACKAGE.glob('*.py'))},'scaler':self.scaler,
               'time_prior':self.prior.tolist(),'hidden_channels':self.h,'production_scaler':self.aux_audit['production']['scaler'],
               'target_dates':{k:[str(d.date()) for d in ds] for k,ds in self.splits.items()}}
        self.identity=identity(fixed)
        self.out=Path(out_base).resolve()/('smoke_' if smoke else 'run_')/self.identity[:16]
        self.out.mkdir(parents=True,exist_ok=True)
        protocol=self.out/'protocol.json'
        if protocol.exists() and read_json(protocol)['identity']!=self.identity:raise ValueError('运行目录身份冲突')
        if not protocol.exists():write_json(protocol,{'identity':self.identity,**fixed,'environment':environment(),
          'selection':'最小化验证期高能日总量+空间分配+条件时间复合偏差；同分时 Brier 更小；权重预设',
          'selection_weights':{'day':1.,'space':cfg['space_weight'],'time':cfg['time_weight']},
          'task':'只评价未知次日；四通道为事件能量区间；六图为二维边缘，不是应力场或完整四维联合密度',
          'scope':'测试期已参与开发；非新盲测。采动按声明的报送时间策略使用；无煤壁坐标或地质输入；未知监测状态仍为目录代理标签。'})
        write_json(self.out/'auxiliary_audit.json',self.aux_audit)
        for name,table in self.production_tables.items():table.to_csv(self.out/(name+'.csv'),index=False,encoding='utf-8-sig')
        write_json(Path(out_base)/('latest_smoke.json' if smoke else 'latest.json'),{'identity':self.identity,'output':str(self.out)})

    def prepare(self):
        D=len(self.calendar);Z,Y,X=self.shape
        shapes={'grid':(D,8,Z,Y,X),'global':(D,8),'flags':(D,3)}
        shapes.update({k:(D,4,*s) for k,s in zip(VIEWS,[(Y,X),(Z,X),(Z,Y),(4,X),(4,Y),(4,Z)])})
        local=self.out/'cache';source=self.source/'cache';self.cache_dir=local
        reuse=(source/'complete.json').exists() and read_json(source/'complete.json').get('identity')==self.parent['identity']
        if reuse and all((source/(k+'.npy')).is_file() for k in CACHE_NAMES):self.cache_dir=source
        cached=self.cache_dir==source or (local/'complete.json').exists() and read_json(local/'complete.json').get('identity')==self.identity
        cached=cached and all((self.cache_dir/(k+'.npy')).is_file() for k in CACHE_NAMES)
        if not cached:
            local.mkdir(exist_ok=True);(local/'complete.json').unlink(missing_ok=True)
            needed=sum(math.prod(s)*4 for s in shapes.values())
            if shutil.disk_usage(local).free<needed*1.2:raise RuntimeError('需要约 1.2 GiB 空闲空间建立逐日缓存')
            maps={k:np.lib.format.open_memmap(local/(k+'.npy'),mode='w+',dtype=np.float32,shape=s) for k,s in shapes.items()}
            for i,d in enumerate(self.calendar):
                raw=self.cat.raw_grid(d);status=self.cat.monitoring(d)
                maps['grid'][i]=np.log1p(raw)/np.asarray(self.scaler['grid_log_scale'],np.float32)[:,None,None,None]
                maps['global'][i]=np.log1p(raw.sum((1,2,3),dtype=np.float64))/self.scaler['global_log_scale']
                maps['flags'][i]=[self.cat.catalog_counts.get(d,0)>0,status=='valid',status!='unknown']
                g=self.cat.group(d) if status!='invalid' else self.cat.empty
                targets=six_targets(g,self.shape);count=raw[:4].sum((1,2,3))
                if any(not np.array_equal(v.sum((1,2)),count) for v in targets.values()):raise AssertionError('投影计数不守恒')
                for k,a in targets.items():maps[k][i]=a
                if i%300==0:print(f'建立逐日缓存 {i+1}/{D}',flush=True)
            for a in maps.values():a.flush()
            del maps;gc.collect();write_json(local/'complete.json',{'identity':self.identity,'shapes':shapes})
        arrays={k:np.load(self.cache_dir/(k+'.npy'),mmap_mode='r') for k in CACHE_NAMES}
        for k,a in arrays.items():
            if a.shape!=shapes[k] or a.dtype!=np.float32:raise ValueError('缓存维度/类型不符：'+k)
        self.counts=np.asarray(arrays['XY'].sum((2,3)))
        for k in VIEWS:
            if not np.array_equal(arrays[k].sum((2,3)),self.counts):raise ValueError('六图缓存总量不一致')
        # 时间先验需可追溯到训练期，不能偷偷使用验证/测试钟点频次。
        train_t=np.asarray(arrays['TX'][self.indices['train']].sum((0,3)),np.float64)
        if not self.smoke:
            fitted=(train_t+.5)/(train_t.sum(1,keepdims=True)+2)
            if not np.allclose(fitted,self.prior,atol=1e-6):raise ValueError('Stage09 时间先验不匹配训练期计数（每时段 +0.5）')
        audit={'identity':self.identity,'days':{},'counts':{},'positive_days':{},'cache_read_only_reused':self.cache_dir==source,
          'cache_bytes':sum(a.nbytes for a in arrays.values()),'timezone':'Asia/Shanghai',
          'history':'微震D-7…D-1；采动默认D-8…D-2，共7条；实际时间策略见auxiliary_audit；目标仅D日',
          'monitoring':'unknown 保留 unknown；无记录日为目录计数代理；invalid 目标日排除',
          'auxiliary':self.aux_audit}
        old=read_json(self.source/'data_audit.json');rows=[]
        for key,ids in self.indices.items():
            audit['days'][key]=len(ids);audit['counts'][key]=self.counts[ids].sum(0).astype(int).tolist()
            audit['positive_days'][key]=(self.counts[ids]>0).sum(0).astype(int).tolist()
            if not self.smoke and audit['counts'][key]!=old['counts'][key]:raise ValueError('事件计数与 Stage09 不一致')
            for i in ids:rows.append({'split':key,'target_day':str(self.calendar[i].date()),'history_start':str(self.calendar[i-7].date()),
              'history_end':str(self.calendar[i-1].date()),'monitoring':self.cat.monitoring(self.calendar[i]),
              'last_activity_available_under_policy':bool(self.activity[i,-1,5]),'all_seven_activity_available_under_policy':bool(self.activity[i,-1,7]),**{f'count_band{c}':int(self.counts[i,c]) for c in range(4)}})
        probe=np.unique(np.r_[0,np.linspace(0,D-1,7,dtype=int),self.indices['train'][:2]])
        for i in probe:
            raw=self.cat.raw_grid(self.calendar[i]);expected=np.log1p(raw)/np.array(self.scaler['grid_log_scale'],np.float32)[:,None,None,None]
            if not np.array_equal(expected,arrays['grid'][i]):raise ValueError('缓存与原始特征不一致')
        pd.DataFrame(rows).to_csv(self.out/'sample_lineage.csv',index=False,encoding='utf-8-sig')
        e=self.cat.events.copy();e['time_bin']=e.timestamp.dt.hour//6;e.to_csv(self.out/'event_lineage.csv',index=False,encoding='utf-8-sig')
        write_json(self.out/'data_audit.json',audit)

    def truth(self,split):
        return {k:np.asarray(np.load(self.cache_dir/(k+'.npy'),mmap_mode='r')[self.indices[split]]) for k in VIEWS}


class Cache:
    def __init__(self,ctx,device,residency='auto'):
        self.ctx=ctx;self.device=torch.device(device);self.phase='prepare';self.residency='cpu';self.arrays={}
        arrays={k:np.load(ctx.cache_dir/(k+'.npy'),mmap_mode='r') for k in CACHE_NAMES}
        arrays['activity']=ctx.activity;self.bytes=sum(a.nbytes for a in arrays.values())
        gpu=self.device.type=='cuda';free=torch.cuda.mem_get_info(self.device)[0] if gpu else 0
        want=gpu and residency!='cpu' and self.bytes<free*.35
        if residency=='gpu' and not want:raise RuntimeError('缓存不能安全常驻 GPU；请用 --cache auto 或 cpu')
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

    def set_epoch(self,seed,epoch):pass  # 无随机掩码；与既有执行器保持统一接口。

    def batch(self,ids,pad_to=None):
        n=len(ids);size=pad_to or n
        if not n or size<n:raise ValueError('批次大小非法')
        ix_np=np.pad(np.asarray(ids,dtype=np.int64),(0,size-n),mode='edge')
        if ix_np.min()<7:raise ValueError('历史不足')
        ix=torch.tensor(ix_np,device=self.storage);history=ix[:,None]-self.offsets[None,:]
        b={k:self.arrays[k][history].to(self.device,non_blocking=True) for k in ['grid','global','flags']}
        b['activity']=self.arrays['activity'][ix].to(self.device,non_blocking=True).contiguous()
        y={k:self.arrays[k][ix].to(self.device,non_blocking=True) for k in VIEWS}
        mask=torch.zeros(size,device=self.device);mask[:n]=1
        return b,y,mask
