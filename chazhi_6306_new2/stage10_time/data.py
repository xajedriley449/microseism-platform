"""历史时间特征来自原始目录；时间模型不读取P6隐特征，避免滚动验证中的上游标签泄漏。"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .utils import *

INPUT_PATHS={'events':'stage04_coarse/outputs/events_default_grid.csv',
 'domain':'stage05_domain/outputs/observation_domain_v1.json','stage04_summary':'stage04_coarse/outputs/summary.json',
 'monitoring_status':'stage06_models/inputs/monitoring_status.csv'}

def select_smoke(days,events,n):
    high=sorted(set(events.loc[(events.band==3)&events.day.isin(days),'day']))[:2]
    return sorted(set(days[:max(n-len(high),0)]+high))

def build_raw(events,calendar,lengths,status):
    """[日,轴,8通道,4时段,位置]；前4计数，后4能量/1000J。"""
    D=len(calendar);L=max(lengths);raw=np.zeros((D,3,8,4,L),np.float32)
    index={str(d.date()):i for i,d in enumerate(calendar)}
    g=events[events.inside & ~events.day.isin([k for k,v in status.items() if v=='invalid'])]
    di=g.day.map(index).to_numpy(int);c=g.band.to_numpy(int);t=g.time_bin.to_numpy(int)
    for axis,col in enumerate(['ix_new','iy_new','iz_new']):
        pos=g[col].to_numpy(int);np.add.at(raw,(di,axis,c,t,pos),1)
        np.add.at(raw,(di,axis,c+4,t,pos),g.energy_j.to_numpy(np.float32)/1000.)
    return raw

def histories(raw,ids,variant,h=7):
    idx=np.asarray(ids)[:,None]-np.arange(h,0,-1)[None]
    if idx.min()<0:raise ValueError('历史不足，拒绝补造历史')
    a=raw[idx]  # B,D,A,C,T,L
    if variant=='T1_daily':a=np.repeat(a.sum(4,keepdims=True)/4,4,axis=4)
    elif variant!='T2_hourly':raise ValueError(variant)
    return a.transpose(0,2,3,1,4,5).reshape(len(ids),3,8,h*4,raw.shape[-1])

class Context:
    def __init__(self,root,out,cfg,smoke=False):
        self.root=Path(root).resolve();self.out=Path(out).resolve();self.cfg=cfg;self.smoke=smoke
        self.source=self.root/cfg['source_run']
        if not (self.source/'completed.json').exists():raise FileNotFoundError('需先完成Stage09；缺少 '+str(self.source/'completed.json'))
        self.parent=read_json(self.source/'protocol.json');done=read_json(self.source/'completed.json')
        if not done.get('success') or done['smoke'] or self.parent['smoke']:raise ValueError('必须引用已完成的正式Stage09结果')
        if done['identity']!=self.parent['identity']:raise ValueError('Stage09完成标记与协议不同')
        if cfg['history_days']!=7 or cfg['time_bins']!=4:raise ValueError('本版固定7日历史与4个6小时时段')
        if set(cfg['variants'])!={'T1_daily','T2_hourly'}:raise ValueError('需要完整的两个匹配容量对照')
        if not 0<=cfg['prior_floor']<1 or cfg['residual_bound']<=0:raise ValueError('时间头约束参数非法')
        if cfg['max_epochs']%cfg['validation_interval']:raise ValueError('max_epochs必须整除验证间隔')
        if any(cfg['effective_batch']%b for b in cfg['microbatch_candidates']):raise ValueError('microbatch必须整除有效批量')
        for key,h in self.parent['input_sha256'].items():
            if key not in INPUT_PATHS or sha(self.root/INPUT_PATHS[key])!=h:raise ValueError('原始输入与Stage09不同：'+key)
        self.domain=read_json(self.root/INPUT_PATHS['domain']);self.lengths=tuple(self.domain['shape_xyz']);self.L=max(self.lengths)
        raw=pd.read_csv(self.root/INPUT_PATHS['events'])
        if raw.event_id.duplicated().any():raise ValueError('重复事件ID')
        if not raw.timestamp.astype(str).str.contains(r'(?:Z|[+-]\d\d:\d\d)$',regex=True).all():raise ValueError('时刻缺少时区，拒绝补造')
        raw.timestamp=pd.to_datetime(raw.timestamp,utc=True).dt.tz_convert('Asia/Shanghai')
        xyz=raw[['local_x_m','local_y_m','z_m']].to_numpy(float);energy=raw.energy_j.to_numpy(float)
        if not np.isfinite(xyz).all() or not np.isfinite(energy).all() or (energy<0).any():raise ValueError('非法坐标/能量')
        lo=np.array(self.domain['min_xyz_m']);hi=np.array(self.domain['max_xyz_m']);cell=np.array(self.domain['cell_xyz_m'])
        inside=((xyz>=lo)&(xyz<=hi)).all(1);indices=np.full(xyz.shape,-1,dtype=int)
        indices[inside]=np.minimum(np.floor((xyz[inside]-lo)/cell).astype(int),np.array(self.lengths)-1)
        raw['inside']=inside
        for j,key in enumerate(['ix_new','iy_new','iz_new']):raw[key]=indices[:,j]
        raw['band']=np.searchsorted([1e3,1e4,1e5],energy,side='right');raw['day']=raw.timestamp.dt.strftime('%Y-%m-%d')
        raw['time_bin']=raw.timestamp.dt.hour//6;self.events=raw
        self.calendar=pd.date_range(raw.day.min(),raw.day.max());self.day_index={str(d.date()):i for i,d in enumerate(self.calendar)}
        self.status={str(d.date()):'unknown' for d in self.calendar}
        if 'monitoring_status' in self.parent['input_sha256']:
            m=pd.read_csv(self.root/INPUT_PATHS['monitoring_status'])
            if m.day.duplicated().any() or not set(m.status)<= {'unknown','valid','invalid'}:raise ValueError('监测状态非法')
            self.status.update(dict(zip(pd.to_datetime(m.day).dt.strftime('%Y-%m-%d'),m.status)))
        self.days={k:list(v) for k,v in self.parent['target_dates'].items()}
        if any(self.status[d]=='invalid' for ds in self.days.values() for d in ds):raise ValueError('目标日包含无效监测日')
        if smoke:
            for key,n in [('train',16),('validation',8),('test',12)]:self.days[key]=select_smoke(self.days[key],raw,n)
        self.indices={k:np.array([self.day_index[d] for d in ds],int) for k,ds in self.days.items()}
        self.folds=[]
        for i,fold in enumerate(cfg['folds']):
            end=pd.Timestamp(fold['fit_end']);vend=pd.Timestamp(fold['validation_end'])
            if vend>pd.Timestamp(self.parent['target_dates']['train'][-1]):raise ValueError('滚动验证不得进入最终验证/测试期')
            fit=[d for d in self.parent['target_dates']['train'] if pd.Timestamp(d)<=end]
            val=[d for d in self.parent['target_dates']['train'] if end+pd.Timedelta(days=cfg['gap_days'])<pd.Timestamp(d)<=vend]
            if smoke:
                fit=select_smoke(fit,raw,16);val=select_smoke(val,raw,8)
            if not fit or not val:raise ValueError('滚动分组为空')
            self.folds.append({'name':f'fold{i+1}','fit':np.array([self.day_index[d] for d in fit]),
              'validation':np.array([self.day_index[d] for d in val]),'fit_end':str(end.date()),'validation_end':str(vend.date())})
            if smoke:break
        source_hashes={}
        for name in ['protocol.json','completed.json','selection_frozen_before_test.json','event_lineage.csv']:
            source_hashes[name]=sha(self.source/name)
        self.frozen_parent=read_json(self.source/'selection_frozen_before_test.json')
        for model in ['P3','P6']:
            for seed in cfg['seeds']:
                job=f'{model}_seed{seed}';d=read_json(self.source/'models'/job/'completed.json')
                for split in ['validation','test']:
                    rel=f'predictions/{job}/{split}';mark=read_json(self.source/rel/'complete.json')
                    if mark['key']['identity']!=self.parent['identity'] or mark['key']['weight']!=d['best_sha256'] or mark['key']['execution_identity']!=d['execution_identity']:raise ValueError('源预测身份不一致：'+rel)
                    if self.frozen_parent['weights'][job]['weight_sha256']!=d['best_sha256']:raise ValueError('源权重冻结记录不同')
                    source_hashes[rel+'/views.npz']=sha(self.source/rel/'views.npz')
        fixed={'parent_identity':self.parent['identity'],'source_hashes':source_hashes,'input_sha256':self.parent['input_sha256'],
          'config':cfg,'smoke':smoke,'target_dates':self.days,'folds':[{k:(v.tolist() if isinstance(v,np.ndarray) else v) for k,v in f.items()} for f in self.folds],
          'code_sha256':{p.name:sha(p) for p in sorted(PACKAGE.glob('*.py'))}}
        self.identity=identity(fixed);self.out.mkdir(parents=True,exist_ok=True);path=self.out/'protocol.json'
        if path.exists() and read_json(path)['identity']!=self.identity:raise ValueError('数据/配置/源码已变化；原结果保留，请指定新--output')
        if not path.exists():write_json(path,{'identity':self.identity,**fixed,'environment':environment(),
          'scope':'只训练时间头，P6空间图和mu完全固定；单独时间模型滚动验证，非整条A模型重新走时间回测',
          'geometry':'沿用Stage09预2022研究域；内层回测条件于此固定计算域',
          'selection':'训练期滚动验证选训练轮数；最终验证期选择回退比例和P6温度；测试只评价',
          'development':'本测试期已参与前期开发，不宣称新的盲测',
          'energy':'0通道为E<1e3J事件，不是无事件类别'})

    def prepare(self):
        folder=self.out/'cache';folder.mkdir(exist_ok=True);marker=folder/'complete.json'
        names=['raw','flags']
        if not (marker.exists() and read_json(marker).get('identity')==self.identity and all((folder/(n+'.npy')).exists() for n in names)):
            raw=build_raw(self.events,self.calendar,self.lengths,self.status)
            flags=np.array([[bool((self.events.day==str(d.date())).any()),self.status[str(d.date())]=='valid',self.status[str(d.date())]!='unknown'] for d in self.calendar],np.float32)
            np.save(folder/'raw.npy',raw);np.save(folder/'flags.npy',flags)
            write_json(marker,{'identity':self.identity,'raw_shape':list(raw.shape),'bytes':raw.nbytes+flags.nbytes})
        self.raw=np.load(folder/'raw.npy',mmap_mode='r');self.flags=np.load(folder/'flags.npy',mmap_mode='r')
        self.counts=self.raw[:,0,:4].sum((2,3))
        audit={'identity':self.identity,'days':{},'counts':{},'folds':[],'hour_definition':'Asia/Shanghai [00,06),[06,12),[12,18),[18,24)',
          'history_latest':'目标日D只使用D-7至D-1，所有4个时段均在D之前','raw_cache_bytes':int(self.raw.nbytes),
          'monitoring':'unknown不补成valid；无记录日仍为目录计数代理'}
        source_audit=read_json(self.source/'data_audit.json')
        for key,ids in self.indices.items():
            audit['days'][key]=len(ids);audit['counts'][key]=self.counts[ids].sum(0).astype(int).tolist()
            if not self.smoke and audit['counts'][key]!=source_audit['counts'][key]:raise ValueError('标签重建与Stage09事件数不一致')
        for f in self.folds:
            fit_counts=self.counts[f['fit']].sum(0).astype(int).tolist();val_counts=self.counts[f['validation']].sum(0).astype(int).tolist()
            if not fit_counts[3] or not val_counts[3]:raise ValueError('滚动分组缺少高能事件，不能以空分数组选择模型')
            audit['folds'].append({'name':f['name'],'fit_days':len(f['fit']),'validation_days':len(f['validation']),
              'fit_counts':fit_counts,'validation_counts':val_counts,'fit_last_day':str(self.calendar[f['fit'][-1]].date()),
              'validation_first_day':str(self.calendar[f['validation'][0]].date())})
        write_json(self.out/'data_audit.json',audit)
        lineage=[]
        for split,ids in self.indices.items():
            for i in ids:lineage.append({'split':split,'target_day':str(self.calendar[i].date()),'history_start':str(self.calendar[i-7].date()),'history_end':str(self.calendar[i-1].date()),'monitoring':self.status[str(self.calendar[i].date())]})
        pd.DataFrame(lineage).to_csv(self.out/'sample_lineage.csv',index=False,encoding='utf-8-sig')

    def stats(self,fit):
        used=np.unique(np.asarray(fit)[:,None]-np.arange(7,0,-1)[None])
        z=np.asarray(self.raw[used]);local=np.log1p(z);global_=np.log1p(z[:,0].sum(-1))
        # 缩放因子仅由拟合段历史计算；T1/T2共用同一缩放，均不使用验证/测试。
        scales=np.maximum(np.quantile(local,0.995,axis=(0,1,3,4)),1.).astype(np.float32)
        gscales=np.maximum(np.quantile(global_,0.995,axis=(0,2)),1.).astype(np.float32)
        count=np.asarray(self.raw[fit,0,:4]).sum((0,3),dtype=np.float64)
        prior=(count+self.cfg['prior_pseudocount']);prior/=prior.sum(1,keepdims=True)
        rate=self.counts[fit].mean(0)
        return {'local_scale':scales.tolist(),'global_scale':gscales.tolist(),'prior':prior.astype(np.float32).tolist(),
          'rate':rate.tolist(),'fit_days':len(fit),'fit_last_day':str(self.calendar[max(fit)].date()),
          'latest_history_day':str(self.calendar[max(used)].date())}

    def source_prediction(self,model,seed,split):
        with np.load(self.source/f'predictions/{model}_seed{seed}/{split}/views.npz',allow_pickle=False) as f:pred={k:f[k] for k in f.files}
        parent_days=self.parent['target_dates'][split];lookup={d:i for i,d in enumerate(parent_days)}
        take=[lookup[d] for d in self.days[split]];pred={k:v[take] for k,v in pred.items()}
        if any(not np.isfinite(v).all() or (v<0).any() for v in pred.values()):raise ValueError('源预测非有限或负数')
        return pred

    def truth(self,split):
        ids=self.indices[split];n=len(ids);X,Y,Z=self.lengths
        result={k:np.zeros((n,4,*s),np.float32) for k,s in zip(VIEWS,[(Y,X),(Z,X),(Z,Y),(4,X),(4,Y),(4,Z)])}
        lookup={self.days[split][j]:j for j in range(n)};g=self.events[self.events.inside&self.events.day.isin(lookup)]
        d=g.day.map(lookup).to_numpy(int);c=g.band.to_numpy(int);x=g.ix_new.to_numpy(int);y=g.iy_new.to_numpy(int);z=g.iz_new.to_numpy(int);t=g.time_bin.to_numpy(int)
        for k,(a,b) in zip(VIEWS,[(y,x),(z,x),(z,y),(t,x),(t,y),(t,z)]):np.add.at(result[k],(d,c,a,b),1)
        return result

class Cache:
    def __init__(self,ctx,device):
        self.ctx=ctx;self.device=torch.device(device);self.phase='prepare';self.residency='cpu'
        raw=torch.from_numpy(np.array(ctx.raw));flags=torch.from_numpy(np.array(ctx.flags));self.bytes=raw.numel()*4+flags.numel()*4
        self.storage=self.device if self.device.type=='cuda' and self.bytes<torch.cuda.mem_get_info(self.device)[0]*.3 else torch.device('cpu')
        try:self.raw=raw.to(self.storage);self.flags=flags.to(self.storage)
        except torch.cuda.OutOfMemoryError:
            self.storage=torch.device('cpu');self.raw=raw;self.flags=flags;torch.cuda.empty_cache()
        self.residency=self.storage.type
        self.position_mask=torch.zeros(3,ctx.L,device=self.device)
        coord=torch.zeros(3,ctx.L,device=self.device)
        for a,length in enumerate(ctx.lengths):self.position_mask[a,:length]=1;coord[a,:length]=torch.linspace(-1,1,length,device=self.device)
        slot=torch.arange(28,device=self.device);timefeatures=torch.stack([torch.sin(slot%4*torch.pi/2),torch.cos(slot%4*torch.pi/2),(slot-27)/28.])
        self.static=torch.cat([timefeatures[None,:,:,None].expand(3,-1,-1,ctx.L),coord[:,None,None,:].expand(-1,1,28,-1),torch.eye(3,device=self.device)[:,:,None,None].expand(-1,-1,28,ctx.L)],1)
    def batch(self,ids,variant,stats,pad_to=None):
        n=len(ids);size=pad_to or n;idx=np.pad(np.asarray(ids),(0,size-n),mode='edge');h=idx[:,None]-np.arange(7,0,-1)[None]
        if h.min()<0:raise ValueError('历史不足')
        hi=torch.as_tensor(h,device=self.storage);di=torch.as_tensor(idx,device=self.storage)
        z=self.raw[hi].to(self.device);flags=self.flags[hi].to(self.device)
        if variant=='T1_daily':z=z.sum(4,keepdim=True).expand(-1,-1,-1,-1,4,-1)/4
        elif variant!='T2_hourly':raise ValueError(variant)
        z=z.permute(0,2,3,1,4,5).reshape(size,3,8,28,self.ctx.L)
        glob=z[:,0].sum(-1,keepdim=True)
        ls=torch.as_tensor(stats['local_scale'],device=self.device)[None,None,:,None,None]
        gs=torch.as_tensor(stats['global_scale'],device=self.device)[None,:,None,None]
        local=torch.log1p(z)/ls;glob=(torch.log1p(glob)/gs)[:,None].expand(-1,3,-1,-1,self.ctx.L)
        f=flags[:,:,None,:].expand(-1,-1,4,-1).reshape(size,28,3).permute(0,2,1)
        f=f[:,None,:,:,None].expand(-1,3,-1,-1,self.ctx.L)
        x=torch.cat([local,glob,self.static[None].expand(size,-1,-1,-1,-1),f],2)
        x=x*self.position_mask[None,:,None,None,:]
        y=self.raw[di,:,:4].to(self.device)
        mask=torch.zeros(size,device=self.device);mask[:n]=1
        return x,y,mask
