from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from common import load_json,sha,atomic_json

def voxel_indices(xyz,domain):
    a=np.asarray(xyz,float);lo=np.asarray(domain['min_xyz_m']);hi=np.asarray(domain['max_xyz_m']);cell=np.asarray(domain['cell_xyz_m']);shape=np.asarray(domain['shape_xyz'])
    inside=np.isfinite(a).all(1)&((a>=lo)&(a<=hi)).all(1)
    idx=np.full((len(a),3),-1,dtype=np.int64)
    idx[inside]=np.minimum(np.floor((a[inside]-lo)/cell).astype(np.int64),shape-1)
    return idx,inside

class Catalog:
    def __init__(self,root,cfg):
        self.root=Path(root);self.cfg=cfg
        if cfg['mining_lag_days_from_frame']<1:raise ValueError('采动资料对历史帧至少滞后1日；预测D日最多使用D-2日报。')
        self.paths={'events':self.root/'stage04_coarse/outputs/events_default_grid.csv',
          'domain':self.root/'stage05_domain/outputs/observation_domain_v1.json',
          'stage04_summary':self.root/'stage04_coarse/outputs/summary.json'}
        for p in self.paths.values():
            if not p.exists():raise FileNotFoundError(f'缺少前阶段文件：{p}；请确认stage04_coarse和stage05_domain均已放在项目根目录。')
        self.domain=load_json(self.paths['domain']);s4=load_json(self.paths['stage04_summary'])
        for key in ['min_xyz_m','max_xyz_m','cell_xyz_m','shape_xyz']:
            if self.domain[key]!=s4['default_grid'][key]:raise ValueError('stage04与stage05网格不一致：'+key)
        self.shape=tuple(self.domain['shape_xyz'][::-1]);self.coarse=tuple((n+1)//2 for n in self.shape);self.V=int(np.prod(self.shape))
        e=pd.read_csv(self.paths['events'])
        required=['event_id','source_row','timestamp','local_x_m','local_y_m','z_m','energy_j']
        if not set(required)<=set(e.columns):raise ValueError('事件文件缺少必要字段')
        e.timestamp=pd.to_datetime(e.timestamp,utc=True).dt.tz_convert('Asia/Shanghai')
        if e.event_id.duplicated().any() or e[required].isna().any().any():raise ValueError('事件ID重复或必要字段缺失，拒绝静默清理')
        if (e.energy_j<0).any() or not np.isfinite(e[['local_x_m','local_y_m','z_m','energy_j']].to_numpy()).all():raise ValueError('非法能量或坐标')
        e['day']=e.timestamp.dt.tz_localize(None).dt.normalize()
        idx,inside=voxel_indices(e[['local_x_m','local_y_m','z_m']],self.domain)
        e['inside']=inside;e['ix_new']=idx[:,0];e['iy_new']=idx[:,1];e['iz_new']=idx[:,2]
        e['band']=np.searchsorted([1e3,1e4,1e5],e.energy_j.to_numpy(),side='right')
        if 'energy_band' in e and not np.array_equal(e.band,e.energy_band):raise ValueError('前阶段能级与重新计算不一致')
        e['flat_id']=np.where(inside,idx[:,0]+self.shape[2]*(idx[:,1]+self.shape[1]*idx[:,2]),-1)
        if 'voxel_id' in e and not np.array_equal(e.flat_id,e.voxel_id):raise ValueError('前阶段网格索引与新域不一致')
        self.events=e;self.start=e.day.min();self.end=e.day.max();self.calendar=pd.date_range(self.start,self.end)
        self.groups={d:g.copy() for d,g in e[e.inside].groupby('day')};self.empty=e.iloc[:0].copy()
        self.catalog_counts=e.groupby('day').size();self.status={d:'unknown' for d in self.calendar}
        status_path=self.root/'stage06_models/inputs/monitoring_status.csv'
        if status_path.exists():
            self.paths['monitoring_status']=status_path;s=pd.read_csv(status_path)
            if not {'day','status','source'}<=set(s):raise ValueError('监测表需day,status,source列')
            if len(s):
                s.day=pd.to_datetime(s.day).dt.normalize()
                if s.day.duplicated().any() or not set(s.status)<={'valid','invalid','unknown'}:raise ValueError('监测状态重复或非法')
                if s.loc[s.status!='unknown','source'].isna().any():raise ValueError('已确认的监测状态必须有来源')
                for r in s.itertuples():self.status[r.day]=r.status
        if cfg['label_policy'] not in ['observed_catalog','verified_only']:raise ValueError('label_policy非法')
        self.hashes={k:sha(p) for k,p in self.paths.items()}
        if cfg['auxiliary'] in ['G','MG']:
            gp=self.root/'stage04_coarse/outputs/static_geology_conditional.npz';self.hashes['geology']=sha(gp)
        if cfg['auxiliary'] in ['M','MG']:
            mp=self.root/'stage06_models/inputs/mining_positions.csv';self.hashes['mining']=sha(mp)
        cutoff=pd.Timestamp(self.domain['before_exclusive']).tz_localize(None)
        if pd.Timestamp(cfg['train_end'])+pd.Timedelta(days=1)<cutoff:raise ValueError('训练结束早于研究域拟合截止日，会把训练期之后的范围信息带入。')

    def group(self,day):return self.groups.get(pd.Timestamp(day),self.empty)
    def monitoring(self,day):return self.status.get(pd.Timestamp(day),'unknown')
    def target_days(self):
        c=self.cfg;h=c['history_days'];start=self.start+pd.Timedelta(days=h+(1 if c['exclude_catalog_boundary_days'] else 0))
        end=self.end-pd.Timedelta(days=1 if c['exclude_catalog_boundary_days'] else 0)
        days=pd.date_range(start,end);result={'train':[],'validation':[],'test':[]};excluded=[]
        te=pd.Timestamp(c['train_end']);ve=pd.Timestamp(c['validation_end']);gap=pd.Timedelta(days=c['split_gap_days'])
        if ve<=te or c['split_gap_days']<h:raise ValueError('需按时间递增划分，间隔不得小于历史窗')
        for d in days:
            status=self.monitoring(d);reason=None
            if status=='invalid':reason='monitoring_invalid'
            elif c['label_policy']=='verified_only' and status!='valid':reason='monitoring_unverified'
            if reason:excluded.append({'day':str(d.date()),'reason':reason});continue
            if d<=te:key='train'
            elif d>te+gap and d<=ve:key='validation'
            elif d>ve+gap:key='test'
            else:excluded.append({'day':str(d.date()),'reason':'split_gap'});continue
            result[key].append(d)
        if any(not v for v in result.values()):raise ValueError('某个时间分组没有有效目标日；verified_only要求实际监测状态，不能补造。')
        self.excluded=excluded
        return result

    def raw_grid(self,day):
        a=np.zeros((8,*self.shape),np.float32)
        if self.monitoring(day)=='invalid':return a
        g=self.group(day)
        if len(g):
            ix=(g.band.to_numpy(),g.iz_new.to_numpy(),g.iy_new.to_numpy(),g.ix_new.to_numpy())
            np.add.at(a,ix,1)
            np.add.at(a,(ix[0]+4,*ix[1:]),g.energy_j.to_numpy(np.float32))
        return a
    def target(self,day):return self.raw_grid(day)[:4]

def fit_scaler(cat,train_days):
    used=sorted({d-pd.Timedelta(days=k) for d in train_days for k in range(1,cat.cfg['history_days']+1)})
    values=[[] for _ in range(8)];global_values=[];energies=[]
    for d in used:
        a=cat.raw_grid(d).reshape(8,-1);global_values.append(np.log1p(a.sum(1,dtype=np.float64)))
        for c in range(8):values[c].extend(np.log1p(a[c,a[c]>0]).tolist())
        if cat.monitoring(d)!='invalid':energies.extend(np.log1p(cat.group(d).energy_j.to_numpy()).tolist())
    grid_scale=[max(float(np.quantile(v,.95)),1.) if v else 1. for v in values]
    global_scale=np.maximum(np.quantile(np.asarray(global_values),.95,axis=0),1).tolist()
    means=np.mean([cat.target(d).sum((1,2,3)) for d in train_days],axis=0).tolist()
    return {'grid_log_scale':grid_scale,'global_log_scale':global_scale,'event_log_energy_scale':max(float(np.quantile(energies,.95)),1.) if energies else 1.,
      'mean_daily_counts':means,'fit_target_start':str(min(train_days).date()),'fit_target_end':str(max(train_days).date()),
      'fit_history_latest':str(max(used).date()),'fit_uses_validation_or_test':False}

class AuxiliaryProvider:
    def __init__(self,cat):
        self.cat=cat;self.kind=cat.cfg['auxiliary'];self.geo=np.zeros((8,*cat.shape),np.float32);self.positions={}
        if self.kind not in ['none','M','G','MG']:raise ValueError('auxiliary只支持none/M/G/MG')
        if self.kind in ['G','MG']:
            if not cat.cfg['allow_conditional_geology']:raise ValueError('当前地质为条件版；启用时需配置allow_conditional_geology=true并保留限制说明。')
            with np.load(cat.root/'stage04_coarse/outputs/static_geology_conditional.npz',allow_pickle=False) as z:self.geo=z['static_features'].astype(np.float32)
            if self.geo.shape!=(8,*cat.shape) or not np.isfinite(self.geo).all():raise ValueError('地质张量形状或数值异常')
        if self.kind in ['M','MG']:
            p=cat.root/'stage06_models/inputs/mining_positions.csv';m=pd.read_csv(p)
            required={'source_day','face_u_m','v_min_m','v_max_m','available_at','position_valid','source'}
            if not required<=set(m):raise ValueError('采动接口字段不全，见README；不能直接复制旧250m距离数组')
            if not len(m):raise ValueError('采动位置表为空；M接口已实现，真实推进位置尚需按新坐标核对。')
            if m.source_day.duplicated().any():raise ValueError('重复采动日期')
            for r in m.to_dict('records'):
                r['available_at']=pd.Timestamp(r['available_at'])
                if r['available_at'].tzinfo is None:raise ValueError('available_at必须含时区')
                self.positions[pd.Timestamp(r['source_day']).normalize()]=r
        lo=np.asarray(cat.domain['min_xyz_m']);cell=np.asarray(cat.domain['cell_xyz_m'])
        self.u=lo[0]+(np.arange(cat.shape[2])+.5)*cell[0];self.v=lo[1]+(np.arange(cat.shape[1])+.5)*cell[1]
    def mining(self,frame_day):
        out=np.zeros((3,*self.cat.shape),np.float32)
        if self.kind not in ['M','MG']:return out
        day=pd.Timestamp(frame_day);source_day=day-pd.Timedelta(days=self.cat.cfg['mining_lag_days_from_frame']);r=self.positions.get(source_day)
        if not r or str(r['position_valid']).lower() not in ['true','1','1.0']:return out
        # 帧h描述完整h日；在h日结束时可获得h-1日报。预测D日最近帧为D-1，故最多D-2日报。
        if r['available_at']>(day+pd.Timedelta(days=1)).tz_localize('Asia/Shanghai'):return out
        vals=np.array([r['face_u_m'],r['v_min_m'],r['v_max_m']],float)
        if not np.isfinite(vals).all() or vals[1]>=vals[2]:raise ValueError('采动位置非法')
        du=self.u[None,:]-vals[0];dv=np.maximum(np.maximum(vals[1]-self.v,self.v-vals[2]),0)[:,None]
        out[0]=np.sqrt(du*du+dv*dv)/1000;out[1]=np.broadcast_to(du,(self.cat.shape[1],self.cat.shape[2]))/1000;out[2]=1
        return out

class DailyDataset(Dataset):
    def __init__(self,cat,days,scaler,aux=None):self.cat=cat;self.days=list(days);self.scaler=scaler;self.aux=aux or AuxiliaryProvider(cat)
    def __len__(self):return len(self.days)
    def __getitem__(self,i):
        c=self.cat;d=self.days[i];frames=[d-pd.Timedelta(days=k) for k in range(c.cfg['history_days'],0,-1)]
        grids=[];glob=[];sets=[];indices=[];flags=[];mining=[]
        lo=np.asarray(c.domain['min_xyz_m']);hi=np.asarray(c.domain['max_xyz_m']);cell=np.asarray(c.domain['cell_xyz_m'])
        for day in frames:
            raw=c.raw_grid(day);grids.append(np.log1p(raw)/np.asarray(self.scaler['grid_log_scale'],np.float32)[:,None,None,None])
            glob.append(np.log1p(raw.sum((1,2,3),dtype=np.float64))/self.scaler['global_log_scale'])
            status=c.monitoring(day);flags.append([float(c.catalog_counts.get(day,0)>0),float(status=='valid'),float(status!='unknown')])
            g=c.group(day) if status!='invalid' else c.empty
            xyz=g[['local_x_m','local_y_m','z_m']].to_numpy();coord=(xyz-lo)/(hi-lo)*2-1
            ijk=g[['ix_new','iy_new','iz_new']].to_numpy(dtype=np.int64);coarse=ijk//2
            offset=(xyz-lo-coarse*cell*2)/(cell*2)*2-1
            energy=np.log1p(g.energy_j.to_numpy())[:,None]/self.scaler['event_log_energy_scale'];band=np.eye(4)[g.band.to_numpy(int)]
            sets.append(np.concatenate([coord,offset,energy,band],axis=1).astype(np.float32))
            indices.append((coarse[:,0]+c.coarse[2]*(coarse[:,1]+c.coarse[1]*coarse[:,2])).astype(np.int64));mining.append(self.aux.mining(day))
        return {'grid':np.asarray(grids,np.float32),'global':np.asarray(glob,np.float32),'flags':np.asarray(flags,np.float32),
         'sets':sets,'indices':indices,'mining':np.asarray(mining,np.float32),'geology':self.aux.geo,
         'target':c.target(d),'date':str(d.date()),'target_record_present':bool(c.catalog_counts.get(d,0)>0),'target_monitoring':c.monitoring(d)}

def collate(items):
    B=len(items);T=len(items[0]['sets']);N=max(1,max(len(s) for x in items for s in x['sets']))
    tokens=np.zeros((B,T,N,11),np.float32);mask=np.zeros((B,T,N),bool);idx=np.zeros((B,T,N),np.int64)
    for b,x in enumerate(items):
        for t,s in enumerate(x['sets']):n=len(s);tokens[b,t,:n]=s;mask[b,t,:n]=True;idx[b,t,:n]=x['indices'][t]
    result={k:torch.from_numpy(np.stack([x[k] for x in items])) for k in ['grid','global','flags','mining','geology','target']}
    result.update(tokens=torch.from_numpy(tokens),event_mask=torch.from_numpy(mask),event_index=torch.from_numpy(idx),dates=[x['date'] for x in items],
      target_record_present=[x['target_record_present'] for x in items],target_monitoring=[x['target_monitoring'] for x in items])
    return result

def audit(cat,splits,out,scaler):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[];summary={}
    for name,days in splits.items():
        high=0;events=0;zero=0
        for d in days:
            g=cat.group(d);n=len(g);h=int((g.energy_j>=1e5).sum());events+=n;high+=h;present=cat.catalog_counts.get(d,0)>0;zero+=not present
            rows.append({'split':name,'target_day':str(d.date()),'history_start':str((d-pd.Timedelta(days=cat.cfg['history_days'])).date()),'history_end':str((d-pd.Timedelta(days=1)).date()),'events_in_domain':n,'high_energy':h,'catalog_record_present':bool(present),'monitoring':cat.monitoring(d)})
        summary[name]={'days':len(days),'start':str(min(days).date()),'end':str(max(days).date()),'events_in_domain':events,'high_energy':high,'zero_record_days':int(zero)}
    pd.DataFrame(rows).to_csv(out/'sample_lineage.csv',index=False,encoding='utf-8-sig');pd.DataFrame(cat.excluded).to_csv(out/'excluded_targets.csv',index=False,encoding='utf-8-sig')
    cat.events[~cat.events.inside].to_csv(out/'outside_domain_events.csv',index=False,encoding='utf-8-sig')
    result={'status':'PREPARED_NOT_TRAINED','grid_shape_ZYX':list(cat.shape),'events_all':len(cat.events),'events_inside':int(cat.events.inside.sum()),'outside_events':int((~cat.events.inside).sum()),
      'splits':summary,'label_policy':cat.cfg['label_policy'],'target':'次日四个能级的三维目录计数；非能量回归；非日内时间预测',
      'monitoring_verified_days':sum(v=='valid' for v in cat.status.values()),'domain':cat.domain,'scaler':scaler,'input_hashes':cat.hashes,
      'notes':['无记录日没有被标成监测有效；observed_catalog训练目录计数代理，另报有记录日子集评价。','2022年前历史定域，范围先于验证/测试阶段固定。','原始XYZ和能量未改写；域外事件不吸附。']}
    atomic_json(out/'data_audit.json',result);return result
