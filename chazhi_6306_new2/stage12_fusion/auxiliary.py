"""采动时间可用性与地质坐标校验。未知信息保留缺失标记。"""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from .utils import read_json, sha


def mining_fields(path, calendar, domain, coarse, lag=1):
    if lag < 1:
        raise ValueError('采动资料至少滞后历史帧一天；预测 D 日最多用 D-2 日记录')
    field = np.zeros((len(calendar),3,*coarse), np.float32)
    trace = []
    records = {}
    if Path(path).exists():
        table = pd.read_csv(path)
        required = {'source_day','face_u_m','v_min_m','v_max_m','available_at','position_valid','source'}
        if not required <= set(table):raise ValueError('采动表字段不完整')
        for row in table.to_dict('records'):
            day = pd.Timestamp(row['source_day'])
            if pd.isna(day) or day.tzinfo is not None or day != day.normalize():raise ValueError('source_day 必须是无时区的 YYYY-MM-DD 日期')
            if day in records:raise ValueError('采动日期重复')
            valid_text = str(row['position_valid']).strip().lower()
            if valid_text not in ('true','false','1','0','1.0','0.0'):raise ValueError('position_valid 必须明确填写 true/false')
            row['valid'] = valid_text in ('true','1','1.0')
            if row['valid']:
                available = pd.Timestamp(row['available_at'])
                if pd.isna(available) or available.tzinfo is None:raise ValueError('有效采动记录 available_at 需要时区')
                xyz = np.array([row['face_u_m'],row['v_min_m'],row['v_max_m']], float)
                if not np.isfinite(xyz).all() or xyz[1]>=xyz[2]:raise ValueError('有效采动位置/线段非法')
                if pd.isna(row['source']) or not str(row['source']).strip():raise ValueError('有效采动记录需要来源')
                row['available'] = available
            records[day] = row
    lo = np.array(domain['min_xyz_m']);cell=np.array(domain['cell_xyz_m'])
    nx, ny, nz = domain['shape_xyz']
    xx = lo[0]+(np.arange(nx)+.5)*cell[0]
    yy = lo[1]+(np.arange(ny)+.5)*cell[1]
    for i, frame in enumerate(calendar):
        source_day = frame-pd.Timedelta(days=lag)
        cutoff = (frame+pd.Timedelta(days=1)).tz_localize('Asia/Shanghai')
        row = records.get(source_day)
        reason = 'missing_record'
        if row is not None:
            reason = 'invalid_position' if not row['valid'] else ('not_yet_available' if row['available']>cutoff else 'available')
        item = {'history_frame_day':str(frame.date()),'required_source_day':str(source_day.date()),'prediction_cutoff':cutoff.isoformat(),
                'status':reason,'source':str(row['source']) if row is not None else ''}
        if reason == 'available':
            du=xx[None,:]-float(row['face_u_m'])
            dv=np.maximum(np.maximum(float(row['v_min_m'])-yy,yy-float(row['v_max_m'])),0)[:,None]
            xy=np.stack([np.sqrt(du*du+dv*dv)/1000,np.broadcast_to(du,(ny,nx))/1000,np.ones((ny,nx))])
            full=np.broadcast_to(xy[:,None],(3,nz,ny,nx)).copy()
            field[i]=F.adaptive_avg_pool3d(torch.from_numpy(full)[None],coarse)[0].numpy()
            item.update(available_at=row['available'].isoformat(),face_u_m=float(row['face_u_m']))
        trace.append(item)
    return field, trace


def geology_fields(path, domain, coarse, summary, policy):
    if policy not in ('conditional','verified_only','off'):raise ValueError('geology_policy 非法')
    empty=np.zeros((8,*coarse),np.float32)
    if policy=='off':return empty,{'ready':False,'reason':'disabled'}
    if not Path(path).exists():return empty,{'ready':False,'reason':'missing_file'}
    with np.load(path,allow_pickle=False) as f:
        needed={'static_features','x_edges_m','y_edges_m','z_edges_m','conditional_only'}
        if not needed <= set(f.files):raise ValueError('地质文件缺少网格边界或状态元数据；禁止只按形状对齐')
        a=f['static_features'].astype(np.float32)
        expected=(8,*tuple(domain['shape_xyz'][::-1]))
        if a.shape!=expected or not np.isfinite(a).all():raise ValueError('地质维度/数值非法')
        for axis,lo,hi,n in zip('xyz',domain['min_xyz_m'],domain['max_xyz_m'],domain['shape_xyz']):
            e=f[axis+'_edges_m'];wanted=np.linspace(lo,hi,n+1)
            if e.shape!=wanted.shape or not np.allclose(e,wanted,rtol=0,atol=1e-6):raise ValueError('地质与预测网格坐标不一致：'+axis)
        conditional=bool(f['conditional_only'].item())
        names=f['channel_names'].tolist() if 'channel_names' in f else []
    expected_names=['coal_fraction','sandstone_fraction','mud_silt_fraction','other_mixed_fraction','unknown_fraction',
                    'relative_coal_height_scaled_masked','coal_surface_valid','nearest_borehole_distance_scaled']
    if names and names!=expected_names:raise ValueError('地质通道顺序改变，需显式适配，不能按旧语义解释')
    if (a[:5]<-1e-6).any() or (a[:5]>1+1e-6).any() or not np.allclose(a[:5].sum(0),1,atol=1e-5):raise ValueError('地质比例不守恒')
    if not np.isin(a[6],[0.,1.]).all() or (a[7]<0).any() or (a[7]>1).any():raise ValueError('地质有效标记/距离范围非法')
    verified=bool(summary.get('z_datum_verified')) and bool(summary.get('geology_as_of_availability_verified')) and not conditional
    info={'ready':policy=='conditional' or verified,'reason':'ready' if verified else 'conditional_only',
          'status':'verified' if verified else 'CONDITIONAL_EXPLORATORY',
          'z_datum_verified':bool(summary.get('z_datum_verified')),
          'geology_as_of_availability_verified':bool(summary.get('geology_as_of_availability_verified')),
          'mean_unknown_fraction':float(a[4].mean()),'channel_names':names,
          'note':'岩性比例为稀疏钻孔代理；不作为应力、真实危险等级或已验证地质体'}
    if not info['ready']:return empty,info
    # 无层位资料处相对高度必须中性；未知比例和距孔距离仍显式保留。
    a[5]*=a[6]
    return F.adaptive_avg_pool3d(torch.from_numpy(a)[None],coarse)[0].numpy(),info


def prepare_aux(ctx):
    cfg=ctx.cfg;root=ctx.root
    mining=root/cfg['mining_file'];geology=root/cfg['geology_file']
    mf,trace=mining_fields(mining,ctx.calendar,ctx.cat.domain,ctx.cat.coarse,cfg['mining_lag_days_from_frame'])
    gf,gi=geology_fields(geology,ctx.cat.domain,ctx.cat.coarse,read_json(ctx.cat.paths['stage04_summary']),cfg['geology_policy'])
    fractions={k:float(mf[ids-1,2,0,0,0].mean()) for k,ids in ctx.indices.items()}
    ready=all(x>=cfg['minimum_mining_last_frame_fraction'] for x in fractions.values())
    history_fraction={k:float(np.mean(mf[ids[:,None]-np.arange(7,0,-1)[None],2,0,0,0])) for k,ids in ctx.indices.items()}
    mining_info={'ready':ready,'reason':'ready' if ready else 'missing_or_insufficient_available_records',
                 'last_frame_available_fraction':fractions,'all_history_available_fraction':history_fraction,
                 'required_last_frame_fraction':cfg['minimum_mining_last_frame_fraction'],
                 'input_rows_used':sum(t['status']=='available' for t in trace),
                 'unique_face_positions':len({t['face_u_m'] for t in trace if 'face_u_m' in t}),
                 'note':'不前向填补、不插值、不用震源反推工作面位置；缺失由有效标记编码'}
    available={'N':True,'M':ready,'G':gi['ready'],'MG':ready and gi['ready']}
    groups=[{'variant':v,'enabled':available[v.split('_')[1]],
             'reason':'enabled' if available[v.split('_')[1]] else '辅助数据未达到可用条件'} for v in cfg['variants']]
    hashes={str(p.relative_to(root)):sha(p) if p.is_file() else None for p in (mining,geology)}
    return mf,gf,trace,{'mining':mining_info,'geology':gi,'groups':groups},hashes
