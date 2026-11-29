"""粗地质背景与网格：保留来源、未知和边界外事件。"""
import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay, distance
from scipy.interpolate import LinearNDInterpolator

ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def classify(text, state='', split=False):
    text = (text or '').strip()
    if state == 'no_core' or text == '无芯' or not text:
        return 0
    if split or '互层' in text:
        return 4
    if text == '煤' or ('煤' in text and '岩' not in text):
        return 1
    if any(x in text for x in ['泥岩', '粉砂岩', '粘土岩']):
        return 3
    if '砂岩' in text:
        return 2
    return 4


def canonical_profiles(rows, collars, links, config):
    """每孔只选一套主栏；微小层厚差用累计孔深表达，不改原始记录。"""
    cby = {c['borehole_id']: c for c in collars}
    lby = {r['interval_id']: r for r in links} if config['use_traceable_report_links'] else {}
    selected, anchors = [], []
    for hole, bank in config['canonical_bank_by_hole'].items():
        previous = 0.0
        for raw in sorted((r for r in rows if r['borehole_id']==hole and r['bank']==bank), key=lambda r:r['row_order']):
            bottom = float(raw['bottom_depth_m'])
            if bottom <= previous:
                raise ValueError(f'累计孔深不递增: {raw["interval_id"]}')
            top = previous; previous = bottom
            text = raw['lithology_text'] or raw['coal_name']
            source = 'dxf_text_or_coal_marker'
            link = lby.get(raw['interval_id'])
            if link and not raw['lithology_text']:
                if abs(link['top_depth_m']-top)>0.01 or abs(link['bottom_depth_m']-bottom)>0.01:
                    raise ValueError('报告关联层段不匹配: '+raw['interval_id'])
                text=link['proposed_report_lithology']; source='report_table_link_provisional'
            split=raw['thickness_method']=='sum_of_split_printed_components'
            code=classify(text,raw['lithology_state'],split)
            delta=float(raw['continuity_gap_m'])
            if abs(delta)>config['small_depth_discrepancy_tolerance_m']:
                code=0;source+=';large_depth_discrepancy_unknown'
            z=cby[hole]['collar_elevation_m']+config['conditional_seismic_z_offset_m']
            row={'interval_id':raw['interval_id'],'borehole_id':hole,'bank':bank,
                 'raw_lithology':raw['lithology_text'],'used_lithology':text,'class_id':code,
                 'class_name':config['geology_classes'][code]['name_cn'],
                 'top_depth_m':top,'bottom_depth_m':bottom,'interval_thickness_m':bottom-top,
                 'source_printed_thickness_m':raw['printed_thickness_m'],
                 'source_depth_gap_m':delta,'small_discrepancy_approximated':abs(delta)>1e-4 and code!=0,
                 'conditional_top_z_m':z-top,'conditional_bottom_z_m':z-bottom,
                 'source_type':source,'source_dxf':raw['source_file'],'source_sha256':raw['source_sha256'],
                 'report_source':link if source.startswith('report_') else None,
                 'is_observed_3d_truth':False}
            selected.append(row)
            if raw['coal_name']=='3上煤' or raw['lithology_text']=='3上煤':
                anchors.append({'borehole_id':hole,'u_m':cby[hole]['local_u_m'],'v_m':cby[hole]['local_v_m'],
                                'conditional_coal_top_z_m':z-top,'coal_thickness_m':bottom-top,
                                'source_interval_id':raw['interval_id']})
    return selected, anchors


def propose_bounds(events, config):
    times=pd.to_datetime(events.timestamp, utc=True)
    history=times<pd.Timestamp(config['history_before_exclusive']).tz_convert('UTC')
    xyz=events.loc[history,['local_x_m','local_y_m','z_m']].to_numpy(float)
    if not len(xyz): raise ValueError('历史期为空')
    snap=np.array(config['common_bounds_snap_xyz_m'],float);buf=np.array(config['buffer_xyz_m'],float)
    lo=np.floor((xyz.min(0)-buf)/snap)*snap;hi=np.ceil((xyz.max(0)+buf)/snap)*snap
    return lo,hi,history.to_numpy()


def grid_spec(lo, hi, step):
    lo=np.asarray(lo,float);hi=np.asarray(hi,float);step=np.asarray(step,float)
    exact=(hi-lo)/step;shape=np.rint(exact).astype(int)
    if np.any(step<=0) or np.any(shape<=0) or not np.allclose(exact,shape):raise ValueError('网格不能整除共同边界')
    spec={'min_xyz_m':lo.tolist(),'max_xyz_m':hi.tolist(),'cell_xyz_m':step.tolist(),'shape_xyz':shape.tolist(),
          'shape_zyx':shape[::-1].tolist(),'voxel_count':int(np.prod(shape)),
          'index_order':'id = ix + nx*(iy + ny*iz); tensor=[C,Z,Y,X]',
          'boundary_rule':'[min,max)，全局max计入最后格；越界保持-1，不吸附',
          'status':'HISTORY_BASED_WORKING_DOMAIN_NOT_FINAL_ENGINEERING_DOMAIN'}
    spec['grid_id']=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
    return spec


def assign(xyz, spec):
    xyz=np.asarray(xyz,float);lo=np.array(spec['min_xyz_m']);hi=np.array(spec['max_xyz_m']);step=np.array(spec['cell_xyz_m']);shape=np.array(spec['shape_xyz'])
    inside=np.isfinite(xyz).all(1)&(xyz>=lo).all(1)&(xyz<=hi).all(1)
    ijk=np.full(xyz.shape,-1,dtype=np.int64)
    a=np.floor((xyz[inside]-lo)/step).astype(np.int64)
    # 只有已验证在域内的全局上边界可归到最后一格。
    ijk[inside]=np.minimum(a,shape-1)
    ids=np.full(len(xyz),-1,dtype=np.int64);i=ijk[inside]
    ids[inside]=i[:,0]+shape[0]*(i[:,1]+shape[1]*i[:,2])
    return inside,ijk,ids


def axis_edges(spec):
    return [np.linspace(a,b,n+1) for a,b,n in zip(spec['min_xyz_m'],spec['max_xyz_m'],spec['shape_xyz'])]


def bin_profile(profile, z_edges):
    """厚度重叠积分保留薄煤层；返回[Z,unknown/coal/sand/mud/other]。"""
    z_edges=np.asarray(z_edges,float);height=np.diff(z_edges)
    fractions=np.zeros((len(height),5));fractions[:,0]=1.0
    for r in profile:
        if r['class_id']==0:continue
        overlap=np.maximum(0,np.minimum(z_edges[1:],r['conditional_top_z_m'])-np.maximum(z_edges[:-1],r['conditional_bottom_z_m']))/height
        fractions[:,r['class_id']]+=overlap;fractions[:,0]-=overlap
    if fractions.min()<-1e-8 or not np.allclose(fractions.sum(1),1):raise ValueError('岩性区间重叠或比例不守恒')
    fractions[abs(fractions)<1e-12]=0
    return fractions


def idw_weights(query, points, k=3, power=2, radius=np.inf):
    d=distance.cdist(np.asarray(query),np.asarray(points));order=np.argsort(d,axis=1)[:,:min(k,len(points))]
    near=np.take_along_axis(d,order,axis=1);w=np.where(near<=radius,1/np.maximum(near,1e-8)**power,0.)
    exact=near[:,0]<1e-7
    w[exact]=0.;w[exact,0]=1.
    denom=w.sum(1,keepdims=True);w=np.divide(w,denom,out=np.zeros_like(w),where=denom>0)
    return order,w,d.min(1)


def geology_field(profiles, collars, anchors, spec, config):
    x,y,z=axis_edges(spec);xc=(x[1:]+x[:-1])/2;yc=(y[1:]+y[:-1])/2;zc=(z[1:]+z[:-1])/2
    xx,yy=np.meshgrid(xc,yc);query=np.c_[xx.ravel(),yy.ravel()]
    points=np.array([[c['local_u_m'],c['local_v_m']] for c in collars]);names=[c['borehole_id'] for c in collars]
    perhole=np.array([bin_profile([r for r in profiles if r['borehole_id']==h],z) for h in names])
    order,w,nearest=idw_weights(query,points,config['idw_k'],config['idw_power'],config['lithology_support_radius_m'])
    in_hull=Delaunay(points).find_simplex(query)>=0
    valid=(w.sum(1)>0)&(in_hull if config['lithology_only_inside_eight_hole_hull'] else True)
    # 无芯/未钻达参与加权并保留未知，不能只对已知岩性重新归一化。
    frac=np.einsum('qk,qkzc->zqc',w,perhole[order])
    frac[:,~valid,:]=0;frac[:,~valid,0]=1
    axy=np.array([[a['u_m'],a['v_m']] for a in anchors]);az=np.array([a['conditional_coal_top_z_m'] for a in anchors])
    coal=np.asarray(LinearNDInterpolator(axy,az)(query));coal_valid=np.isfinite(coal)
    relative=zc[:,None]-coal[None,:]
    relative=np.where(coal_valid[None,:],relative/config['relative_height_scale_m'],0.)
    ny,nx=xx.shape;nz=len(zc)
    # 类别编号是索引，神经网络输入用比例通道，避免把类别编号当成连续强度。
    channels=[frac[:,:,i] for i in [1,2,3,4,0]]+[relative,np.broadcast_to(coal_valid,(nz,len(query))).astype(float),np.broadcast_to(np.minimum(nearest/config['lithology_support_radius_m'],1),(nz,len(query)))]
    data=np.stack(channels).reshape(8,nz,ny,nx).astype(np.float32)
    return {'static_features':data,'coal_top_conditional_z_m':coal.reshape(ny,nx),'coal_surface_valid':coal_valid.reshape(ny,nx),
            'lithology_xy_supported':valid.reshape(ny,nx),'nearest_borehole_distance_m':nearest.reshape(ny,nx),
            'idw_source_hole_indices':order.reshape(ny,nx,-1),'idw_weights':w.reshape(ny,nx,-1),
            'per_hole_fractions':perhole,'x_edges_m':x,'y_edges_m':y,'z_edges_m':z,
            'borehole_names':np.array(names),'channel_names':np.array(config['static_channel_order']),
            'grid_id':np.array(spec['grid_id']),'conditional_only':np.array(True)}


def aggregate_events(events, ids, edges):
    d=events.loc[ids>=0,['event_id','timestamp','energy_j']].copy();d['voxel_id']=ids[ids>=0]
    d['day']=pd.to_datetime(d.timestamp,utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d')
    d['energy_band']=np.searchsorted(np.array(edges),d.energy_j.to_numpy(),side='right')
    result=d.groupby(['day','voxel_id','energy_band'],as_index=False).agg(count=('event_id','size'),energy_sum_j=('energy_j','sum'),energy_max_j=('energy_j','max'))
    return result


def grid_metrics(events, spec, history_mask):
    inside,ijk,ids=assign(events[['local_x_m','local_y_m','z_m']],spec)
    out=[]
    for label,mask in [('history_before_cutoff',history_mask),('later_descriptive_only',~history_mask),('all_descriptive_only',np.ones(len(events),bool))]:
        chosen=mask&inside;sub=events.loc[chosen,['timestamp','energy_j']].copy();sub['voxel_id']=ids[chosen]
        sub['day']=pd.to_datetime(sub.timestamp,utc=True).dt.tz_convert('Asia/Shanghai').dt.strftime('%Y-%m-%d')
        daily=sub.groupby(['day','voxel_id']).size();hi=sub[sub.energy_j>=100000].groupby(['day','voxel_id']).size()
        occupied=int(sub.voxel_id.nunique())
        out.append({'grid_id':spec['grid_id'],'cell_size':'x'.join(str(int(v)) for v in spec['cell_xyz_m']),
                    'subset':label,'voxel_count':spec['voxel_count'],'event_count':int(mask.sum()),'inside_events':int(chosen.sum()),
                    'outside_events':int((mask&~inside).sum()),'outside_high_events':int((mask&~inside&(events.energy_j.to_numpy()>=100000)).sum()),
                    'occupied_voxels_over_period':occupied,'period_empty_voxel_fraction':1-occupied/spec['voxel_count'],
                    'multi_event_day_voxel_groups':int((daily>1).sum()),'events_in_multi_event_groups':int(daily[daily>1].sum()),
                    'event_in_multi_event_fraction':float(daily[daily>1].sum()/max(1,len(sub))),
                    'high_event_count_inside':int(hi.sum()),'multi_high_day_voxel_groups':int((hi>1).sum()),
                    'float32_8channel_one_frame_MiB':spec['voxel_count']*8*4/(1024**2)})
    return out,inside,ijk,ids
