"""可追溯的等效地层及月度CAD/日报采动标定；均为条件性资料表达。"""
from pathlib import Path
import numpy as np
import pandas as pd
from core import VIEWS, dump

CLASS_NAMES=['未知/未定','煤层','相对硬岩代理','相对软岩代理']
CLASS_COLORS=['#e4e7eb','#414852','#d9b768','#9dbbc7']

def lithology_class(name):
    """岩性代理，不是UCS测量。粉砂岩不归入软岩；混合及松散层保留未知。"""
    n=str(name).strip()
    if n=='煤' or (n.endswith('煤') and '泥' not in n):return 1
    if n in ('无芯','nan','') or '互层' in n or '粘土质粉砂岩' in n or '泥质石灰岩' in n:return 0
    if n in ('石灰岩','粉砂岩','砾岩') or (n.endswith('砂岩') and '泥' not in n and '粘土' not in n):return 2
    if n.endswith('泥岩') or n.endswith('粘土岩'):return 3
    return 0

def fractions_for_intervals(rows, edges, top='top', bottom='bottom'):
    """垂向区间重叠积分，保留亚网格薄煤层，不用格心采样。"""
    edges=np.asarray(edges,float);f=np.zeros((len(edges)-1,4))
    for r in rows:
        c=int(r['coarse_class']);overlap=np.maximum(0,np.minimum(edges[1:],r[top])-np.maximum(edges[:-1],r[bottom]))
        if c:f[:,c]+=overlap/np.diff(edges)
    if (f.sum(-1)>1+1e-6).any():raise ValueError('层段重叠导致体积分数超过1')
    f[:,0]=np.maximum(0,1-f[:,1:].sum(-1))
    return f

def average_projections(volume,nt):
    """volume[Z,Y,X,C]体积分数沿缺省轴取均值；静态资料在T上重复。"""
    volume=np.asarray(volume,dtype=np.float64)
    xy=volume.mean(0);xz=volume.mean(1);yz=volume.mean(2)
    return {'XY':xy,'XZ':xz,'YZ':yz,
            'TX':np.repeat(volume.mean((0,1))[:,None,:],nt,axis=1),
            'TY':np.repeat(volume.mean((0,2))[:,None,:],nt,axis=1),
            'TZ':np.repeat(volume.mean((1,2))[:,None,:],nt,axis=1)}

def build_geology(profiles,anchors,collars,edges,out,mode='horizontal',layer_step=10.):
    out=Path(out);p=profiles.copy()
    p['coarse_class']=p.used_lithology.map(lithology_class)
    p['coarse_name']=p.coarse_class.map(dict(enumerate(CLASS_NAMES)))
    p['classification_basis']='lithology_proxy_not_measured_strength'
    p['mechanical_class_verified']=False
    p.to_csv(out/'coarse_interval_mapping.csv',index=False,encoding='utf-8-sig')
    mapping=p[['used_lithology','coarse_class','coarse_name','classification_basis','mechanical_class_verified']].drop_duplicates()
    mapping.to_csv(out/'lithology_mapping.csv',index=False,encoding='utf-8-sig')
    corrected=p[(p.coarse_class==1)&(p.class_id!=1)]
    corrected.to_csv(out/'coal_name_corrections.csv',index=False,encoding='utf-8-sig')
    anchors=anchors.copy();ref=float(anchors.conditional_coal_top_z_m.median());thick=float(anchors.coal_thickness_m.median())
    A=np.c_[anchors.u_m,anchors.v_m,np.ones(len(anchors))]
    coef=np.linalg.lstsq(A,anchors.conditional_coal_top_z_m,rcond=None)[0]
    anchors['plane_fitted_z_m']=A@coef
    anchors['plane_residual_m']=anchors.conditional_coal_top_z_m-anchors.plane_fitted_z_m
    anchors.to_csv(out/'coal_plane_fit.csv',index=False,encoding='utf-8-sig')
    # 只用有3上煤锚点的7孔建等效层序；第8孔保留原位资料，不猜测煤层深度。
    aligned=[]
    for a in anchors.itertuples():
        hole=p[p.borehole_id.astype(str).eq(str(a.borehole_id))].copy()
        hole['top']=hole.conditional_top_z_m-a.conditional_coal_top_z_m
        hole['bottom']=hole.conditional_bottom_z_m-a.conditional_coal_top_z_m
        aligned.extend(hole.to_dict('records'))
    lo=np.floor(min(r['bottom'] for r in aligned)/layer_step)*layer_step
    hi=np.ceil(max(r['top'] for r in aligned)/layer_step)*layer_step
    re=np.unique(np.r_[np.arange(lo,hi+layer_step*.5,layer_step),-thick,0.])
    support=[]
    for b in anchors.borehole_id.astype(str):
        support.append(fractions_for_intervals([r for r in aligned if str(r['borehole_id'])==b],re))
    support=np.stack(support);frac=support.mean(0)
    layers=[{'bottom_rel_m':float(re[i]),'top_rel_m':float(re[i+1]),'fractions':f.tolist(),
             'dominant_class':int(np.argmax(f)),
             'known_holes':int((support[:,i,0]<1-1e-7).sum())} for i,f in enumerate(frac)]
    pd.DataFrame([{'bottom_rel_m':r['bottom_rel_m'],'top_rel_m':r['top_rel_m'],
                   **{'f_'+n:float(r['fractions'][j]) for j,n in enumerate(['unknown','coal','hard','soft'])},
                   'known_holes':r['known_holes']} for r in layers]).to_csv(out/'equivalent_layers.csv',index=False,encoding='utf-8-sig')
    # 全部8孔原位分数仍独立保留，不把水平延伸的等效先验冒充钻孔观测。
    original=[]
    for b in collars.borehole_id.astype(str):
        rr=p[p.borehole_id.astype(str).eq(b)].rename(columns={'conditional_top_z_m':'top','conditional_bottom_z_m':'bottom'})
        original.append(fractions_for_intervals(rr.to_dict('records'),edges['Z']))
    np.savez_compressed(out/'observed_borehole_coarse.npz',fractions_BZC=np.stack(original),
                       hole_ids=collars.borehole_id.astype(str).to_numpy(dtype=str),class_names=np.array(CLASS_NAMES),
                       z_edges=edges['Z'],z_datum_verified=False,mechanical_class_verified=False)
    nx,ny,nz=[len(edges[k])-1 for k in 'XYZ'];vol=np.zeros((nz,ny,nx,4),float)
    # 每格4x4水平积分；水平模式精确，倾斜平面模式是显式数值近似。
    q=(np.arange(4)+.5)/4
    for iy in range(ny):
        for ix in range(nx):
            sample=np.zeros((nz,4))
            tops=[ref] if mode=='horizontal' else [coef[0]*(edges['X'][ix]+u*np.diff(edges['X'])[ix])+coef[1]*(edges['Y'][iy]+v*np.diff(edges['Y'])[iy])+coef[2] for u in q for v in q]
            for top in tops:
                f=np.zeros((nz,4))
                for layer in layers:
                    ov=np.maximum(0,np.minimum(edges['Z'][1:],top+layer['top_rel_m'])-np.maximum(edges['Z'][:-1],top+layer['bottom_rel_m']))/np.diff(edges['Z'])
                    f+=ov[:,None]*np.array(layer['fractions'])
                f[:,0]+=np.maximum(0,1-f.sum(1));sample+=f
            vol[:,iy,ix]=sample/len(tops)
    pr=average_projections(vol,len(edges['T'])-1)
    np.savez_compressed(out/'equivalent_geology.npz',fractions_ZYXC=vol.astype(np.float32),
                       **{'fractions_'+v:a.transpose(2,0,1).astype(np.float32) for v,a in pr.items()},
                       **{k+'_edges':e for k,e in edges.items()},class_names=np.array(CLASS_NAMES),
                       is_equivalent_prior=True,is_observed_3d_truth=False,mechanical_class_verified=False,z_datum_verified=False)
    meta={'mode':mode,'reference_coal_top_z_m':ref,'coal_thickness_m':thick,'relative_layer_step_m':layer_step,
          'anchor_holes':len(anchors),'all_holes':len(collars),'plane_coefficients_ax_by_c':coef.tolist(),
          'plane_rmse_m':float(np.mean(anchors.plane_residual_m**2)**.5),
          'coal_top_range_m':[float(anchors.conditional_coal_top_z_m.min()),float(anchors.conditional_coal_top_z_m.max())],
          'coal_name_corrections':len(corrected),'fraction_max_sum_error':float(np.max(np.abs(vol.sum(-1)-1))),
          'mechanical_class_verified':False,'z_datum_verified':False,'is_observed_3d_truth':False,
          'classification_note':'煤层独立；砂岩/粉砂岩/石灰岩/砾岩为相对硬岩代理，泥质/黏土岩为相对软岩代理；这不是实测强度分类。混合层、松散层、无芯保留未知。',
          'model_note':'7孔按3上煤顶板对齐，10m相对高程分箱，另保留0及-中位煤厚边界；逐孔厚度积分后等权平均。将此等效层序水平或按单平面延伸；分数保留孔间分歧和缺测。',
          'mechanical_caveat':'当地论文10.3389/feart.2022.933192表1同时列有UCS43.99及72.24MPa泥岩，粉砂岩107MPa；因此代理类别不能宣称实测软硬、关键层或统一力学阈值。没有用该论文层厚填补本项目缺芯。',
          'projection_rule':'静态ZYXC分数沿缺省空间轴平均；TX/TY/TZ沿T复制，无日内地质变化。',
          'horizontal_integration':'exact' if mode=='horizontal' else '4x4 midpoint quadrature per XY cell',
          'sources':['canonical_profiles.csv','coal3_anchors.csv','collars.csv'],
          'training_status':'可选的条件等效先验；历史可用性与力学分组尚未核实，不能自动当作已验证训练特征'}
    dump(out/'geology_model.json',meta)
    return {'meta':meta,'layers':layers,'colors':CLASS_COLORS,'names':CLASS_NAMES,
            'projections':{v:a.tolist() for v,a in pr.items()}}

def y_span(polygon,x):
    """竖直线与工作面多边形求交，采用最外端点作简化工作面线。"""
    p=np.asarray(polygon,float);ys=[]
    if not np.allclose(p[0],p[-1]):p=np.vstack([p,p[0]])
    for a,b in zip(p[:-1],p[1:]):
        if a[0]==b[0]:
            if np.isclose(x,a[0]):ys.extend([a[1],b[1]])
        elif min(a[0],b[0])<=x<=max(a[0],b[0]):ys.append(a[1]+(x-a[0])/(b[0]-a[0])*(b[1]-a[1]))
    if len(ys)<2:return None
    return float(min(ys)),float(max(ys))

def interpolate_short_gaps(series,max_gap=2):
    missing=series.isna()
    groups=missing.ne(missing.shift()).cumsum()
    lengths=missing.groupby(groups).transform('size')
    interpolated=series.interpolate(limit_area='inside')
    return series.where(~missing,interpolated.where(lengths<=max_gap))

def calibrate_mining(data,out):
    """33个有推进月份与33条贯穿工作面的CAD记录线按顺序配对，平移稳健标定。"""
    out=Path(out);lines=[]
    for r in data['cad']:
        a=np.asarray(r['xy']);span=np.ptp(a,axis=0);mid=a.mean(0)
        if r['layer']=='回采记录' and 0<mid[0]<1500 and 0<mid[1]<265 and span[1]>200 and span[0]<10:
            lines.append({'cad_mid_x_m':float(mid[0]),'cad_min_x_m':float(a[:,0].min()),'cad_max_x_m':float(a[:,0].max()),'source_handle':r['source_handle']})
    lines.sort(key=lambda r:r['cad_mid_x_m'])
    d=pd.DataFrame(data['production'].values()).sort_values('source_day')
    d['month']=d.source_day.str[:7];months=d.groupby('month').tail(1).copy()
    months=months[months.cumulative_m.diff().fillna(months.cumulative_m)>.1].reset_index(drop=True)
    if len(lines)!=len(months) or len(lines)<3:raise ValueError('月末推进记录与CAD线数量不匹配；请人工核对，不自动强配对')
    pairs=pd.concat([months[['source_day','cumulative_m']].reset_index(drop=True),pd.DataFrame(lines)],axis=1)
    pairs['offset_m']=pairs.cad_mid_x_m-pairs.cumulative_m
    offset=float(pairs.offset_m.median());pairs['residual_m']=pairs.offset_m-offset
    if pairs.residual_m.abs().max()>10:raise ValueError('月度CAD与累计进尺标定残差超过10m，停止自动生成')
    pairs['association_kind']='chronological_active_month_to_ordered_CAD_line_inferred'
    pairs.to_csv(out/'mining_monthly_calibration.csv',index=False,encoding='utf-8-sig')
    fp=next(f['geometry']['coordinates'][0] for f in data['polygons'] if f['properties']['id']=='6306_reference')
    daily=d.set_index('source_day').cumulative_m.reindex([r['day'] for r in data['calendar']])
    # 仅在两端均有已记录累计量的短缺口做回顾性插值；输出状态，不成为测量记录。
    interp=interpolate_short_gaps(daily,2);positions={};rows=[]
    for day,val in interp.items():
        observed=pd.notna(daily.loc[day]);row={'source_day':day,'cumulative_m':float(val) if pd.notna(val) else None,
            'chainage_status':'reported_valid' if observed else ('interpolated_retrospective' if pd.notna(val) else 'missing'),
            'position_kind':'cad_calibrated_proxy','survey_verified':False,'available_at':None,
            'source':'production_daily.csv + mining_monthly_calibration.csv'}
        if pd.notna(val):
            x=float(val+offset);span=y_span(fp,x)
            if span:
                row.update(face_u_m=x,v_min_m=span[0],v_max_m=span[1]);positions[day]=row
        rows.append(row)
    pd.DataFrame(rows).to_csv(out/'mining_positions_calibrated.csv',index=False,encoding='utf-8-sig')
    meta={'pairs':len(pairs),'formula':'face_x_m = cumulative_m + offset_m','offset_m':offset,
          'scale':1.,'scale_reason':'CAD already metrically registered; no free scale fitted',
          'rmse_m':float(np.mean(pairs.residual_m**2)**.5),'max_abs_residual_m':float(pairs.residual_m.abs().max()),
          'days':len(positions),'interpolated_days':sum(r['chainage_status']=='interpolated_retrospective' for r in rows),
          'missing_days':sum('face_u_m' not in r for r in rows),'survey_verified':False,
          'association_note':'有推进月份按时间与贯穿6306工作面的CAD回采线按X顺序一一配对；配对为推定，月度残差用于检查内部一致性，不是测量精度。',
          'time_semantics':'当日累计进尺对应当日记录位置；日内时刻未知，TX显示日级位置参照，不表示全天工作面实际不动。',
          'training_status':'回顾性重建；未核实历史发布时间。未自动加入未来目标日模型输入。'}
    dump(out/'mining_calibration.json',meta)
    return positions,meta

def augment(package,paths,out,mode='horizontal'):
    out=Path(out);aux=out/'auxiliary'
    package['geology']=build_geology(pd.read_csv(paths['canonical_profiles.csv']),pd.read_csv(paths['coal3_anchors.csv']),
                                    pd.read_csv(paths['collars.csv']),{k:np.asarray(v) for k,v in package['edges'].items()},aux,mode)
    positions,meta=calibrate_mining(package,aux)
    # 若当前项目有显式有效位置，按日优先采用原来源；不将推定位置写回原始位置表。
    positions.update(package['positions']);package['positions']=positions;package['mining_calibration']=meta
    dump(out/'view_data.json',package)
    return package
