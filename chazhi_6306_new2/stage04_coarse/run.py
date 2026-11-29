"""生成粗岩性、共同网格比较和可接入模型的条件版静态张量，不训练模型。"""
import argparse, hashlib
from collections import Counter
import numpy as np
import pandas as pd
from core import ROOT,load,save,canonical_profiles,propose_bounds,grid_spec,grid_metrics,geology_field,aggregate_events


def execute(config_path, output):
    cfg=load(config_path);inp=ROOT/'inputs';out=output;out.mkdir(parents=True,exist_ok=True)
    collars=load(inp/'all_eight_collars.json');rows=load(inp/'all_eight_intervals.json');links=load(inp/'report_lithology_links.json')
    events=pd.read_csv(inp/'events_local.csv')
    if not events.event_id.is_unique:raise ValueError('事件ID重复')
    profiles,anchors=canonical_profiles(rows,collars,links,cfg)
    save(out/'canonical_profiles.json',profiles);pd.DataFrame(profiles).to_csv(out/'canonical_profiles.csv',index=False,encoding='utf-8-sig')
    save(out/'coal3_anchors.json',anchors);pd.DataFrame(anchors).to_csv(out/'coal3_anchors.csv',index=False,encoding='utf-8-sig')
    # 保存实际出现的所有映射，不把另一成果栏当成新的地层。
    mapping=pd.DataFrame(profiles).groupby(['used_lithology','class_id','class_name'],dropna=False).agg(records=('interval_id','size'),thickness_m=('interval_thickness_m','sum')).reset_index()
    mapping.to_csv(out/'lithology_mapping.csv',index=False,encoding='utf-8-sig')
    lo,hi,history=propose_bounds(events,cfg)
    proposal={'min_xyz_m':lo.tolist(),'max_xyz_m':hi.tolist(),'history_events_used':int(history.sum()),'before_exclusive':cfg['history_before_exclusive'],
              'buffer_xyz_m':cfg['buffer_xyz_m'],'rounding_xyz_m':cfg['common_bounds_snap_xyz_m'],
              'is_final_engineering_domain':False,'face_polygon_used':False,'later_events_used_to_choose_bounds':False}
    save(out/'working_domain.json',proposal)
    metrics=[];default=None
    for step in cfg['grid_candidates_xyz_m']:
        spec=grid_spec(lo,hi,step);m,inside,ijk,ids=grid_metrics(events,spec,history);metrics+=m
        name='x'.join(str(int(v)) for v in step);save(out/f'grid_{name}.json',spec)
        if step==cfg['default_cell_xyz_m']:default=(spec,inside,ijk,ids)
    if default is None:raise ValueError('默认网格未包含在候选列表')
    pd.DataFrame(metrics).to_csv(out/'grid_comparison.csv',index=False,encoding='utf-8-sig');save(out/'grid_comparison.json',metrics)
    spec,inside,ijk,ids=default
    assigned=events.drop(columns=['in_study_domain','ix','iy','iz','voxel_id'],errors='ignore').copy()
    assigned['in_working_domain']=inside;assigned[['ix','iy','iz']]=ijk;assigned['voxel_id']=ids;assigned['grid_id']=spec['grid_id']
    assigned.to_csv(out/'events_default_grid.csv',index=False,encoding='utf-8-sig')
    assigned.loc[~inside].to_csv(out/'outside_working_domain.csv',index=False,encoding='utf-8-sig')
    daily=aggregate_events(events,ids,cfg['energy_band_edges_j']);daily.to_csv(out/'daily_band_fields.csv',index=False,encoding='utf-8-sig')
    assert daily['count'].sum()==inside.sum()
    assert np.isclose(daily.energy_sum_j.sum(),events.loc[inside,'energy_j'].sum(),rtol=1e-12)
    feature=geology_field(profiles,collars,anchors,spec,cfg)
    np.savez_compressed(out/'static_geology_conditional.npz',**feature)
    features=feature['static_features'];unknown=features[4].ravel();flat=unknown[ids[inside]]
    assert np.isfinite(features).all() and np.allclose(features[:5].sum(0),1,atol=1e-6)
    profile_summary=pd.DataFrame(profiles).groupby(['borehole_id','class_name']).interval_thickness_m.sum().unstack(fill_value=0)
    profile_summary.to_csv(out/'borehole_class_thickness.csv',encoding='utf-8-sig')
    localdays=pd.to_datetime(events.timestamp,utc=True).dt.tz_convert('Asia/Shanghai').dt.date
    observed=pd.Series(localdays).value_counts();calendar=pd.DataFrame({'day':pd.date_range(min(localdays),max(localdays),freq='D').strftime('%Y-%m-%d')})
    calendar['catalog_events']=calendar.day.map({str(k):int(v) for k,v in observed.items()}).fillna(0).astype(int)
    calendar['monitoring_status']='unknown_from_catalog_alone';calendar.to_csv(out/'catalog_calendar.csv',index=False,encoding='utf-8-sig')
    manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(inp.glob('*')) if p.is_file()}
    manifest['config_sha256']=hashlib.sha256(config_path.read_bytes()).hexdigest();save(out/'input_manifest.json',manifest);save(out/'config_snapshot.json',cfg)
    summary={'status':'COARSE_PREPARATION_COMPLETE_CONDITIONAL_GEOLOGY','boreholes':len(collars),'canonical_interval_count':len(profiles),
             'coal3_anchor_count':len(anchors),'small_depth_discrepancy_rows_approximated':sum(r['small_discrepancy_approximated'] for r in profiles),
             'report_link_rows_used':sum(r['source_type'].startswith('report_') for r in profiles),
             'class_names':[r['name_cn'] for r in cfg['geology_classes']],'default_grid':spec,'working_domain':proposal,
             'all_events':len(events),'inside_events':int(inside.sum()),'outside_events':int((~inside).sum()),
             'daily_band_record_count':len(daily),'count_conservation':True,'energy_conservation':True,
             'static_shape_CZYX':list(features.shape),'static_fraction_sum_max_error':float(abs(features[:5].sum(0)-1).max()),
             'mean_unknown_fraction_over_domain':float(unknown.mean()),'mean_unknown_at_catalog_event_voxels_descriptive':float(flat.mean()),
             'conditional_z_offset_m':cfg['conditional_seismic_z_offset_m'],'vertical_hole_assumed':True,'z_datum_verified':False,
             'geology_as_of_availability_verified':False,'trained':False,
             'notes':['岩性比例是稀疏孔资料的厚度平均和局部距离加权代理，不是真实体积比例测量或类别概率。',
                      '默认50m立方网格先验指定；后期目录只作守恒与越界诊断，没有用于选择研究域。',
                      '未改变微震Z；地质标高按竖直孔与偏移0m显式假设生成，未宣称完成高程配准。',
                      '图件0.4—1.4m级差异保留来源；不要求逐项人工修复；未知层段不强填。']}
    save(out/'summary.json',summary)
    from plots import draw
    draw(out,profiles,collars,anchors,metrics,feature,spec,cfg,events)
    print('Default grid:',spec['shape_zyx'],spec['voxel_count'],'voxels; events inside/outside:',int(inside.sum()),int((~inside).sum()))
    print('Static shape:',features.shape,'; mean unknown at event voxels:',round(float(flat.mean()),4))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=str,default=str(ROOT/'config.json'));p.add_argument('--output',type=str,default=str(ROOT/'outputs'));a=p.parse_args()
    execute(__import__('pathlib').Path(a.config),__import__('pathlib').Path(a.output))
