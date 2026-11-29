"""构造6306每日六视图标签、资料叠加示意和论文图。"""
from pathlib import Path
import argparse,json,sys,shutil
import numpy as np
import pandas as pd
from core import *
from production_clean import clean_reports

HERE=Path(__file__).resolve().parent

def source_paths(root):
    m={
      'events_local.csv':'6306_stage02_registration_v3/inputs/events_local.csv',
      'registered_labels.csv':'6306_stage02_registration_v3/results/registered_labels.csv',
      'cad_registration.json':'6306_stage02_registration_v3/results/cad_registration.json',
      'project.json':'config/project.json',
      'domain.json':'stage05_domain/outputs/observation_domain_v1.json',
      'engineering_polygons.geojson':'stage05_domain/outputs/engineering_reference_polygons.geojson',
      'canonical_profiles.csv':'stage04_coarse/outputs/canonical_profiles.csv',
      'collars.csv':'stage03_boreholes_batch2/outputs/all_eight_collars.csv',
      'coal3_anchors.csv':'stage04_coarse/outputs/coal3_anchors.csv',
      'geology_summary.json':'stage04_coarse/outputs/summary.json',
      'reports_raw.csv':'data/raw/production/reports_raw.csv',
      'production_source.json':'data/raw/production/source.json',
    }
    paths={k:(root/v if (root/v).is_file() else HERE/'sources'/k) for k,v in m.items()}
    return paths

def live_catalog(root,paths):
    rawpath=root/'data/raw/6306_all.csv'
    if not rawpath.is_file():return pd.read_csv(paths['events_local.csv']),{'mode':'bundled_project_snapshot','file':str(paths['events_local.csv']),'sha256':sha(paths['events_local.csv'])}
    # Existing project parsers provide date/time semantics. Energy is deliberately not a filter.
    sys.path.insert(0,str(root))
    from src6306.catalog import parse_day,parse_time,ALIASES
    cfg=readj(paths['project.json']); raw=pd.read_csv(rawpath);mapping={}
    for key in ('date','time','x','y','z'):
        explicit=cfg['catalog'].get('columns',{}).get(key)
        found=[explicit] if explicit else [x for x in ALIASES[key] if x in raw]
        if len(found)!=1:raise ValueError('无法唯一确定原始列：'+key)
        mapping[key]=found[0]
    records=[];invalid=[]
    for i,r in raw.iterrows():
        try:
            stamp=(parse_day(r[mapping['date']],cfg['catalog'].get('date_format'))+parse_time(r[mapping['time']])).tz_localize(cfg['catalog']['timezone'])
            xyz=np.array([r[mapping[k]] for k in ('x','y','z')],float)
            if not np.isfinite(xyz).all():raise ValueError('坐标非有限')
            records.append({'source_row':i+2,'timestamp':stamp,'world_x_m':xyz[0],'world_y_m':xyz[1],'z_m':xyz[2]})
        except (ValueError,TypeError) as exc:invalid.append({'source_row':i+2,'reason':str(exc)})
    if invalid:raise ValueError('原始目录有无效日期/时刻/坐标；未静默删除：'+str(invalid[:15]))
    e=pd.DataFrame(records);tr=cfg['transform'];theta=np.deg2rad(tr['clockwise_degrees']);c,s=np.cos(theta),np.sin(theta)
    xy=(e[['world_x_m','world_y_m']].to_numpy()-tr['origin_world_xy_m'])@np.array([[c,-s],[s,c]])
    e['local_x_m']=xy[:,0];e['local_y_m']=xy[:,1]
    e['event_id']=['source_row_'+str(i) for i in e.source_row]
    return e,{'mode':'current_project_raw','file':str(rawpath),'sha256':sha(rawpath),'rows':len(raw),'energy_filter':False,'deduplication':'none; every source row retained'}

def load_cad(root):
    live=root/'6306_stage02_registration_v3/results/registered_geometry.jsonl'
    if not live.is_file():return readj(HERE/'sources/cad_elements.json')
    out=[]
    for line in live.read_text(encoding='utf-8-sig').splitlines():
        r=json.loads(line)
        if '断层' not in r['layer'] and r['layer'] not in ('工作面回采记录','回采记录'):continue
        out.append({'source_handle':r['top_handle'],'trace':r['trace'],'layer':r['layer'],'type':r['type'],'xy':r['face_local_uv_m']})
    return out

def geology_profile(profiles,collars,z_edges):
    # Explicit conditional drawing conversion only; known holes all retain their own layer columns.
    fractions=np.zeros((len(collars),len(z_edges)-1,5),float)
    for i,b in enumerate(collars.borehole_id.astype(str)):
        p=profiles[profiles.borehole_id.astype(str).eq(b)]
        for r in p.itertuples():
            overlap=np.maximum(0,np.minimum(z_edges[1:],r.conditional_top_z_m)-np.maximum(z_edges[:-1],r.conditional_bottom_z_m))
            fractions[i,:,int(r.class_id)]+=overlap/np.diff(z_edges)
        if (fractions[i].sum(1)>1+1e-5).any():raise ValueError('钻孔层段重叠：'+b)
        fractions[i,:,0]=np.maximum(0,1-fractions[i,:,1:].sum(1))
    return fractions

def mine_positions(root):
    p=root/'stage06_models/inputs/mining_positions.csv'
    if not p.is_file():return []
    m=pd.read_csv(p);out=[]
    for r in m.to_dict('records'):
        if str(r.get('position_valid','')).lower() not in ('true','1','1.0'):continue
        vals=np.array([r['face_u_m'],r['v_min_m'],r['v_max_m']],float)
        if not np.isfinite(vals).all() or vals[1]>=vals[2] or not str(r.get('source','')).strip():raise ValueError('采动坐标记录非法')
        out.append({k:r[k] for k in ['source_day','face_u_m','v_min_m','v_max_m','source']})
    return out

def build(root,out,time_step=1.):
    paths=source_paths(root);out.mkdir(parents=True,exist_ok=True)
    domain=readj(paths['domain.json']);edges=edges_for(domain,time_step)
    events,origin=live_catalog(root,paths);e=prepare_events(events,edges)
    cal=pd.date_range(e.day.min(),e.day.max()).strftime('%Y-%m-%d').tolist()
    counts=e.groupby('day').size();inside=e[e.inside_label_domain].groupby('day').size()
    calendar=pd.DataFrame({'day':cal});calendar['events']=calendar.day.map(counts).fillna(0).astype(int)
    calendar['inside_events']=calendar.day.map(inside).fillna(0).astype(int);calendar['outside_events']=calendar.events-calendar.inside_events
    calendar['catalog_day_status']=np.where(calendar.events.gt(0),'events_recorded','no_catalog_record')
    calendar['monitoring_completeness']='unknown'
    calendar.to_csv(out/'calendar.csv',index=False,encoding='utf-8-sig')
    keep=['event_id','source_row','timestamp','day','T','X','Y','Z','iT','iX','iY','iZ','inside_label_domain']
    e[keep].to_csv(out/'events_projected.csv',index=False,encoding='utf-8-sig')
    e.loc[~e.inside_label_domain,keep].to_csv(out/'outside_label_domain.csv',index=False,encoding='utf-8-sig')
    lab=out/'labels/daily';lab.mkdir(parents=True,exist_ok=True)
    grouped={d:g for d,g in e.groupby('day')};checks=[]
    for day in cal:
        d=grouped.get(day,e.iloc[:0]);arr,ind,n=six_counts(d,edges)
        payload={'count_'+v:a for v,a in arr.items()}
        payload.update({'occupancy_'+v:(a>0).astype(np.uint8) for v,a in arr.items()})
        payload.update({k+'_edges':v for k,v in edges.items()})
        payload.update(sparse_TZYX=ind,sparse_counts=n,day=np.array(day),
                       total_catalog_events=np.array(len(d)),inside_events=np.array(int(d.inside_label_domain.sum())),
                       outside_events=np.array(int((~d.inside_label_domain).sum())),monitoring_completeness=np.array('unknown'))
        np.savez_compressed(lab/f'{day}.npz',**payload)
        # Read back saved numerical data; checks do not just inspect the in-memory arrays.
        with np.load(lab/f'{day}.npz',allow_pickle=False) as f:
            assert_consistent({v:f['count_'+v] for v in VIEWS},int(d.inside_label_domain.sum()))
            for v in VIEWS:
                if not np.array_equal(f['occupancy_'+v],f['count_'+v]>0):raise AssertionError('占据标签错误')
        checks.append({'day':day,'count_conserved':True,'marginals_equal':True,'occupancy_correct':True})
    pd.DataFrame(checks).to_csv(out/'label_validation.csv',index=False)
    make_sequence_index(cal).to_csv(out/'samples_7to1.csv',index=False,encoding='utf-8-sig')
    aux=out/'auxiliary';aux.mkdir(exist_ok=True)
    raw=pd.read_csv(paths['reports_raw.csv'],dtype=str);prod,row_audit,pa=clean_reports(raw)
    # Restore unknowns from the former training-oriented neutral zero to NaN in published tables.
    prod.loc[prod.advance_valid.eq(0),'advance_m']=np.nan
    prod.loc[prod.chainage_valid.eq(0),'cumulative_m']=np.nan
    prod.to_csv(aux/'production_daily.csv',index=False,encoding='utf-8-sig');row_audit.to_csv(aux/'production_source_rows.csv',index=False,encoding='utf-8-sig')
    dump(aux/'production_audit.json',pa)
    profiles=pd.read_csv(paths['canonical_profiles.csv']);collars=pd.read_csv(paths['collars.csv'])
    fractions=geology_profile(profiles,collars,edges['Z'])
    np.savez_compressed(aux/'conditional_borehole_profiles.npz',fractions_BZC=fractions,
                       hole_ids=collars.borehole_id.astype(str).to_numpy(dtype=str),z_edges=edges['Z'],
                       class_names=np.array(['未知','煤','砂岩','泥岩/粉砂岩','其他/互层']),
                       z_datum_verified=np.array(False),vertical_hole_assumed=np.array(True))
    positions=mine_positions(root);dump(aux/'verified_source_positions.json',positions)
    polygons=readj(paths['engineering_polygons.geojson']);cad=load_cad(root)
    # Drawing view only includes CAD elements touching fixed displayed extent.
    bounds={k:[float(edges[k][0]),float(edges[k][-1])] for k in 'XYZ'}
    bounds['X'][1]=max(bounds['X'][1],float(np.ceil(e.X.max()/50)*50))
    bounds['X'][0]=min(bounds['X'][0],float(np.floor(e.X.min()/50)*50))
    for k in 'YZ':bounds[k]=[min(bounds[k][0],float(np.floor(e[k].min()/50)*50)),max(bounds[k][1],float(np.ceil(e[k].max()/50)*50))]
    bounds['T']=[0,24]
    cad=[r for r in cad if np.all(np.max(r['xy'],axis=0)>[bounds['X'][0],bounds['Y'][0]]) and np.all(np.min(r['xy'],axis=0)<[bounds['X'][1],bounds['Y'][1]])]
    dump(aux/'cad_reference_elements.json',cad)
    labels=pd.read_csv(paths['registered_labels.csv'])
    fault_labels=labels[labels.layer.str.contains('断层',na=False)&labels.local_u_m.between(*bounds['X'])&labels.local_v_m.between(*bounds['Y'])]
    fault_labels.to_csv(aux/'fault_annotations.csv',index=False,encoding='utf-8-sig')
    mining_labels=labels[labels.layer.isin(['回采记录','工作面回采年度'])&labels.local_u_m.between(0,1500)&labels.local_v_m.between(0,265)]
    mining_labels.to_csv(aux/'mining_cad_annotations.csv',index=False,encoding='utf-8-sig')
    # Spatial labels are independent of all engineering features; data is never painted into labels.
    dumpsafe=lambda frame:json.loads(frame.to_json(orient='records',force_ascii=False))
    package={'calendar':calendar.to_dict('records'),'bounds':bounds,'edges':{k:v.tolist() for k,v in edges.items()},'label_bounds':{a:edges[a][[0,-1]].tolist() for a in 'XYZ'},
             'events':{d:g[['T','X','Y','Z','source_row','inside_label_domain']].to_numpy(float).tolist() for d,g in e.groupby('day')},
             'polygons':polygons['features'],'cad':cad,
             'collars':dumpsafe(collars[['borehole_id','local_u_m','local_v_m']]),
             'profiles':dumpsafe(profiles[['borehole_id','class_id','used_lithology','conditional_top_z_m','conditional_bottom_z_m']]),
             'z_edges':edges['Z'].tolist(),'geology_z_support':fractions.mean(0).tolist(),
             'production':{r['source_day']:r for r in dumpsafe(prod)},'positions':{r['source_day']:r for r in positions},
             'fault_labels':dumpsafe(fault_labels[['text','local_u_m','local_v_m']]),
             'mining_labels':dumpsafe(mining_labels[['text','local_u_m','local_v_m','layer']])}
    (out/'view_data.json').write_text(json.dumps(package,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    total_check={'days':len(cal),'catalog_events':len(e),'inside_label_domain':int(e.inside_label_domain.sum()),
                 'outside_label_domain':int((~e.inside_label_domain).sum()),'zero_record_days':int(calendar.events.eq(0).sum()),
                 'per_day_files_reread':len(checks),'all_six_counts_conserved':True,'all_shared_marginals_equal':True,
                 'time_bin_hours':time_step,'model_trained':False,'predictions_computed':False,
                 'label_type':'raw_event_count_and_occupancy','interpolation':False,'energy_used':False,
                 'daily_face_position_records':len(positions),'boreholes':len(collars),'layer_intervals':len(profiles),
                 'cad_fault_graphical_elements':sum('断层' in x['layer'] for x in cad),
                 'cad_mining_graphical_elements':sum(x['layer'] in ('工作面回采记录','回采记录') for x in cad),
                 'raw_production_rows':len(raw),'production_days':len(prod),'production_audit':pa,
                 'display_uses_full_catalog_extent':True,'label_grid_uses_full_catalog_extent':False,
                 'source_catalog':origin,'engineering_asof':'2024-04 retrospective CAD; not certified historical availability',
                 'z_datum_verified':False,'fault_3d_surface_available':False}
    dump(out/'verification.json',total_check)
    dump(out/'source_manifest.json',{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()})
    dump(out/'data_contract.json',{'views':{v:{'horizontal':h,'vertical':w,'array_order':[w,h],'shape':[len(edges[w])-1,len(edges[h])-1]} for v,(h,w) in VIEWS.items()},
         'label_domain':domain,'day_interval':'[00:00, next 00:00), Asia/Shanghai','time':'actual hours since local midnight; no shifting or invented times',
         'sparse_index_order':['T','Z','Y','X'],'count_unit':'events/bin','occupancy_rule':'count>0 AFTER projection; never sum binary occupancies',
         'empty_day':'zero recorded events; monitoring state unknown; not proven physical quiet',
         'engineering_labels_separate':True,'history_days':7,'target_days':1,'split':'unassigned',
         'image_use':'paper display; train from NPZ, never PNG','same_day_production':'retrospective illustration only; NOT automatically known at forecast issue time',
         'static_geology':'projected conditional borehole profiles, not reconstructed 3D strata',
         'faults':'2D CAD graphics incl symbols; no inferred fault surface or 3D distance','ideal_prediction':'illustration would equal label; no skill metric computed'})
    return package,total_check

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project-root',type=Path,default=HERE.parent)
    p.add_argument('--out',type=Path,default=HERE/'output')
    p.add_argument('--time-step',type=float,default=1.)
    p.add_argument('--day',action='append',help='附加论文图日期；可重复')
    p.add_argument('--render-all',action='store_true',help='另存全部日期两版PNG，通常需数分钟')
    p.add_argument('--dpi',type=int,default=220)
    p.add_argument('--strata',choices=['horizontal','plane'],default='horizontal',help='水平等效层（默认）或单倾斜平面等效层')
    a=p.parse_args();package,check=build(a.project_root.resolve(),a.out.resolve(),a.time_step)
    from engineering import augment
    package=augment(package,source_paths(a.project_root.resolve()),a.out.resolve(),a.strata)
    check['interpolation_scope']='微震标签不插值；采动短缺口另有显式插值状态';check['geology_model']=package['geology']['meta'];check['mining_calibration']=package['mining_calibration']
    check['daily_face_position_records']=len(package['positions'])
    dump(a.out/'verification.json',check)
    contract=readj(a.out/'data_contract.json')
    contract['static_geology']='7孔煤层对齐的等效层序先验；4通道为未知/煤/硬岩代理/软岩代理；不是三维实测地层'
    contract['geology_file']='auxiliary/equivalent_geology.npz: fractions_ZYXC, fractions_VIEW[C,H,W]'
    contract['mining']='日报累计进尺+月度CAD稳健平移标定；条件位置，插值日期显式标注；仅回顾性展示'
    dump(a.out/'data_contract.json',contract)
    from plotting import render_six,render_materials,render_layers
    from viewer import write_viewer
    out=a.out.resolve();write_viewer(package,out/'sixviews.html')
    default=sorted(package['calendar'],key=lambda x:x['events'])[-1]['day']
    # Highest count day is solely a display selection rule; add early, middle, and zero-record examples.
    days=a.day or [default,'2020-02-14','2021-06-15','2022-09-10']
    zero=next((r['day'] for r in package['calendar'] if r['events']==0),None)
    if zero and not a.day:days.append(zero)
    days=list(dict.fromkeys(days))
    for day in days:
        if day not in {r['day'] for r in package['calendar']}:raise ValueError('日期越界：'+day)
        for overlay in (False,True):render_six(package,day,out/'figures',overlay,a.dpi,pdf=True)
    render_materials(package,out/'figures',a.dpi)
    render_layers(package,out/'figures',a.dpi)
    if a.render_all:
        for i,row in enumerate(package['calendar']):
            for overlay in (False,True):render_six(package,row['day'],out/'daily_figures',overlay,120,pdf=False)
            if i%30==0:print('daily figures',i+1,'/',len(package['calendar']),flush=True)
    print(json.dumps({k:v for k,v in check.items() if k!='production_audit'},ensure_ascii=False,indent=2))
    print('打开：',out/'sixviews.html')

if __name__=='__main__':main()
