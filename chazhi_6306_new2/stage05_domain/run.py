from pathlib import Path
import argparse,json,hashlib
import numpy as np
import pandas as pd
from core import *

def write_json(path,x):
    path.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();base=Path(__file__).resolve().parent
    ap.add_argument('--inputs',type=Path,default=base/'inputs');ap.add_argument('--output',type=Path,default=base/'outputs')
    args=ap.parse_args();inp=args.inputs;out=args.output;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((inp/'manifest.json').read_text())
    for name,meta in manifest.items():
        assert hashlib.sha256((inp/name).read_bytes()).hexdigest()==meta['sha256'],f'输入变化: {name}'
    reg=json.loads((inp/'registration.json').read_text());records=json.loads((inp/'cad_boundary_evidence.json').read_text())
    refs,source=build_references(records,reg)
    for name,p in refs.items():
        assert proper_crossing_count(p)==0,(name,'自相交')
        assert area(p)>200000,(name,'面积异常')
    events=pd.read_csv(inp/'events_local.csv');events['timestamp']=pd.to_datetime(events.timestamp)
    cutoff=pd.Timestamp('2022-01-01',tz='Asia/Shanghai')
    old=json.loads((inp/'previous_working_domain.json').read_text());proposed=propose_history_domain(events,cutoff)
    for k in ['min_xyz_m','max_xyz_m','history_events_used']:assert proposed[k]==old[k],(k,'范围不能按后期事件变化')
    domain={**old,'version':'observation_domain_v1','status':'固定区域预测观测域；工程因果边界未核实',
      'research_object':'6306及邻近区域微震活动','role':'固定计算与候选评价外框',
      'coordinate_frame':'工作面轴向局部u/v；原始微震Z保持不变',
      'z_datum_verified':False,'monitoring_coverage_verified':False,
      'cell_xyz_m':[50,50,50],'shape_xyz':[42,26,20],
      'is_final_engineering_domain':False,'is_mining_influence_boundary':False,
      'boundary_revision_rule':'需要独立工程/监测依据；不得因看到测试事件或预测成绩而扩缩域。',
      'evaluation_rule':'第一版保留整个外框，地质未知不剔除；若之后新增有效监测掩膜，所有模型统一使用并重新报告有效体积。',
      'out_of_domain_rule':'全量保留并独立报告事件与高能事件；域内指标不声称覆盖全空间。',
      'source_geometry_as_of':'2024-04 CAD用于回顾性空间核查；未作为2022年前已知几何证明。'}
    write_json(out/'observation_domain_v1.json',domain)
    basis={
      '6306_reference':{'name':REGION_NAMES['6306_reference'],'method':'CAD切眼侧外沿、两条顺槽内缘；东端连接主要直线顺槽端点。南侧短缺口线性闭合。',
       'handles':['1EF2B','2E560','2E528','2E527','2E525','2EEBE','2E6A0','2E69F','2E69E'],
       'limitations':'东端闭合线不是已核实停采线；不是逐日已采区；不代表全部震源工程影响范围。'},
      '6305_mined_reference':{'name':REGION_NAMES['6305_mined_reference'],'method':'2017/2018年度回采色带外沿及末端回采线围限。','handles':['1820F','18499','18EF9'],
       'stop_date_text_handle':'18EBF','stop_date_text':'2018.08.31日停采','limitations':'仅上煤层已采范围的XY参照；CAD中的其他层巷道可能重叠，不能据此归因事件。'},
      '6304_mined_envelope':{'name':REGION_NAMES['6304_mined_envelope'],'method':'2016回采色带边界点凸包，保留为较粗的辅助区域。','handles':['1725C'],
       'stop_date_text_handle':'1725A','stop_date_text':'2016.12.11日停采','limitations':'凸包会覆盖少量局部凹口，仅为外围分类参照。'}}
    feats=[];vertices=[]
    for name,p in refs.items():
        info={**basis[name],'id':name,'area_m2':area(p),'field_survey_verified':False,'source_dxf_sha256':reg['original_dxf_sha256']}
        feats.append({'type':'Feature','properties':info,'geometry':{'type':'Polygon','coordinates':[p.tolist()]}})
        for i,(uv,w) in enumerate(zip(p,to_world(p,reg))):vertices.append({'region_id':name,'vertex_order':i,'local_u_m':uv[0],'local_v_m':uv[1],'world_x_m':w[0],'world_y_m':w[1],'survey_verified':False})
    write_json(out/'engineering_reference_polygons.geojson',{'type':'FeatureCollection','coordinate_reference':'local_uv_m;非WGS84经纬度','features':feats})
    pd.DataFrame(vertices).to_csv(out/'engineering_reference_vertices.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame([v for v in vertices if v['region_id']=='6306_reference']).to_csv(out/'face_polygon_reference_world.csv',index=False,encoding='utf-8-sig')
    xy=events[['local_x_m','local_y_m']].to_numpy();xyz=events[['local_x_m','local_y_m','z_m']].to_numpy()
    events['xy_reference_region']=classify(xy,refs);events['xy_reference_name']=events.xy_reference_region.map(REGION_NAMES)
    events['distance_to_6306_reference_edge_m']=boundary_distance(xy,refs['6306_reference'])
    events['within_25m_edge_diagnostic']=events.distance_to_6306_reference_edge_m<=25
    events['in_observation_domain_v1']=in_box(xyz,domain)
    events['period']=np.where(events.timestamp<cutoff,'history_before_2022','later_from_2022')
    events['high_energy']=events.energy_j>=100000
    events['attribution_status']='未由XY位置推断震源工作面归属'
    events.to_csv(out/'events_domain_audit.csv',index=False,encoding='utf-8-sig')
    events[events.high_energy].to_csv(out/'high_energy_domain_audit.csv',index=False,encoding='utf-8-sig')
    events[~events.in_observation_domain_v1].to_csv(out/'outside_observation_domain.csv',index=False,encoding='utf-8-sig')
    events[events.xy_reference_region!='6306_reference'].to_csv(out/'outside_6306_reference.csv',index=False,encoding='utf-8-sig')
    stats=[]
    for period,g in [('history_before_2022',events[events.period=='history_before_2022']),('later_from_2022',events[events.period=='later_from_2022']),('all_descriptive',events)]:
        for key,name in REGION_NAMES.items():
            q=g[g.xy_reference_region==key]
            stats.append({'period':period,'region_id':key,'region_name':name,'events':len(q),'high_energy_events':int(q.high_energy.sum()),'within_25m_edge':int(q.within_25m_edge_diagnostic.sum()),'energy_sum_j':float(q.energy_j.sum()),'z_median':float(q.z_m.median()) if len(q) else None})
    pd.DataFrame(stats).to_csv(out/'region_statistics.csv',index=False,encoding='utf-8-sig')
    years=events.assign(year=events.timestamp.dt.year).groupby(['year','xy_reference_region']).agg(events=('event_id','size'),high_energy=('high_energy','sum')).reset_index()
    years.to_csv(out/'region_by_year.csv',index=False,encoding='utf-8-sig')
    vertical=[]
    bins=np.array([-1050,-800,-700,-600,-500,-300,-50])
    for period,g in [('history_before_2022',events[events.period=='history_before_2022']),('later_from_2022',events[events.period=='later_from_2022']),('all_descriptive',events)]:
        for i,(lo,hi) in enumerate(zip(bins[:-1],bins[1:])):
            q=g[(g.z_m>=lo)&((g.z_m<hi) if i<len(bins)-2 else (g.z_m<=hi))]
            vertical.append({'period':period,'z_min':lo,'z_max':hi,'events':len(q),'high_energy_events':int(q.high_energy.sum()),'interpretation':'原始Z数值分箱，不代表岩层边界'})
    pd.DataFrame(vertical).to_csv(out/'vertical_statistics.csv',index=False,encoding='utf-8-sig')
    sensitivities=[]
    inside=events.xy_reference_region=='6306_reference';dist=events.distance_to_6306_reference_edge_m
    for tol in [0,25,50,100]:
        selected=inside|(dist<=tol)
        sensitivities.append({'reference_buffer_m':tol,'events_within':int(selected.sum()),'high_energy_within':int(events.loc[selected,'high_energy'].sum()),'meaning':'仅描述边界敏感性；不是已测定位误差、采动影响距离或研究域筛选规则'})
    pd.DataFrame(sensitivities).to_csv(out/'boundary_sensitivity.csv',index=False,encoding='utf-8-sig')
    summary={'status':'REGIONAL_OBSERVATION_DOMAIN_FIXED_ENGINEERING_REFERENCES_AUDITED','events':len(events),'high_energy':int(events.high_energy.sum()),
      'history_count':int((events.period=='history_before_2022').sum()),'inside_domain':int(events.in_observation_domain_v1.sum()),
      'outside_domain':int((~events.in_observation_domain_v1).sum()),'outside_domain_high_energy':int(events.loc[~events.in_observation_domain_v1,'high_energy'].sum()),
      'inside_6306_reference':int(inside.sum()),'outside_6306_reference':int((~inside).sum()),'high_inside_6306_reference':int(events.loc[inside,'high_energy'].sum()),
      'high_outside_6306_reference':int(events.loc[~inside,'high_energy'].sum()),'polygon_areas_m2':{k:area(v) for k,v in refs.items()},
      'event_count_conserved':len(events)==14156,'event_ids_unique':events.event_id.is_unique,
      'original_energy_sum_j':float(events.energy_j.sum()),'no_event_removed':True,'z_modified':False,
      'formal_6306_face_verified':False,'causal_engineering_domain_verified':False,'monitoring_coverage_verified':False,
      'source_as_of_verified_for_forecast':False,'trained':False,'note':'工程参照分类和后期统计仅为回顾性审计；不按后期结果修改外框。'}
    assert summary['event_count_conserved'] and summary['event_ids_unique']
    assert sum(r['events'] for r in stats if r['period']=='all_descriptive')==len(events)
    write_json(out/'summary.json',summary)
    from plots import draw_all
    draw_all(inp,out,refs,events,domain,vertical)
    from report import write_report
    write_report(out,summary,stats,domain,sensitivities,vertical)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
