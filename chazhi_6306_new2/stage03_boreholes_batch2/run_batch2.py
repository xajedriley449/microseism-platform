"""第二批四孔读取，合并为八孔资料库；保留未知与冲突，不生成三维插值。"""
from pathlib import Path
from collections import Counter
import argparse,json
import ezdxf
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull, Delaunay

from borehole_reader import parse_hole, compare_coal3, write_json, write_csv, sha256

ROOT=Path(__file__).resolve().parent


def read_batch(inp):
    config=json.loads((inp/'template_config.json').read_text(encoding='utf-8'))
    reg=json.loads((inp/'registration.json').read_text(encoding='utf-8'))
    symbols={r['borehole_id']:r for r in json.loads((inp/'plan_collar_symbols.json').read_text(encoding='utf-8'))}
    collars,rows,issues,raw=[],[],[],{}
    for hole,spec in config['holes'].items():
        c,rs,ts,problems=parse_hole(hole,spec,inp,reg,symbols[hole])
        by={r['handle']:r for r in ts}
        name=by[spec['hole_name_handle']]
        if name['text'].strip()!=hole:
            raise ValueError(f'文件名与表头孔号不同：{hole}/{name["text"]}')
        c['hole_name_ref']={k:name[k] for k in ['handle','text','x','y']}
        c['start_date_raw']=by['1C0']['text'];c['completion_date_raw']=by['1C1']['text']
        c['batch']='batch2';c['plan_xy_status']='source_discrepancy_retained' if c['collar_plan_xy_discrepancy_m']>.05 else 'drawing_consistent_under_0.05m'
        if c['collar_plan_xy_discrepancy_m']>.05:
            problems.append({'code':'COLLAR_PLAN_XY_DIFFERENCE','borehole_id':hole,
                             'difference_m':c['collar_plan_xy_discrepancy_m'],
                             'details':'保留柱状图表头坐标与采掘图圆心各自原值；未平移贴合。差值不代表现场误差。'})
        collars.append(c);rows+=rs;issues+=problems;raw[hole]=ts
    seams=compare_coal3(collars,rows)
    for c in collars:
        s=[r for r in seams if r['borehole_id']==c['borehole_id']]
        if not s:
            issues.append({'code':'COAL3_NOT_RECORDED','borehole_id':c['borehole_id'],
                           'terminal_depth_m':c['terminal_depth_m'],
                           'details':'本图未记录3上煤；不得从邻孔补造煤层控制点。终孔以下保持未钻达状态。'})
    return collars,rows,seams,issues,raw


def coverage(collars,rows,seams):
    summaries=[];gaps=[]
    for c in collars:
        hole=c['borehole_id'];core=[r for r in rows if r['borehole_id']==hole and r['bank']=='drilling']
        coal=[r for r in seams if r['borehole_id']==hole and r['preferred_for_coal3_review']]
        for r in core:
            if r['lithology_state']=='no_core':
                gaps.append({'borehole_id':hole,'top_depth_m':r['top_from_bottom_minus_thickness_m'],
                             'bottom_depth_m':r['bottom_depth_m'],'thickness_m':r['interpreted_gross_thickness_m'],
                             'raw_lithology':r['lithology_text'],'source_interval_id':r['interval_id'],
                             'interpretation':'该钻探栏无岩性文字；测井数值/图案若存在仍须单独解释'})
        s={'borehole_id':hole,'local_u_m':c['local_u_m'],'local_v_m':c['local_v_m'],
           'collar_elevation_m':c['collar_elevation_m'],'terminal_depth_m':c['terminal_depth_m'],
           'terminal_z_vertical_assumption_m':round(c['collar_elevation_m']-c['terminal_depth_m'],4),
           'coal3_recorded':bool(coal),'core_record_count':len(core),
           'core_no_core_total_m':round(sum(r['interpreted_gross_thickness_m'] for r in core if r['lithology_state']=='no_core'),4),
           'has_core_lithology_bank':bool(core),'approved_for_voxelization':False,
           'z_status':'孔口标高减孔深的竖直孔假设；未核孔斜和与微震Z基准的一致性'}
        if coal:
            r=coal[0];s.update(coal3_source_bank=r['bank'],coal3_top_depth_m=r['top_depth_m'],
                               coal3_bottom_depth_m=r['bottom_depth_m'],coal3_thickness_m=r['thickness_m'],
                               coal3_top_z_vertical_assumption_m=r['top_z_vertical_assumption_m'])
        else:s.update(coal3_source_bank=None,coal3_top_depth_m=None,coal3_bottom_depth_m=None,coal3_thickness_m=None,coal3_top_z_vertical_assumption_m=None)
        summaries.append(s)
    return summaries,gaps


def planar_diagnostic(collars,seams,events):
    old={'补37','补30','170','东30'}
    coal={r['borehole_id'] for r in seams if r['preferred_for_coal3_review']}
    points=events[['local_x_m','local_y_m']].to_numpy()
    subsets={'all_catalog_descriptive':np.ones(len(events),dtype=bool),
             'pre_2022_history_descriptive':events.timestamp.str[:10].lt('2022-01-01').to_numpy()}
    result=[]
    for name,names in [('previous_four',old),('seven_with_coal3',coal),('all_eight_collar_positions',set(c['borehole_id'] for c in collars))]:
        xy=np.array([[c['local_u_m'],c['local_v_m']] for c in collars if c['borehole_id'] in names])
        hull=ConvexHull(xy);inside=Delaunay(xy).find_simplex(points)>=0
        for subset,mask in subsets.items():
            high=mask&(events.energy_j.to_numpy()>=100000)
            result.append({'control_group':name,'catalog_subset':subset,'borehole_count':len(names),
                           'convex_hull_area_m2':float(hull.volume),'event_count':int(mask.sum()),
                           'xy_event_inside_count':int((inside&mask).sum()),
                           'xy_event_inside_fraction':float((inside&mask).sum()/mask.sum()),
                           'high_event_count':int(high.sum()),'xy_high_event_inside_count':int((inside&high).sum()),
                           'interpretation':'仅平面布点凸包诊断；不代表三维岩性覆盖、预测性能或工程研究域'})
    return result


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--no-plots',action='store_true');args=ap.parse_args()
    inp=ROOT/'inputs';out=ROOT/'outputs';out.mkdir(exist_ok=True)
    c,r,s,i,raw=read_batch(inp)
    # Explicit source differences in the new full-depth hole.
    d=next(x for x in s if x['borehole_id']=='O2-D7' and x['bank']=='drilling')
    l=next(x for x in s if x['borehole_id']=='O2-D7' and x['bank']=='logging')
    i.append({'code':'COAL3_BANK_DISCREPANCY','borehole_id':'O2-D7',
              'logging_minus_drilling_top_m':round(l['top_depth_m']-d['top_depth_m'],4),
              'logging_minus_drilling_bottom_m':round(l['bottom_depth_m']-d['bottom_depth_m'],4),
              'logging_minus_drilling_thickness_m':round(l['thickness_m']-d['thickness_m'],4),
              'details':'综合与钻探3上煤相同；测井存在差异。三栏分别保留，未经校正拼接。'})
    old=inp/'previous_batch'
    ac=json.loads((old/'borehole_collars.json').read_text(encoding='utf-8'))+c
    ar=json.loads((old/'intervals_by_source_bank.json').read_text(encoding='utf-8'))+r
    ass=json.loads((old/'coal3_comparison.json').read_text(encoding='utf-8'))+s
    ai=json.loads((old/'issues.json').read_text(encoding='utf-8'))+i
    cv,gaps=coverage(ac,ar,ass)
    ev=pd.read_csv(inp/'events_local.csv');pdg=planar_diagnostic(ac,ass,ev)
    for stem,data in [('new_four_collars',c),('new_four_intervals',r),('new_four_coal3',s),('new_four_issues',i),
                      ('all_eight_collars',ac),('all_eight_intervals',ar),('all_coal3_comparison',ass),('all_issues',ai),
                      ('vertical_data_coverage',cv),('core_no_core_intervals',gaps),('planar_support_diagnostic',pdg)]:
        write_json(out/(stem+'.json'),data);write_csv(out/(stem+'.csv'),data)
    for hole,texts in raw.items():write_json(out/(hole+'_raw_texts.json'),texts);write_csv(out/(hole+'_raw_texts.csv'),texts)
    summary={'status':'SECOND_BATCH_READ_NO_GEOLOGICAL_INTERPOLATION',
             'new_borehole_count':len(c),'all_borehole_count':len(ac),'new_interval_record_count':len(r),'all_interval_record_count':len(ar),
             'new_counts_by_bank':dict(Counter(x['borehole_id']+'/'+x['bank'] for x in r)),
             'boreholes_with_coal3':len({x['borehole_id'] for x in ass}),
             'new_issue_counts':dict(Counter(x['code'] for x in i)),
             'original_raw_files_unchanged':True,'z_datum_verified':False,'borehole_deviation_verified':False,
             'final_study_domain_defined':False,'geological_voxels_generated':False,
             'notes':['1099条包含同一层位的不同成果栏，不能作为1099个独立岩层。',
                      '6D3终孔502.08m，本图未记录3上煤；仅作为已钻达上部层段资料。',
                      'O2-D7、6D1、补35存在较长无芯段；测井只有数字/图案时不自动赋岩性。']}
    write_json(out/'summary.json',summary)
    write_json(out/'input_manifest.json',{str(p.relative_to(ROOT)):sha256(p) for p in sorted(inp.rglob('*')) if p.is_file()})
    if not args.no_plots:
        from plots_batch2 import draw
        draw(inp,out,ac,ar,ass,cv,pdg,ev)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
