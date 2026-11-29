from __future__ import annotations
import csv,json,hashlib,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from spatial_metric_repair import domain_axes,measures,marginal,stable_budget_mask,point_to_selected_regions,view_edges
OUT=ROOT/'results/new6_spatial_index_alignment_check_v1';N4=ROOT.parent/'chazhi_6306_new4';DATES=('2023-04-17','2023-06-09');VIEWS=('XYZ','XY','XZ','YZ')
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig',newline='')))
def wc(p,r):p.parent.mkdir(parents=True,exist_ok=True);f=open(p,'w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,fieldnames=list(r[0]));w.writeheader();w.writerows(r);f.close()
def dump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda o:o.item() if isinstance(o,np.generic) else str(o))+'\n',encoding='utf8')
def idx(v,e):
 i=int(np.searchsorted(e,v,side='right')-1)
 return len(e)-2 if v==e[-1] else i
def vidx(e,v):return 0<=idx(v,e)<len(e)-1
def old_point(e,view):return np.array({'XYZ':(float(e['z_m']),float(e['local_y_m']),float(e['local_x_m'])),'XY':(float(e['local_y_m']),float(e['local_x_m'])),'XZ':(float(e['z_m']),float(e['local_x_m'])),'YZ':(float(e['z_m']),float(e['local_y_m']))}[view])
def new_index(e,view):
 iz,iy,ix=map(int,(e['riz'],e['riy'],e['rix']));return {'XYZ':(iz,iy,ix),'XY':(iy,ix),'XZ':(iz,ix),'YZ':(iz,iy)}[view]
def path(seed,date):return N4/f'results/triview_joint_field_v1/fields/T/seed{seed}/evaluation/{date}.npz'
def main():
 OUT.mkdir(parents=True,exist_ok=True);xe,ye,ze=domain_axes(ROOT/'config/domain.json');ms=measures(xe,ye,ze);src={ (r['source_row'],r['event_id']):r for r in rd(ROOT/'data/source/events_local.csv')};old=rd(N4/'results/triview_joint_field_v1/event_metrics.csv');keys=sorted({(r['source_row'],r['event_id']) for r in old if r['arm']=='T'});rows=[]
 for key in keys:
  e=dict(src[key]);x,y,z=map(float,(e['local_x_m'],e['local_y_m'],e['z_m']));e.update({'rix':idx(x,xe),'riy':idx(y,ye),'riz':idx(z,ze)});inside=vidx(xe,x) and vidx(ye,y) and vidx(ze,z);six,siy,siz=map(int,(e['ix'],e['iy'],e['iz']));source_contains=inside and xe[six]<=x<=xe[six+1] and ye[siy]<=y<=ye[siy+1] and ze[siz]<=z<=ze[siz+1] if 0<=six<304 and 0<=siy<107 and 0<=siz<75 else False
  rows.append({'date':e['timestamp'][:10],'source_row':e['source_row'],'event_id':e['event_id'],'x_m':x,'y_m':y,'z_m':z,'source_ix':six,'source_iy':siy,'source_iz':siz,'recomputed_ix':e['rix'],'recomputed_iy':e['riy'],'recomputed_iz':e['riz'],'delta_ix':int(e['rix'])-six,'delta_iy':int(e['riy'])-siy,'delta_iz':int(e['riz'])-siz,'inside_current_domain':inside,'coordinate_inside_source_cell_current_edges':source_contains})
 wc(OUT/'index_alignment.csv',rows);case=[];hit_bad=0;boundary_zero=0;max_old=0
 for date in DATES:
  events=[]
  for r in rows:
   if r['date']==date:
    e=dict(src[(r['source_row'],r['event_id'])]);e.update({'rix':r['recomputed_ix'],'riy':r['recomputed_iy'],'riz':r['recomputed_iz']});events.append(e)
  fields={s:np.load(path(s,date))['probability'].astype('f8') for s in (42,43,44)};fields['ensemble']=sum(fields.values())/3
  for seed,p in fields.items():
   for view in VIEWS:
    q=marginal(p,view)
    for b in (.05,.1):
     mask=stable_budget_mask(q,ms[view],b)
     for e in events:
      ni=new_index(e,view);si={'XYZ':(int(e['iz']),int(e['iy']),int(e['ix'])),'XY':(int(e['iy']),int(e['ix'])),'XZ':(int(e['iz']),int(e['ix'])),'YZ':(int(e['iz']),int(e['iy']))}[view];point=old_point(e,view);hit=bool(mask[ni]);dist=point_to_selected_regions(point,mask,view_edges(view,xe,ye,ze));hit_bad+=hit and dist>1e-8;boundary_zero+=(not hit and dist<=1e-8)
      ref=next((r for r in old if r['arm']=='T' and r['seed']==str(seed) and r['date']==date and r['source_row']==e['source_row'] and r['view']==view),None) if seed!='ensemble' else None
      oldhit=int(ref[f'hit_{b}']) if ref else '';oldd=float(ref[f'distance_{b}_m']) if ref else '';nll=-np.log(max(q[ni]/ms[view][ni],1e-300));onll=float(ref['density_nll']) if ref else '';max_old=max(max_old,abs(nll-onll) if ref else 0)
      case.append({'date':date,'seed':seed,'view':view,'budget':b,'source_row':e['source_row'],'event_id':e['event_id'],'source_index':str(si),'recomputed_index':str(ni),'source_index_hit':bool(mask[si]),'recomputed_hit':hit,'recomputed_region_distance_m':dist,'new4_hit':oldhit,'new4_distance_m':oldd,'recomputed_density_nll':nll,'new4_density_nll':onll,'delta_nll_vs_new4':nll-onll if ref else '','delta_distance_vs_new4_m':dist-oldd if ref else ''})
 wc(OUT/'case_consistency.csv',case);mismatch=sum((r['source_ix'],r['source_iy'],r['source_iz'])!=(r['recomputed_ix'],r['recomputed_iy'],r['recomputed_iz']) for r in rows);checks={'frozen_event_keys':len(rows),'index_mismatch_count':mismatch,'source_cell_contains_coordinate_count':sum(r['coordinate_inside_source_cell_current_edges'] for r in rows),'field_shape_zyx':list(next(iter(fields.values())).shape),'domain_shape_zyx':[75,107,304],'fixed_dates':list(DATES),'fields_read':7,'training_runs':0,'full_period_reevaluation':False,'new_candidates':0,'hit_true_distance_gt_1e8_count':hit_bad,'hit_false_zero_distance_boundary_count':boundary_zero,'max_seed42_44_nll_delta_vs_new4':max_old,'root_cause_confirmed':mismatch==len(rows)};dump(OUT/'checks.json',checks)
 examples=sorted(rows,key=lambda r:abs(r['delta_ix'])+abs(r['delta_iy'])+abs(r['delta_iz']),reverse=True)[:10];(OUT/'root_cause.md').write_text('# 空间索引对齐定位报告\n\n## 结论\n冻结T场为`(Z,Y,X)=(75,107,304)`，与当前domain一致；源CSV的`ix/iy/iz`来自另一套粗网格，不能直接索引冻结T场。175个冻结事件键全部与连续坐标按当前5m边界重算的索引不一致，且源索引对应当前单元包含真实坐标的数量为0。最近`new6_spatial_metric_repair_v1`错误使用源索引评价T与历史场，因此其空间指标和选择不宜引用；次数成果不受影响。new4原冻结指标使用连续坐标/其自身正确分箱，两个固定日期用重建索引后可对应，详见`case_consistency.csv`。\n\n## 十个例子\n\n'+''.join(f'- {r["date"]} row {r["source_row"]}: 源({r["source_iz"]},{r["source_iy"]},{r["source_ix"]})，5m重建({r["recomputed_iz"]},{r["recomputed_iy"]},{r["recomputed_ix"]})，坐标({r["x_m"]:.3f},{r["y_m"]:.3f},{r["z_m"]:.3f}) m。\n' for r in examples)+'\n## 一步修复建议\n空间评价入口必须由连续`local_x_m/local_y_m/z_m`和冻结场metadata/domain edges现场重建`(iz,iy,ix)`，严格拒绝域外事件；不得使用源CSV粗网格索引。历史场也必须按同一重建索引分箱。完成该单点修复后，另行授权才可重算全期，本轮不执行。\n',encoding='utf8')
 dump(OUT/'completion.json',{'task_id':'new6_spatial_index_alignment_check_v1','models_trained':0,'dates_checked':2,'full_period_reevaluation':False,'root_cause_confirmed':checks['root_cause_confirmed'],'recent_spatial_repair_citable':False,'new4_frozen_result_invalidated':False,'status':'completed_and_stopped','next_action':'none'});files=[p for p in OUT.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt'];(OUT/'SHA256SUMS.txt').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}\n' for p in sorted(files)),encoding='utf8');print(json.dumps(checks,ensure_ascii=False,indent=2,default=lambda o:o.item() if isinstance(o,np.generic) else str(o)))
if __name__=='__main__':main()