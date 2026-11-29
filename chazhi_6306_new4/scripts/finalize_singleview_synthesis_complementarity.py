"""仅从已冻结缓存补图、文档和追溯清单；不重算事件统计。"""
from pathlib import Path
import csv,hashlib,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np,pandas as pd
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from vertical_projection_baseline import load_projection_data,hard_area_prefix
from xy_clean_legacy_protocol import load_history_data
from singleview_synthesis_complementarity import mass_marginals
O=ROOT/'results/singleview_synthesis_complementarity_v1';F=O/'figures';XY=ROOT/'results/xy_clean_legacy_protocol_v1';V=ROOT/'results/vertical_mining_ablation_v1';B=ROOT/'results/vertical_dynamic_height_blend_v1';DATES=('2022-09-25','2023-04-17','2023-06-09','2023-09-10')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def font():
 names={x.name for x in font_manager.fontManager.ttflist}
 for n in ('Microsoft YaHei','SimHei','Noto Sans CJK SC','Arial Unicode MS'):
  if n in names:plt.rcParams['font.sans-serif']=[n];break
 plt.rcParams['axes.unicode_minus']=False
def load(p):
 q=np.load(p,allow_pickle=False);return {str(d):x for d,x in zip(q['days'].astype(str),q['probabilities'])}
def save(fig,name):
 fig.savefig(F/(name+'.png'),dpi=180,bbox_inches='tight');fig.savefig(F/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
def main():
 font();F.mkdir(exist_ok=True);ev=pd.read_csv(O/'event_hit_patterns.csv');summ=pd.read_csv(O/'hit_pattern_summary.csv');axis=pd.read_csv(O/'axis_consistency_daily.csv')
 # 重画两张主图，确保中文字体完整。
 q=summ[(summ.split=='evaluation')&(summ.budget==.05)&(summ.subset=='CD')];labs=[f'{a}{b}-{c}' for a,b,c in zip(q.family,q.seed,q.kind)]
 fig,ax=plt.subplots(1,2,figsize=(12,4.5));ax[0].bar(range(len(q)),q.xy_miss_profile_any_hit_rate);ax[1].bar(range(len(q)),q.xy_hit_profile_any_miss_rate)
 for a in ax:a.set_xticks(range(len(q)),labs,rotation=70,fontsize=7);a.set_ylim(0,1)
 ax[0].set_title('XY漏点中至少一个剖面命中比例');ax[1].set_title('XY命中中至少一个剖面漏点比例');fig.suptitle('评价期CD，5%各视图真实面积预算（回顾性模式，不是融合覆盖）');fig.tight_layout();save(fig,'opportunity_exclusion')
 pats=[f'{i:03b}' for i in range(8)];fig,ax=plt.subplots(figsize=(9,4));ax.bar(pats,[sum(q['pattern_'+p]) for p in pats]);ax.set(xlabel='XY/XZ/YZ命中模式',ylabel='12个冻结实例累计事件数',title='评价期CD 5%命中模式');save(fig,'hit_patterns')
 # 单视图策略证据总览。
 fig,ax=plt.subplots(figsize=(13,6));ax.axis('off');boxes=[(.03,.67,'XY锚点','N：无采动ConvGRU\nP：历史+20采动'),(.28,.67,'XY有限分支','历史先验/几何/辅助监督\n未稳定替换P'),(.53,.67,'XY高度组成','capacity≈P；height/layer总体退化\nD为事后例外'),(.03,.25,'XZ/YZ独立','各自完整二维域\n真实面积与非等厚末Z格'),(.28,.25,'高度表示','静态A/B；动态普通高度/层序\n验证-评价反转'),(.53,.25,'冻结重分配','动态A vs网络Z边缘\nλ=.25只改层间质量'),(.78,.46,'本轮互补性','同family/seed的12组合\n命中模式与共享轴JS\n不实施融合')]
 for x,y,t,s in boxes:ax.text(x,y,t+'\n'+s,transform=ax.transAxes,ha='left',va='center',fontsize=11,bbox=dict(boxstyle='round,pad=.5',fc='#eef4fb',ec='#35618c'))
 for a,b in [((.2,.7),(.27,.7)),((.45,.7),(.52,.7)),((.2,.28),(.27,.28)),((.45,.28),(.52,.28)),((.7,.55),(.77,.55))]:ax.annotate('',xy=b,xytext=a,xycoords='axes fraction',arrowprops=dict(arrowstyle='->',lw=1.5))
 ax.set_title('单视图阶段证据路线与本轮冻结互补性检查',fontsize=15);save(fig,'singleview_strategy_overview')
 # 固定4日：P seed42，第一行概率场+5/10%边界与事件，第二行共享轴边缘。
 xyd=load_history_data();zxy=np.load(XY/'prediction_cache/fields.npz');xmap={str(xyd.days[int(i)]):zxy['P42'][j] for j,i in enumerate(zxy['ids'])};vd={v:load_projection_data(v) for v in ('XZ','YZ')}
 base={v:load(V/f'predictions_{v}_P_seed42.npz') for v in ('XZ','YZ')};val={v:load(B/'validation_cache'/f'{v}_P_seed42.npz') for v in ('XZ','YZ')};blend={v:load(B/f'blend_{v}_P_seed42.npz') for v in ('XZ','YZ')}
 case_lines=['# 固定案例分析','','以下均为预登记日期、P seed42；真值仅叠加评分，不用于选ROI。等高线分别为各视图自身5%/10%真实面积预算，不是共同体积。']
 for date in DATES:
  split='validation' if date<'2023' else 'evaluation';fields={'XY':xmap.get(date)};kind='base（验证blend场未落盘）' if split=='validation' else 'blend λ=.25'
  for v in ('XZ','YZ'):fields[v]=(val[v].get(date) if split=='validation' else blend[v].get(date))
  fig,ax=plt.subplots(2,3,figsize=(14,8));events=ev[(ev.date==date)&(ev.family=='P')&(ev.seed==42)&(ev.kind==('base' if split=='validation' else 'blend'))&(ev.budget==.05)]
  for j,v in enumerate(('XY','XZ','YZ')):
   p=fields[v];a=np.full_like(p,25.,dtype=float) if v=='XY' else vd[v].cell_areas
   ax[0,j].imshow(p,origin='lower',aspect='auto',cmap='magma');
   for frac,col in ((.05,'cyan'),(.10,'lime')):ax[0,j].contour(hard_area_prefix(p,a,frac)[0],levels=[.5],colors=[col],linewidths=.7)
   if v=='XY':ax[0,j].scatter([np.searchsorted(xyd.x_edges,float(x))-1 for x in [e['x_m'] for e in vd['XZ'].events[int(np.flatnonzero(vd['XZ'].days==date)[0])] if e['level_index']>=2]],[np.searchsorted(xyd.y_edges,float(y))-1 for y in [e['y_m'] for e in vd['XZ'].events[int(np.flatnonzero(vd['XZ'].days==date)[0])] if e['level_index']>=2]],marker='x',c='white',s=30)
   else:
    es=[e for e in vd[v].events[int(np.flatnonzero(vd[v].days==date)[0])] if e['level_index']>=2];ax[0,j].scatter([e['horizontal_index'] for e in es],[e['z_index'] for e in es],marker='x',c='white',s=30)
   ax[0,j].set_title(f'{v} P42 {kind}')
  m={v:mass_marginals(fields[v],v) for v in fields};ax[1,0].plot(m['XY']['X'],label='XY pX');ax[1,0].plot(m['XZ']['X'],label='XZ pX');ax[1,1].plot(m['XY']['Y'],label='XY pY');ax[1,1].plot(m['YZ']['Y'],label='YZ pY');ax[1,2].plot(m['XZ']['Z'],label='XZ pZ');ax[1,2].plot(m['YZ']['Z'],label='YZ pZ')
  for a,t in zip(ax[1],('共享X边缘','共享Y边缘','共享Z边缘')):a.set_title(t);a.legend(fontsize=8)
  fig.suptitle(f'{date} 三视图冻结场、各自面积预算与共享轴边缘');fig.tight_layout();save(fig,'case_'+date)
  hit=events.groupby('level')[['xy_hit','xz_hit','yz_hit']].agg(['sum','count']) if len(events) else None;case_lines+=['',f'## {date}',f'- 使用{kind}；CD事件数{len(events)}。',('- 5%命中分子/分母：'+hit.to_string().replace('\n','；') if hit is not None else '- 缓存或事件缺失，记NA。')]
 (O/'case_analysis_中文.md').write_text('\n'.join(case_lines)+'\n',encoding='utf8')
 # 协议补轴/缓存语义；验证blend缺失保持NA。
 p=json.loads((O/'protocol.json').read_text(encoding='utf8'));p.update({'array_axes':{'XY':'[Y,X] 107x304','XZ':'[Z,X] 75x304','YZ':'[Z,Y] 75x107'},'grid':'X/Y 5m; Z 5m except true-thickness terminal cell','probability':'stored fields are probability mass; density ranking uses mass/true cell area','validation_blend':'NA because complete field cache absent; no recomposition performed','fixed_cases':list(DATES)});(O/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf8')
 figs=sorted(F.glob('*.png'));pd.DataFrame([{'figure':x.stem,'png':str(x.relative_to(O)).replace('\\','/'),'pdf':str(x.with_suffix('.pdf').relative_to(O)).replace('\\','/')} for x in figs]).to_csv(O/'figure_index.csv',index=False,encoding='utf-8-sig')
 c=json.loads((O/'completion.json').read_text(encoding='utf8'));c.update({'status':'completed_and_stopped','png':len(figs),'pdf':len(list(F.glob('*.pdf'))),'fixed_case_figures':4,'strategy_overview':True});(O/'completion.json').write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
 files=sorted(x for x in O.rglob('*') if x.is_file() and x.name!='SHA256SUMS.txt');(O/'SHA256SUMS.txt').write_text(''.join(f'{sha(x)}  {x.relative_to(O).as_posix()}\n' for x in files),encoding='utf8');print(json.dumps({'status':'completed_and_stopped','png':len(figs),'pdf':len(list(F.glob("*.pdf")))},ensure_ascii=False))
if __name__=='__main__':main()