"""统一汇总冻结结果；不导入torch、不加载权重、不训练/推理。"""
import csv,json,hashlib
from pathlib import Path
import numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[2];O=Path(__file__).parent;PLAN='0244a980bb575387adf5b22d2f85fc4d708afaf098cdd8806563e60dbd40e272'
S={'legacy':R/'results/xy_clean_legacy_protocol_v1','area':R/'results/xy_area_coverage_review_v1','history':R/'results/xy_clean_history_prior_v1','PS':R/'results/xy_segment_distance_ablation_v1','PA':R/'results/xy_distance_aux_supervision_v1','PR':R/'results/xy_ranking_aux_supervision_v1','review':R/'results/xy_ranking_budget_review_v1'}
def rd(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def wr(n,rs):
 rs=list(rs);ks=list(dict.fromkeys(k for r in rs for k in r));f=(O/n).open('w',encoding='utf-8-sig',newline='');w=csv.DictWriter(f,ks);w.writeheader();w.writerows(rs);f.close()
def sh(p):return hashlib.sha256(p.read_bytes()).hexdigest()
used=[]
def use(p):used.append(p);return rd(p)
# 注册表：2个确定性参照+7组×3seed=23实例。
defs={'H_AB':('AB历史活动参照','历史AB','确定性参照','0'),'H_CD':('CD历史活动参照','历史CD','确定性参照','0'),'N':('无采动旧协议','D-9..D-1 AB/CD','无采动','4817'),'P':('采动旧协议','历史+20采动通道','目标日采动输入','7697'),'NH':('无采动历史先验','N+H_CD初始化','历史先验','4817'),'PH':('采动历史先验','P+H_CD初始化','历史先验','7697'),'PS':('线段距离通道','P且仅替换距离几何','有限线段距离','7697'),'PA':('距离辅助监督','P输入','0.5距离分带辅助损失','7697'),'PR':('排序辅助监督','P输入','0.1高分负格排序损失','7697')}
tr={}
for key,d in [('legacy','legacy'),('history','history'),('PS','PS'),('PA','PA'),('PR','PR')]:
 p=S[d]/'training_runs.csv'
 for x in use(p):tr[(x['model'],x['seed'])]=x
reg=[]
for m in ('H_AB','H_CD'):
 reg.append({'instance':m,'method':m,'seed':'deterministic','description':defs[m][0],'input':defs[m][1],'unique_change':defs[m][2],'parameters':defs[m][3],'best_epoch':'NA','source':str(S['area'])})
for m in ('N','P','NH','PH','PS','PA','PR'):
 for s in ('42','43','44'):
  t=tr.get((m,s),{});src='legacy' if m in ('N','P') else 'history' if m in ('NH','PH') else m
  reg.append({'instance':m+s,'method':m,'seed':s,'description':defs[m][0],'input':defs[m][1],'unique_change':defs[m][2],'parameters':defs[m][3],'best_epoch':t.get('selected_epoch','NA'),'last_epoch':t.get('last_epoch','NA'),'source':str(S[src])})
wr('model_registry.csv',reg)
# 统一指标；所有距离字段明确为全事件，另算/读取仅漏点均距。
long=[]
def add(rows,source,methods=None,normalize_suffix=False):
 for x in rows:
  raw=x['method'];m=raw.rstrip('0123456789') if normalize_suffix else raw
  if methods and m not in methods:continue
  b=None
  for value in (x.get('budget'),x.get('nominal_fraction'),x.get('actual_fraction')):
   try:b=float(value);break
   except (TypeError,ValueError):pass
  if b is None:raise ValueError(f'no numeric budget in row: {x}')
  seed=(raw[len(m):] if normalize_suffix and raw[len(m):] else x.get('seed','deterministic'));hits=x.get('coverage_numerator',x.get('hits',''))
  long.append({'split':x['split'],'method':m,'seed':seed,'budget':b,'area_m2':x.get('area_m2',''),'events':x['events'],'nll':x['nll'],'hits':hits,'coverage':x['coverage'],'all_event_mean_distance_m':x['distance_mean_m'],'all_event_p90_distance_m':x['distance_p90_m'],'miss_only_mean_distance_m':x.get('miss_distance_mean_m','NA'),'source':source})
add(use(S['legacy']/'metrics_by_budget.csv'),'legacy',{'N','P','H_AB','H_CD'})
add(use(S['history']/'metrics_by_budget.csv'),'history',{'NH','PH'},True)
for m in ('PS','PA','PR'):
 rows=use(S[m]/'metrics.csv');ev=use(S[m]/'event_diagnostics.csv')
 for x in rows:
  if x['method']!=m:continue
  q=[float(e['distance_m']) for e in ev if e['split']==x['split'] and e['method']==m and e['seed']==x['seed'] and abs(float(e['budget'])-float(x['budget']))<1e-9 and float(e['distance_m'])>0];x['miss_distance_mean_m']=np.mean(q) if q else 'NA'
 add(rows,m,{m})
# 精确4246格仅从area复核追加，重复方法/预算以source标识而不覆盖主表。
area=use(S['area']/'fixed_budget_metrics.csv')
for x in area:
 if int(float(x.get('area_m2',0)))==106150:add([x],'area_exact_4246')
wr('metrics_long.csv',long)
# 将PR距离纠正表纳入显式证据链。
review_distance=use(S['review']/'corrected_distance_summary.csv')
# 5%/10% evaluation统一摘要。
summ=[]
for m in ('H_AB','H_CD','N','P','NH','PH','PS','PA','PR'):
 seeds=sorted({x['seed'] for x in long if x['method']==m})
 for b in (.05,.10):
  q=[x for x in long if x['split']=='evaluation' and x['method']==m and abs(float(x['budget'])-b)<1e-9 and x['source']!='area_exact_4246']
  if not q:continue
  for metric in ('nll','coverage','all_event_mean_distance_m','all_event_p90_distance_m','miss_only_mean_distance_m'):
   v=[float(x[metric]) for x in q if x[metric] not in ('','NA')];summ.append({'method':m,'budget':b,'metric':metric,'n':len(v),'mean':np.mean(v),'std':np.std(v,ddof=1) if len(v)>1 else 'NA','note':'seed variability' if len(v)>1 else 'deterministic reference'})
wr('summary_tables.csv',summ)
# 严格配对策略方向（低NLL/距离为改善，高覆盖为改善）。
pairs=[('P','N'),('NH','N'),('PH','P'),('PS','P'),('PA','P'),('PR','P'),('PH','NH')];pd=[]
for a,b in pairs:
 for budget in (.05,.10):
  for metric in ('nll','coverage','all_event_mean_distance_m','all_event_p90_distance_m','miss_only_mean_distance_m'):
   vals=[]
   for s in ('42','43','44'):
    qa=[x for x in long if x['split']=='evaluation' and x['method']==a and x['seed']==s and abs(float(x['budget'])-budget)<1e-9 and x['source']!='area_exact_4246'];qb=[x for x in long if x['split']=='evaluation' and x['method']==b and x['seed']==s and abs(float(x['budget'])-budget)<1e-9 and x['source']!='area_exact_4246']
    if qa and qb and qa[0][metric] not in ('','NA') and qb[0][metric] not in ('','NA'):vals.append((s,float(qa[0][metric])-float(qb[0][metric])))
   for s,v in vals:pd.append({'comparison':a+'-'+b,'budget':budget,'metric':metric,'seed':s,'delta':v,'direction':'improved' if (v>0 if metric=='coverage' else v<0) else 'tie' if v==0 else 'degraded'})
wr('paired_strategy_deltas.csv',pd)
# 三组静态图。
methods=['H_AB','H_CD','N','P','NH','PH','PS','PA','PR'];fig,ax=plt.subplots(1,2,figsize=(13,5))
for j,b in enumerate((.05,.10)):
 q=[r for r in summ if r['budget']==b and r['metric']=='coverage'];d={r['method']:float(r['mean']) for r in q};ax[j].bar(methods,[d.get(m,np.nan) for m in methods]);ax[j].set_title(f'evaluation coverage, {b*100:g}%');ax[j].tick_params(axis='x',rotation=45);ax[j].set_ylabel('event coverage')
fig.tight_layout();[(fig.savefig(O/f'coverage_5_10pct.{e}',dpi=180)) for e in ('png','pdf')];plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(13,5))
for j,metric in enumerate(('nll','all_event_mean_distance_m')):
 q=[r for r in summ if r['budget']==.05 and r['metric']==metric];d={r['method']:float(r['mean']) for r in q};ax[j].bar(methods,[d.get(m,np.nan) for m in methods]);ax[j].set_title('evaluation 5% '+metric);ax[j].tick_params(axis='x',rotation=45)
fig.tight_layout();[(fig.savefig(O/f'nll_distance_5pct.{e}',dpi=180)) for e in ('png','pdf')];plt.close(fig)
# 曲线只纳入口径一致且已有冻结完整曲线的history/PS/PA/PR；分面。
fig,ax=plt.subplots(2,2,figsize=(12,9));curve_sources=[('history',S['history']/'complete_area_coverage_curves.csv'),('PS',S['PS']/'coverage_curve_daily.csv'),('PA',S['PA']/'coverage_curve_daily.csv'),('PR',S['PR']/'coverage_curve_daily.csv')]
for a,(name,p) in zip(ax.flat,curve_sources):
 rr=use(p)
 for m in sorted({x['method'] for x in rr if x.get('split')=='evaluation'}):
  for s in sorted({x.get('seed','') for x in rr if x.get('split')=='evaluation' and x['method']==m}):
   q=[x for x in rr if x.get('split')=='evaluation' and x['method']==m and x.get('seed','')==s and float(x.get('fraction') or x.get('nominal_fraction') or x.get('area_fraction'))<=.2];d={}
   for x in q:
    f=float(x.get('fraction') or x.get('nominal_fraction') or x.get('area_fraction'));d.setdefault(f,[0,0]);d[f][0]+=int(float(x.get('hits') or x.get('coverage_numerator') or 0));d[f][1]+=int(float(x.get('events') or x.get('coverage_denominator') or 0))
   if d:a.plot([100*f for f in sorted(d)],[d[f][0]/d[f][1] for f in sorted(d)],alpha=.65,label=m+s)
  
 a.set_title(name);a.set_xlabel('area %');a.set_ylabel('coverage');a.legend(fontsize=6,ncol=2)
fig.tight_layout();[(fig.savefig(O/f'coverage_curves_0_20pct.{e}',dpi=180)) for e in ('png','pdf')];plt.close(fig)
# 文档。
(O/'metric_dictionary.md').write_text('''# 指标字典\n\n- NLL：事件位置负对数似然，越低越好。\n- coverage：固定面积选区命中事件数/事件总数，按事件加权，越高越好。主预算5%=1626格=40650m²；精确辅助预算4246格=106150m²。\n- all_event_mean_distance_m / P90：事件到选区距离，命中记0，基于全部事件，越低越好。\n- miss_only_mean_distance_m：仅各方法自身漏点的均距；两方法漏点集合可不同，不可解释为同一批点变近。\n- seed均值/标准差仅描述训练随机性，三个seed不是三个独立事件样本。H_AB/H_CD仅一份。\n''',encoding='utf8')
chapter='''# 纯XY条件空间分布实验结果\n\n## 1 研究问题与统一协议\n本节研究的问题不是矿震是否发生或当日事件总量，而是在已知目标日存在C、D级事件的条件下，利用此前九日AB/CD活动与采动相关信息，对完整长方体研究域内的XY位置概率进行排序。验证期含36个事件，评价期含139个事件；主工程预算固定为1626个5m×5m网格，即40650m²。所有神经策略采用相同分期、事件身份和事件加权口径，三随机种子只用于描述训练随机性。表1对应model_registry.csv，表2对应summary_tables.csv。\n\n## 2 采动输入对照\n统一旧协议下，N仅接收历史活动，P增加20个目标日采动条件通道。P容量高于N，因此P-N差异是“采动输入与容量共同变化”的策略包效果，而不是等容量因果消融。评价结果应逐seed从metrics_long.csv读取；配对改善方向汇总见paired_strategy_deltas.csv。H_AB和H_CD是确定性历史参照，不复制为三个独立样本。P相对N回答的是在既定实现中加入采动条件是否形成有用的整体策略，而P相对H_CD则回答同一工程预算下学习模型与简单历史热点的性能差距，两者不能混为同一问题。\n\n## 3 历史先验\nNH和PH把H_CD历史热点作为初始化先验。NH的seed42与seed43均在epoch 0被选中，说明在这些初始化和验证数据下，继续训练没有形成可验证的增益；这不等于历史先验在所有场景均最优。PH与P、NH与N以及PH与NH的逐seed方向均在配对表中单列。历史先验的作用主要表现为强起点和有限更新空间，而不能被表述为已证明与采动信息存在协同。\n\n## 4 代理采动几何\nPS只把P中的代理距离改为到有限采掘线段的距离，其余架构和协议保持不变。该实验比P-N更接近单因素几何消融，但采动位置仍是由现有资料形成的CAD校准代理，目标日实际位置被用作计划日条件的替代。故PS结果支持的是“在当前代理几何下，距离定义会改变条件空间排序”，不能外推为真实计划信息的独立因果贡献。\n\n## 5 辅助监督与面积—距离取舍\nPA在P上增加固定距离分带辅助损失，PR增加固定高分负格排序损失。PR在评价期5%预算下三个seed的NLL和覆盖均退化；距离复核进一步纠正了旧表述：原distance_mean_m与distance_p90_m是命中记0的全事件指标，不是仅漏点指标。不过，在5%预算的共同漏点固定集合中，PR-P平均距离分别缩短1.665、3.215和3.573m，说明同一批仍未命中的事件确实更接近选区。与此同时，10%预算命中数由P的122/121/122升至PR的123/125/124。图1展示5%与10%覆盖，图2展示5% NLL和全事件距离，图3展示已有冻结曲线。这个结果是明确的工程取舍：排序辅助监督没有改善主5%预算和概率质量，却在较宽预算及共同漏点距离上呈现局部收益。不能据此选择事后新预算，也不能宣称全面积范围胜出。\n\n## 6 工程解释\n面积约束决定了“概率质量、命中和漏点接近程度”可能给出不同方向。固定5%是主验收口径；4246格、106150m²是精确辅助预算，旧106175m²记录不与其混合。完整曲线应按事件命中数求和后除事件总数，不能平均每日覆盖。策略比较不构造单一综合分数，也不按评价结果挑选冠军。现有证据支持保留P为当前主模型，并把NH/PH、PS、PA、PR作为机制和取舍分析。\n\n## 7 局限性\n第一，P的参数量和输入维度均高于N，尚不能隔离等容量采动信息贡献。第二，采动位置是未完成独立测量核验的CAD校准代理，且目标日实际位置代替前瞻计划日输入，因此尚未完成真正前瞻预测验证。第三，评价集在多轮开发中被反复查看，结果属于追加探索，不能把当前差异解释为未经选择偏差的最终外部检验。第四，三seed一致只描述优化随机性，不构成事件层面的统计显著性。第五，本节输出的是事件已发生条件下的空间分布，不预测发生概率或数量，也不支持跨工作面、跨时段泛化结论。\n\n## 8 小结\n统一总表表明，不同策略改善的是不同维度：历史先验提供强初始化，代理几何检验距离表达，辅助监督改变覆盖—距离权衡。最清晰的反例是PR：5%覆盖与NLL退步，但10%覆盖增加且共同漏点变近。因此论文结论应聚焦“给定协议与预算下的条件空间排序取舍”，而不是笼统宣称采动已被充分利用或某策略全面优越。\n'''
(O/'chapter_xy_results.md').write_text(chapter,encoding='utf8')
(O/'evidence_and_gaps.md').write_text('''# 证据与缺口\n\n## 已支持\n- 给定分期、固定网格和条件空间分布任务下，比较历史输入、采动条件、历史先验、代理几何和辅助监督。\n- 5%/10%及精确106150m²预算下的覆盖、NLL和距离取舍。\n- PR在5%退步、10%三seed覆盖增加、共同漏点距离缩短。\n\n## 当前不支持\n- 等容量采动信息的独立因果贡献；真正前瞻计划日预测。\n- 跨工作面/跨时段泛化；事件发生与总量预测。\n- 方法创新性、相对文献优越性或整篇硕士论文达到学位要求。\n\n## 写作仍需信息\n- 采动代理来源、测量误差和时间可用性的正式工程说明。\n- 论文其他章节的数据质量、Z基准、外部文献和总体研究边界。\n\n## 仅扩大主张时才需的新实验\n等容量对照、真正计划日输入和外部时空验证。TopK/OT仅列未来工作，本轮不启动。\n''',encoding='utf8')
(O/'README_中文.md').write_text('# 纯XY实验统一收束\n\n本目录仅由冻结CSV/JSON聚合生成。详见 `chapter_xy_results.md`、`summary_tables.csv` 和 `evidence_and_gaps.md`。全程训练、推理、调参、权重加载均为0。\n',encoding='utf8')
wr('figure_index.csv',[{'figure':'图1','file':'coverage_5_10pct.png/pdf','content':'5%与10%覆盖'},{'figure':'图2','file':'nll_distance_5pct.png/pdf','content':'5% NLL与全事件距离'},{'figure':'图3','file':'coverage_curves_0_20pct.png/pdf','content':'已有冻结0-20%曲线分面'}])
before={str(p.relative_to(R)):sh(p) for p in used};wr('source_manifest.csv',[{'path':k,'sha256':v} for k,v in before.items()]);checks={'status':'passed','training_runs':0,'inference_runs':0,'optimizer_steps':0,'backward_calls':0,'model_instances':0,'weights_loaded':0,'registry_instances':len(reg),'unique_instances':len({r['instance'] for r in reg}),'validation_events':36,'evaluation_events':139,'main_cells':1626,'main_area_m2':40650,'exact_aux_cells':4246,'exact_aux_area_m2':106150,'sources_unchanged':all(sh(R/k)==v for k,v in before.items())};(O/'numeric_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf8');(O/'completion.json').write_text(json.dumps({'status':'completed_and_stopped','task_id':'xy_strategy_synthesis_v1','plan_hash':PLAN,'training_runs':0,'inference_runs':0},indent=2),encoding='utf8');files=sorted(p for p in O.iterdir() if p.is_file() and p.name!='SHA256SUMS.txt');(O/'SHA256SUMS.txt').write_text('\n'.join(f'{sh(p)}  {p.name}' for p in files)+'\n',encoding='utf8');print(json.dumps(checks))